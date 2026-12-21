"""Lane finding — the heart of perfora (original logic, no roll-standard assumed).

The lane pitch and offset are *measured* from the hole positions:

1. Project hole presence onto the cross axis ``v`` to get a density profile
   whose peaks are lane centres (§4.1).
2. Look for a strong period in the punch centres, giving each one a vote
   regardless of its length. Fall back to overlapping windows along ``u``
   with autocorrelation and FFT if the roll drifts or support is weak.
3. Refine ``(pitch, v0)`` with a comb fit (§4.2-4.4) and check whether
   half or twice the fitted spacing is also plausible.
4. For a curved roll, compare the same fit in paper-relative coordinates
   with the original fit on alternating bands along ``u``.

Lane *assignment* (which lane each hole belongs to) is derived directly from the
resulting :class:`~perfora.model.document.LaneModel`. Holes that fall between two
lane centres surface as note-level ``AMBIGUOUS_LANE`` reviews during note
assembly. A competing pitch produces one ``AMBIGUOUS_PITCH`` review for the grid.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar, cast

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter1d

from perfora.errors import LaneDetectionError
from perfora.model.document import LaneModel, ReviewItem, ReviewReason
from perfora.pipeline._pitch import centroid_pitch, centroid_skew, harmonic_alternative
from perfora.pipeline.curvature import measure_curve
from perfora.pipeline.preview import Overlay, StagePreview
from perfora.pipeline.stages.base import InteractionField
from perfora.utils.signal import comb_fit, detect_peaks, estimate_pitch

if TYPE_CHECKING:
    from perfora.config import Config
    from perfora.pipeline.context import PipelineContext
    from perfora.pipeline.stages.holes import Hole

__all__ = ["LaneFinding", "v_density"]


def v_density(
    holes: list[Hole], n_cols: int, sigma_px: float
) -> NDArray[np.float64]:
    """Build the smoothed cross-axis density profile.

    Each hole contributes weight equal to its ``u`` extent (longer perforations
    give stronger lane peaks) at its centroid column.

    Parameters
    ----------
    holes : list[Hole]
        Extracted holes (pixel coordinates).
    n_cols : int
        Number of columns (``v`` extent) of the image.
    sigma_px : float
        Gaussian smoothing width in pixels.

    Returns
    -------
    NDArray
        1-D profile of length ``n_cols`` peaking at lane centres.
    """
    d = np.zeros(int(n_cols), dtype=np.float64)
    for h in holes:
        col = int(round(h.centroid_px[1]))
        if 0 <= col < n_cols:
            weight = float(h.bbox_px[2] - h.bbox_px[0])  # u extent in px
            d[col] += max(weight, 1.0)
    if sigma_px > 0:
        d = gaussian_filter1d(d, sigma=sigma_px)
    return np.asarray(d, dtype=np.float64)


def _density_from_cols(
    cols: NDArray[np.float64],
    weights: NDArray[np.float64],
    n_cols: int,
    sigma_px: float,
) -> NDArray[np.float64]:
    """Weighted, smoothed density of hole columns (possibly skew-adjusted)."""
    d = np.zeros(int(n_cols), dtype=np.float64)
    idx = np.round(cols).astype(np.int_)
    valid = (idx >= 0) & (idx < n_cols)
    np.add.at(d, idx[valid], weights[valid])
    if sigma_px > 0:
        d = gaussian_filter1d(d, sigma=sigma_px)
    return np.asarray(d, dtype=np.float64)


def _comb_energy(d: NDArray[np.float64], pitch: float) -> float:
    """Maximum energy a comb of spacing ``pitch`` captures over all phases."""
    n = len(d)
    if pitch < 1.0 or n == 0:
        return 0.0
    best = 0.0
    for phase in range(int(round(pitch))):
        idx = np.round(np.arange(phase, n, pitch)).astype(np.int_)
        idx = idx[idx < n]
        best = max(best, float(d[idx].sum()))
    return best


def _refine_skew(
    rows: NDArray[np.float64],
    cols: NDArray[np.float64],
    weights: NDArray[np.float64],
    n_cols: int,
    pitch_px: float,
    cfg: Config,
) -> float:
    """Find the small column-vs-row slope that makes the lanes most vertical.

    Searches slopes in ``[-lane_skew_max, lane_skew_max]`` and returns the one
    whose skew-adjusted column density has the strongest comb energy at
    ``pitch_px`` — i.e. the residual skew left by the coarse deskew, which on a
    very long roll still drifts the lanes by several teeth end to end.
    """
    if not np.isfinite(pitch_px) or rows.size == 0:
        return 0.0
    slopes = np.linspace(-cfg.lane_skew_max, cfg.lane_skew_max, cfg.lane_skew_steps)
    best_slope, best_score = 0.0, -np.inf
    for s in slopes:
        d = _density_from_cols(cols - s * rows, weights, n_cols, cfg.density_sigma_px)
        score = _comb_energy(d, pitch_px)
        if score > best_score:
            best_score, best_slope = score, float(s)
    return best_slope


def _snap_octave(pitch: float, expected: float) -> float:
    """Snap ``pitch`` to whichever of ``{½, 1, 2} × pitch`` is nearest ``expected``.

    Used when the lane count is known: ``expected = roll_width_px / n_lanes`` is a
    rough prior for the spacing, accurate to well within a factor of two even with
    edge margins, so it disambiguates octave errors (where the detector latches
    onto ``2 × pitch`` or ``½ × pitch``) without discarding the measured value.
    """
    if not (np.isfinite(pitch) and np.isfinite(expected)) or pitch <= 0.0:
        return pitch
    if expected <= 0.0:
        return pitch
    best = pitch
    for factor in (0.5, 1.0, 2.0):
        cand = pitch * factor
        if abs(cand - expected) < abs(best - expected):
            best = cand
    return best


def _outer_lane_anchors(
    d: NDArray[np.float64],
    cols: NDArray[np.float64],
    pitch_guess: float,
) -> tuple[float, float]:
    """Column positions of the outermost used lanes (leftmost, rightmost).

    Prefers the first and last peaks of the density profile — aggregated over all
    holes, so robust to a single stray perforation — and falls back to the extreme
    hole columns when fewer than two peaks are found.
    """
    if np.isfinite(pitch_guess) and pitch_guess >= 1.0:
        peaks = detect_peaks(d, min_distance=0.6 * pitch_guess)
        if peaks.size >= 2:
            return float(peaks[0]), float(peaks[-1])
    return float(np.min(cols)), float(np.max(cols))


def _anchored_fit(
    d: NDArray[np.float64],
    cols: NDArray[np.float64],
    pitch_guess: float,
    v0_px: float,
    n_lanes: int | None,
    fixed_pitch: bool,
) -> tuple[float, float]:
    """Return (pitch in px, mean squared error in pitches) for a fixed lane zero.

    The rightmost used lane needn't be the last lane. Compare the local
    spacing with a grid through that peak, keeping the origin fixed in both.
    """

    last = n_lanes - 1 if n_lanes is not None else None

    def error(pitch: float) -> float:
        index = (cols - v0_px) / pitch
        nearest = np.clip(np.rint(index), 0, last)
        # Limit the influence of stray holes outside either end of the grid.
        return float(np.mean(np.minimum(np.abs(index - nearest), 0.5) ** 2))

    if fixed_pitch:
        return pitch_guess, error(pitch_guess)
    pitch, _ = comb_fit(d, pitch_guess)
    loss = error(pitch)
    if last is None or last < 1:
        return pitch, loss

    # A measured grid that runs off the scan cannot fit the full count.
    left, right = _outer_lane_anchors(d, cols, pitch_guess)
    end_fit = (right - v0_px) / last
    if right > left and end_fit >= 1.0:
        end_loss = error(end_fit)
        if v0_px + last * pitch >= len(d) or end_loss < loss:
            return end_fit, end_loss
    return pitch, loss


def _windowed_pitch(
    holes: list[Hole],
    n_rows: int,
    n_cols: int,
    cfg: Config,
) -> tuple[float, float]:
    """Robust pitch (px) and a consistency confidence from overlapping windows.

    Returns ``(pitch_px, confidence)``. ``pitch_px`` is ``nan`` when no window
    yields a usable estimate.
    """
    rows = np.array([h.centroid_px[0] for h in holes], dtype=np.float64)
    k = max(1, int(cfg.n_windows))
    band = n_rows / k
    pitches: list[float] = []
    # overlapping bands: each window spans 2 nominal bands, stepping by one
    for i in range(k):
        lo = max(0.0, (i - 0.5) * band)
        hi = min(float(n_rows), (i + 1.5) * band)
        sel = [h for h, r in zip(holes, rows, strict=True) if lo <= r < hi]
        if len(sel) < 3:
            continue
        d = v_density(sel, n_cols, cfg.density_sigma_px)
        pitch, _conf, _method = estimate_pitch(
            d,
            min_pitch_px=cfg.min_pitch_px,
            max_pitch_px=cfg.max_pitch_px,
            min_freq_bin=cfg.min_freq_bin,
            agree_tol=cfg.pitch_agree_tol,
        )
        if np.isfinite(pitch):
            pitches.append(float(pitch))
    if not pitches:
        return (float("nan"), 0.0)
    arr = np.array(pitches, dtype=np.float64)
    med = float(np.median(arr))
    spread = float(np.std(arr) / med) if med > 0 else 1.0
    confidence = float(np.clip(1.0 - spread, 0.0, 1.0))
    return (med, confidence)


def _curvature_enabled(ctx: PipelineContext) -> bool:
    override = ctx.overrides.lane_curvature
    return ctx.config.lane_curvature if override is None else override


def _alignment(
    fit: PipelineContext, holes: list[Hole], *, check_spacing: bool = False
) -> float:
    """Mean cosine of the phase error on a separate set of hole positions.

    A perfect grid scores 1, random phases average 0. Extend the comb past
    its fitted ends because a held-out band may contain previously silent lanes.
    """
    model = fit.lane_model
    if model is None:
        return 0.0
    cal = fit.image.calibration
    skew = cast(float, fit.debug["lane_skew_mm"])
    rows, cols = np.array([h.centroid_px for h in holes]).T
    v = cols * cal.mm_per_px_v - skew * rows * cal.mm_per_px_u
    phase = (v - model.v0_mm) / model.pitch_mm
    if check_spacing:
        # An arbitrarily fine subdivision also scores well. Without an
        # explicit pitch or count, don't switch grids when every occupied
        # lane falls on the same sub-grid (e.g. only even indices).
        occupied = np.unique(np.rint(phase).astype(int))
        if occupied.size < 2 or np.gcd.reduce(np.diff(occupied)) > 1:
            return 0.0
    return float(np.mean(np.cos(2 * np.pi * phase)))


class LaneFinding:
    """Measure the lane model (pitch + offset + count) from the holes."""

    name: str = "lanes"
    consumes: ClassVar[tuple[str, ...]] = (
        "lane_pitch_mm",
        "lane_v0_mm",
        "n_lanes",
        "lane_curvature",
        "resolved_reviews",
    )
    produces: ClassVar[tuple[str, ...]] = (
        "lane_model", "lane_curve", "alternative_pitch_mm"
    )

    def run(self, ctx: PipelineContext) -> None:
        """Compute the lane grid and any validated paper-edge correction.

        The model is in mm in the straightened frame. ``ctx.lane_curve``
        maps between that frame and the original scan. The holes, image
        and calibration stay in their original coordinates. If a second
        spacing is plausible, the preview reports ``alternative_pitch_mm``
        and the review queue points to ``("lane_model", 0)``. Supplying
        a pitch or count disables this check.

        Raises
        ------
        LaneDetectionError
            When there are no holes, or no periodicity can be measured and no
            ``lane_pitch_mm`` override is supplied.
        """
        ctx.review = [item for item in ctx.review if item.ref_kind != "lane_model"]
        self._select_grid(ctx)
        alternative = ctx.alternative_pitch_mm
        model = ctx.lane_model
        if (
            alternative is not None
            and model is not None
            and ("lane_model", 0) not in ctx.overrides.resolved_reviews
        ):
            ctx.review.append(
                ReviewItem(
                    reason=ReviewReason.AMBIGUOUS_PITCH,
                    ref_kind="lane_model",
                    ref_id=0,
                    confidence=model.confidence,
                    message=(
                        f"Check the lane spacing. Both {model.pitch_mm:.4g} mm "
                        f"and {alternative:.4g} mm are plausible."
                    ),
                    suggestions=("Confirm the pitch or supply the lane count.",),
                )
            )

    def _select_grid(self, ctx: PipelineContext) -> None:
        """Only the final grid can add a review, never a curvature trial."""
        ctx.lane_curve = None
        mask = ctx.image.roll_mask
        if mask is not None and _curvature_enabled(ctx):
            curve = measure_curve(
                np.asarray(mask, dtype=np.bool_), ctx.holes, ctx.image.calibration
            )
            if curve is not None:
                straight = curve.straighten(ctx.holes, ctx.image.calibration)
                fit = self._validated_fit(ctx, straight)
                if fit is not None:
                    ctx.lane_model = fit.lane_model
                    ctx.alternative_pitch_mm = fit.alternative_pitch_mm
                    ctx.debug.update(fit.debug)
                    skew = cast(float, fit.debug["lane_skew_mm"])
                    ctx.lane_curve = curve.with_skew(skew)
                    return
        self._fit(ctx)

    def _validated_fit(
        self, ctx: PipelineContext, straight: list[Hole]
    ) -> PipelineContext | None:
        """Keep the edge correction only if it predicts other bands better."""
        # Split by travel, never by hole index. Nearby holes in one band
        # share the same displacement and shouldn't validate each other.
        rows = np.array([h.centroid_px[0] for h in ctx.holes])
        bands = np.floor(4 * rows / ctx.image.gray.shape[0]).astype(int)
        even = bands % 2 == 0
        if min(even.sum(), (~even).sum()) < 6:
            return None

        def trial(holes: list[Hole], train: NDArray[np.bool_]) -> PipelineContext:
            subset = [holes[i] for i in np.flatnonzero(train)]
            fit = replace(ctx, holes=subset, lane_model=None, debug={})
            self._fit(fit)
            return fit

        automatic = (
            ctx.overrides.lane_pitch_mm is None
            and ctx.overrides.n_lanes is None
            and ctx.config.n_lanes == 0
        )
        # Repeat the comparison on the full fit to catch a change of
        # harmonic when all the holes are used together.
        all_holes = np.ones_like(even)
        for train in (even, ~even, all_holes):
            full = bool(train.all())
            test = np.flatnonzero(train if full else ~train)
            try:
                candidate = trial(straight, train)
            except LaneDetectionError:
                return None
            score = _alignment(
                candidate,
                [straight[i] for i in test],
                check_spacing=automatic and full,
            )
            # Require strong alignment and a gain beyond pixel jitter on
            # both held-out sets. Prefer the original fit on close calls.
            if score < 0.8:
                return None
            try:
                original = trial(ctx.holes, train)
            except LaneDetectionError:
                continue
            if score < _alignment(original, [ctx.holes[i] for i in test]) + 0.02:
                return None
        return candidate

    def _fit(self, ctx: PipelineContext) -> None:
        cfg = ctx.config
        ov = ctx.overrides
        mm_v = ctx.image.calibration.mm_per_px_v
        mm_u = ctx.image.calibration.mm_per_px_u
        n_rows, n_cols = ctx.image.gray.shape[:2]

        if not ctx.holes:
            raise LaneDetectionError("no holes available for lane finding")

        # Known lane count: a Session override wins, else the Config field
        # (0 = auto). When set it is authoritative — the count is forced and the
        # measured pitch is octave-corrected against the roll width.
        known_n: int | None = None
        if ov.n_lanes is not None:
            known_n = int(ov.n_lanes)
        elif cfg.n_lanes > 0:
            known_n = int(cfg.n_lanes)

        rows = np.array([h.centroid_px[0] for h in ctx.holes], dtype=np.float64)
        cols = np.array([h.centroid_px[1] for h in ctx.holes], dtype=np.float64)
        weights = np.array(
            [max(float(h.bbox_px[2] - h.bbox_px[0]), 1.0) for h in ctx.holes]
        )
        d0 = _density_from_cols(cols, weights, n_cols, cfg.density_sigma_px)

        # A stitched video can contain a seam as wide as the whole roll.
        # Keep such components for review, but don't let a single seam
        # supply the only vote for an intervening lane.
        automatic = known_n is None and ov.lane_pitch_mm is None
        measured = None
        if automatic:
            widths = np.array([h.bbox_px[3] - h.bbox_px[1] for h in ctx.holes])
            width = float(np.median(widths))
            typical = widths <= 2 * width
            measured = centroid_pitch(cols[typical], n_cols, cfg)
            # A single fragment can align perfectly with a subdivision
            # whose spacing is narrower than the punches themselves.
            if measured is not None and measured <= width:
                measured = None

        method = "comb-fit"
        if ov.lane_pitch_mm is not None:
            pitch_guess = ov.lane_pitch_mm / mm_v
            confidence = 1.0
            method = "override"
        elif measured is not None:
            pitch_guess = measured
            confidence = 1.0  # scored on the final grid below
        else:
            pitch_guess, confidence = _windowed_pitch(ctx.holes, n_rows, n_cols, cfg)
            if not np.isfinite(pitch_guess):
                pitch_guess, confidence, method = estimate_pitch(
                    d0,
                    min_pitch_px=cfg.min_pitch_px,
                    max_pitch_px=cfg.max_pitch_px,
                    min_freq_bin=cfg.min_freq_bin,
                    agree_tol=cfg.pitch_agree_tol,
                )
            if not np.isfinite(pitch_guess):
                raise LaneDetectionError(
                    "could not detect lane periodicity; supply lane_pitch_mm"
                )
            # Known count: snap the measured pitch to the octave implied by the
            # roll width, correcting a doubled/halved-pitch detection error.
            if known_n is not None and known_n > 1:
                expected = n_cols / known_n
                if ov.lane_v0_mm is not None:
                    # Wide margins alone don't justify doubling the pitch.
                    # Only consider it if the holes extend far enough.
                    span = float(cols.max()) - ov.lane_v0_mm / mm_v
                    expected = min(expected, max(pitch_guess, span / (known_n - 1)))
                pitch_guess = _snap_octave(pitch_guess, expected)

        # --- residual-skew refine: the slope that makes lanes most vertical --
        # (handles drift that a coarse deskew leaves on very long rolls)
        v0_mm = ov.lane_v0_mm
        pitch_mm = ov.lane_pitch_mm
        slope = 0.0
        # A single row cannot establish drift along the roll.
        if measured is not None:
            slope = centroid_skew(rows[typical], cols[typical], measured, cfg)
        elif v0_mm is None or np.ptp(rows) > 0:
            slope = _refine_skew(rows, cols, weights, n_cols, pitch_guess, cfg)
        adj = cols - slope * rows
        d = _density_from_cols(adj, weights, n_cols, cfg.density_sigma_px)

        # --- pitch + offset on the deskewed columns -------------------------
        if v0_mm is not None:
            v0_px = v0_mm / mm_v
            fixed_pitch = pitch_mm is not None
            pitch_px, error = _anchored_fit(
                d, adj, pitch_guess, v0_px, known_n, fixed_pitch
            )
            # The skew search allows any phase. Keep the original columns if
            # they fit the supplied lane zero at least as well.
            if slope != 0.0:
                raw_pitch, raw_error = _anchored_fit(
                    d0, cols, pitch_guess, v0_px, known_n, fixed_pitch
                )
                if raw_error <= error:
                    pitch_px, slope, adj, d = raw_pitch, 0.0, cols, d0
            if pitch_mm is None:
                pitch_mm = pitch_px * mm_v
            # An unknown count includes silent leading lanes. Holes before
            # the supplied origin stay off-grid for review.
            last = round((float(adj.max()) * mm_v - v0_mm) / pitch_mm)
            n_lanes = max(0, last) + 1
        else:
            # The fitted phase is only known modulo one pitch. Number the
            # leftmost used lane zero and count the span of observed lanes.
            pitch_px = pitch_guess
            if pitch_mm is None:
                pitch_px, _ = comb_fit(d, pitch_guess)
            _, phase = comb_fit(d, pitch_px)
            idx = np.round((adj - phase) / pitch_px).astype(int)
            first = int(idx.min())
            v0_mm = (phase + first * pitch_px) * mm_v
            n_lanes = int(idx.max()) - first + 1
            if known_n is not None and known_n > 1 and pitch_mm is None:
                # Count alone spans the two outermost used lanes.
                left_px, right_px = _outer_lane_anchors(d, adj, pitch_guess)
                if right_px > left_px:
                    pitch_px = (right_px - left_px) / (known_n - 1)
                    v0_mm = left_px * mm_v
            pitch_mm = pitch_px * mm_v

        if known_n is not None:
            n_lanes = known_n
            confidence = 1.0
            if method != "override":
                method = "fixed-count"

        alternative = None
        if automatic:
            indices = (adj * mm_v - v0_mm) / pitch_mm
            if measured is not None:
                alignment = np.cos(2 * np.pi * indices).mean()
                confidence = float(np.clip(alignment, 0.0, 1.0))
            alternative = harmonic_alternative(
                indices[typical], pitch_mm / mm_v, width, cfg
            )
            if alternative is not None:
                alternative *= mm_v
                confidence = min(confidence, 0.5)
        ctx.alternative_pitch_mm = alternative
        ctx.debug["v_density"] = d
        ctx.debug["lane_skew_mm"] = slope * (mm_v / mm_u)
        ctx.lane_model = LaneModel(
            pitch_mm=pitch_mm,
            v0_mm=v0_mm,
            n_lanes=n_lanes,
            confidence=float(confidence),
            method=method,
        )

    # -- preview / interaction ------------------------------------------- #
    def preview(self, ctx: PipelineContext) -> StagePreview | None:
        lm = ctx.lane_model
        if lm is None:
            return None
        mm_v = ctx.image.calibration.mm_per_px_v
        centers_px = [
            (lm.v0_mm + i * lm.pitch_mm) / mm_v for i in range(lm.n_lanes)
        ]
        # BGR colours, matched by the legend below.
        lane_color = (0, 165, 255)  # orange — measured lane centre lines
        profile_color = (255, 255, 0)  # cyan — cross-axis hole-density profile
        profile = ctx.debug.get("v_density")
        overlays: list[Overlay] = []
        curve = ctx.lane_curve
        if curve is None:
            overlays.append(
                Overlay(kind="lanes", data=centers_px, style={"color": lane_color})
            )
        else:
            mm_u = ctx.image.calibration.mm_per_px_u
            rows = np.linspace(0, len(curve.u_mm) - 1, min(256, len(curve.u_mm)))
            for col in centers_px:
                path = [
                    (curve.scan_v(row * mm_u, col * mm_v) / mm_v, float(row))
                    for row in rows
                ]
                overlays.append(
                    Overlay(kind="polyline", data=path, style={"color": lane_color})
                )
        legend: list[tuple[str, tuple[int, int, int]]] = [
            ("lane centres", lane_color)
        ]
        if isinstance(profile, np.ndarray):
            overlays.append(
                Overlay(
                    kind="profile",
                    data=profile.tolist(),
                    style={"color": profile_color},
                )
            )
            legend.append(("hole-density profile", profile_color))
        summary: dict[str, float | int | str] = {
            "pitch_mm": round(lm.pitch_mm, 4),
            "n_lanes": lm.n_lanes,
            "confidence": round(lm.confidence, 3),
            "method": lm.method,
            "curvature_corrected": curve is not None,
        }
        if ctx.alternative_pitch_mm is not None:
            summary["alternative_pitch_mm"] = ctx.alternative_pitch_mm
        return StagePreview(
            base="gray",
            overlays=tuple(overlays),
            legend=tuple(legend),
            summary=summary,
        )

    def interaction_points(self, ctx: PipelineContext) -> list[InteractionField]:
        lm = ctx.lane_model
        pitch = lm.pitch_mm if lm else None
        v0 = lm.v0_mm if lm else None
        n_lanes = lm.n_lanes if lm else None
        fields: list[InteractionField] = [
            InteractionField(
                key="lane_pitch_mm",
                type="float",
                label="Lane pitch (mm)",
                current=pitch,
                options=None,
                constraints={"min": 0.5, "max": 50.0},
            ),
            InteractionField(
                key="lane_v0_mm",
                type="float",
                label="Lane 0 offset v0 (mm)",
                current=v0,
                options=None,
                constraints={"min": 0.0},
            ),
            InteractionField(
                key="n_lanes",
                type="int",
                label="Number of lanes",
                current=n_lanes,
                options=None,
                constraints={"min": 1},
            ),
            InteractionField(
                key="lane_curvature",
                type="bool",
                label="Check paper edges for curvature",
                current=_curvature_enabled(ctx),
                options=None,
                constraints=None,
            ),
        ]
        return fields
