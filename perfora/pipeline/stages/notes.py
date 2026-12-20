"""Note assembly — perforation runs within a lane become sustained notes (§5).

Holes are grouped into lanes via the measured :class:`LaneModel`, sorted along
``u``, and merged into runs (small gaps are bridged so chain-perforated notes
become one note). Each run yields a :class:`NoteEvent` with a confidence that
combines how cleanly its holes sat on the lane centre and the run length. Notes
that are too short / noisy, or whose holes sat ambiguously between lanes, are
added to the review queue after applying user edits and resolutions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar

from perfora.model.document import NoteEvent, ReviewItem, ReviewReason
from perfora.pipeline.preview import Overlay, StagePreview
from perfora.pipeline.stages.base import InteractionField

if TYPE_CHECKING:
    from perfora.config import Config
    from perfora.model.document import LaneModel
    from perfora.pipeline.context import PipelineContext
    from perfora.pipeline.overrides import NoteEdit
    from perfora.pipeline.stages.holes import Hole

__all__ = ["NoteAssembly"]


@dataclass(slots=True)
class _Run:
    """An editable note with its lane residuals until final scoring."""

    lane: int
    u_start_mm: float
    u_end_mm: float
    residuals_mm: list[float] = field(default_factory=list)


def _group_by_lane(
    holes: list[Hole],
    lane_model: LaneModel,
    mm_v: float,
    mm_u: float,
    skew_mm: float,
) -> dict[int, list[tuple[Hole, float]]]:
    """Group holes by nearest lane, carrying each hole's signed residual (mm).

    ``skew_mm`` is the measured lane drift (v per u, mm/mm): the hole's column is
    corrected by ``skew_mm * u`` before assignment so a long roll's residual
    skew does not push end-of-roll notes into the wrong lane.
    """
    groups: dict[int, list[tuple[Hole, float]]] = {}
    for h in holes:
        v_mm = h.centroid_px[1] * mm_v - skew_mm * (h.centroid_px[0] * mm_u)
        lane, residual = lane_model.nearest_lane(v_mm)
        groups.setdefault(lane, []).append((h, residual))
    return groups


def _note_confidence(
    length_mm: float, residuals_mm: list[float], pitch_mm: float, cfg: Config
) -> float:
    """Confidence in ``[0, 1]`` from lane-centre cleanliness and run length."""
    if residuals_mm:
        mean_frac = sum(abs(r) for r in residuals_mm) / len(residuals_mm)
        mean_frac /= 0.5 * pitch_mm
    else:
        # A manually assigned lane has no remaining placement uncertainty.
        mean_frac = 0.0
    residual_factor = max(0.0, 1.0 - mean_frac)
    length_factor = min(1.0, length_mm / max(cfg.min_note_len_mm, 1e-6))
    return float(max(0.0, min(1.0, residual_factor * (0.5 + 0.5 * length_factor))))


class NoteAssembly:
    """Merge per-lane perforation runs into :class:`NoteEvent` objects."""

    name: str = "notes"
    consumes: ClassVar[tuple[str, ...]] = ("note_edits", "resolved_reviews")
    produces: ClassVar[tuple[str, ...]] = ("notes",)

    def run(self, ctx: PipelineContext) -> None:
        """Apply note edits, then score the final runs and queue open reviews."""
        lane_model = ctx.lane_model
        if lane_model is None:
            return
        cfg = ctx.config
        mm_u = ctx.image.calibration.mm_per_px_u
        mm_v = ctx.image.calibration.mm_per_px_v
        bridge_gap_mm = cfg.bridge_gap_mm
        tol_mm = cfg.lane_tol_frac * lane_model.pitch_mm

        skew_mm = float(ctx.debug.get("lane_skew_mm", 0.0))  # type: ignore[arg-type]
        runs: list[_Run | None] = []
        groups = _group_by_lane(ctx.holes, lane_model, mm_v, mm_u, skew_mm)
        for lane in sorted(groups):
            members = sorted(groups[lane], key=lambda hr: hr[0].bbox_px[0])
            runs.extend(_build_runs(lane, members, mm_u, bridge_gap_mm))

        _apply_note_edits(runs, ctx.overrides.note_edits)
        ctx.notes = []
        # Direct stage reruns don't go through Session.invalidate_from().
        ctx.review = [item for item in ctx.review if item.ref_kind != "note"]
        for original_id, run in enumerate(runs):
            if run is None:
                continue
            note = NoteEvent(
                lane=run.lane,
                v_center_mm=lane_model.v_center(run.lane),
                u_start_mm=run.u_start_mm,
                u_end_mm=run.u_end_mm,
                confidence=_note_confidence(
                    run.u_end_mm - run.u_start_mm,
                    run.residuals_mm,
                    lane_model.pitch_mm,
                    cfg,
                ),
            )
            # Overrides target the original run. Reviews index the final document.
            i = len(ctx.notes)
            ctx.notes.append(note)
            if ("note", original_id) in ctx.overrides.resolved_reviews:
                continue
            if any(abs(r) > tol_mm for r in run.residuals_mm):
                ctx.review.append(
                    ReviewItem(
                        reason=ReviewReason.AMBIGUOUS_LANE,
                        ref_kind="note",
                        ref_id=i,
                        confidence=note.confidence,
                        message=(
                            f"note on lane {note.lane} has holes between lanes"
                        ),
                    )
                )
            if (
                note.length_mm < cfg.min_note_len_mm
                or note.confidence < cfg.note_conf_min
            ):
                ctx.review.append(
                    ReviewItem(
                        reason=ReviewReason.SHORT_OR_NOISY_NOTE,
                        ref_kind="note",
                        ref_id=i,
                        confidence=note.confidence,
                        message=(
                            f"short/low-confidence note "
                            f"(len={note.length_mm:.2f} mm)"
                        ),
                    )
                )

    # -- preview / interaction ------------------------------------------- #
    def preview(self, ctx: PipelineContext) -> StagePreview | None:
        if ctx.lane_model is None:
            return None
        mm_u = ctx.image.calibration.mm_per_px_u
        mm_v = ctx.image.calibration.mm_per_px_v
        half = 0.3 * ctx.lane_model.pitch_mm / mm_v
        spans = []
        for n in ctx.notes:
            vc = n.v_center_mm / mm_v
            spans.append(
                (
                    n.u_start_mm / mm_u,
                    vc - half,
                    n.u_end_mm / mm_u,
                    vc + half,
                )
            )
        used = {n.lane for n in ctx.notes}
        n_lanes = ctx.lane_model.n_lanes
        return StagePreview(
            base="gray",
            overlays=(Overlay(kind="spans", data=spans),),
            summary={
                "n_notes": len(ctx.notes),
                "lanes_used": len(used),
                "lanes_unused": max(n_lanes - len(used), 0),
            },
        )

    def interaction_points(self, ctx: PipelineContext) -> list[InteractionField]:
        # Note edits are item-based (add/remove/move); a CLI/UI iterates the
        # review queue and applies NoteEdit overrides, so no scalar fields here.
        return []


def _build_runs(
    lane: int, members: list[tuple[Hole, float]], mm_u: float, bridge_gap_mm: float
) -> list[_Run]:
    """Merge sorted holes in one lane, retaining each run's residuals in mm."""
    runs: list[_Run] = []
    for hole, residual in members:
        u0 = hole.bbox_px[0] * mm_u
        u1 = hole.bbox_px[2] * mm_u
        if runs and u0 - runs[-1].u_end_mm <= bridge_gap_mm:
            current = runs[-1]
            current.u_end_mm = max(current.u_end_mm, u1)
            current.residuals_mm.append(residual)
        else:
            runs.append(_Run(lane, u0, u1, [residual]))
    return runs


def _apply_note_edits(runs: list[_Run | None], edits: list[NoteEdit]) -> None:
    """Edit runs in place, leaving gaps so later edits keep their targets."""
    for e in edits:
        if e.op == "add" and e.lane is not None:
            runs.append(_Run(e.lane, e.u_start_mm or 0.0, e.u_end_mm or 0.0))
            continue
        if e.ref_id is None or not 0 <= e.ref_id < len(runs):
            continue
        run = runs[e.ref_id]
        if e.op == "remove":
            runs[e.ref_id] = None
        elif e.op == "move" and run is not None:
            if e.lane is not None:
                run.lane = e.lane
                run.residuals_mm.clear()
            if e.u_start_mm is not None:
                run.u_start_mm = e.u_start_mm
            if e.u_end_mm is not None:
                run.u_end_mm = e.u_end_mm
