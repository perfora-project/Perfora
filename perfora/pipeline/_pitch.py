"""Measure whole-roll spacing and check for competing harmonics."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from scipy.fft import next_fast_len, rfft

if TYPE_CHECKING:
    from perfora.config import Config


def centroid_pitch(
    cols: NDArray[np.float64], n_cols: int, cfg: Config
) -> float | None:
    """Estimate pitch in px from cross-axis centroids, or defer to the windows.

    Give each punch one vote, so a short punch between two much longer ones
    can distinguish the spacing from twice that spacing. Only use a strong
    whole-roll period. Residual skew or curvature can blur this projection.
    """
    if len(cols) < 4 or n_cols < 1 or cfg.max_pitch_px <= 0:
        return None
    # Linear deposition avoids quantising the centres to whole pixels.
    left = np.floor(cols).astype(int)
    fraction = cols - left
    profile = np.zeros(n_cols + 1)
    valid = (left >= 0) & (left < n_cols)
    np.add.at(profile, left[valid], 1 - fraction[valid])
    np.add.at(profile, left[valid] + 1, fraction[valid])

    # Zero padding samples between the original frequency bins. Otherwise
    # the second harmonic can land closer to a bin than the fundamental.
    size = next_fast_len(8 * len(profile), real=True)
    low = max(cfg.min_freq_bin / n_cols, 1 / cfg.max_pitch_px)
    start = max(1, int(np.ceil(size * low)))
    stop = int(size / max(1, cfg.min_pitch_px)) + 1
    spectrum = np.abs(rfft(profile, n=size)[start:stop])
    if not spectrum.size:
        return None
    peak = int(spectrum.argmax())
    if spectrum[peak] < 0.8 * len(cols):
        return None

    # Refine against the original subpixel measurements. Discard distant
    # residuals for this estimate only. All holes still reach note assembly.
    period = size / (start + peak)
    cycles = cols / period
    phase = np.angle(np.exp(2j * np.pi * cycles).mean()) / (2 * np.pi)
    indices = np.rint(cycles - phase)
    keep = np.abs(cycles - phase - indices) < 0.2
    occupied = np.unique(indices[keep].astype(int))
    if occupied.size < 4 or keep.mean() < 0.9:
        return None
    # An equally good subdivision with only every second (or third) tooth
    # occupied has no evidence for the intervening lanes.
    step = np.gcd.reduce(np.diff(occupied))
    labels = indices[keep]
    centred = labels - labels.mean()
    pitch = float(step * (centred @ cols[keep]) / (centred @ centred))
    if cfg.min_pitch_px <= pitch <= cfg.max_pitch_px and pitch * low <= 1:
        return pitch
    return None


def centroid_skew(
    rows: NDArray[np.float64], cols: NDArray[np.float64], pitch: float, cfg: Config
) -> float:
    """Find residual drift in columns per row without rounding centroids.

    The magnitude of the mean phasor measures alignment irrespective of
    the unknown grid offset. Prefer zero drift on ties, as a single band
    may have very little evidence for a slope.
    """
    if np.ptp(rows) == 0:
        return 0.0
    slopes = np.linspace(-cfg.lane_skew_max, cfg.lane_skew_max, cfg.lane_skew_steps)

    def score(slope: float) -> float:
        phases = (cols - slope * rows) / pitch
        return float(abs(np.exp(2j * np.pi * phases).mean()))

    best = float(max([0.0, *slopes], key=score))
    # A subpixel shift across a short training band can extrapolate to
    # several pixels on the held-out band. Keep the original axis then.
    return best if abs(best) * np.ptp(rows) >= 1.0 else 0.0


def harmonic_alternative(
    indices: NDArray[np.float64], pitch: float, width: float, cfg: Config
) -> float | None:
    """Return a plausible competing pitch in px from the fitted lane indices.

    A lone occupied lane between alternating ones might be a scan defect.
    Conversely, a very narrow punch can leave room for an unused lane
    halfway between the observed ones. Neither case proves the roll standard.
    """
    nearest = np.rint(indices)
    aligned = np.abs(indices - nearest) < 0.2
    lanes = np.unique(nearest[aligned].astype(int))
    if lanes.size < 4 or aligned.mean() < 0.9:
        return None
    odd = int(np.count_nonzero(lanes % 2))
    if (
        min(odd, len(lanes) - odd) <= 1
        and cfg.min_pitch_px <= 2 * pitch <= cfg.max_pitch_px
    ):
        return 2 * pitch
    # A spare punch of the same width plus half a width on either side.
    if cfg.min_pitch_px <= pitch / 2 <= cfg.max_pitch_px and 3 * width <= pitch:
        return pitch / 2
    return None
