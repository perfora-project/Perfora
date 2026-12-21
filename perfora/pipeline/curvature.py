"""Measure a reversible cross-roll correction from the two paper edges."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter1d, median_filter

from perfora.model.geometry import BBox

if TYPE_CHECKING:
    from perfora.model.calibration import Calibration
    from perfora.pipeline.stages.holes import Hole


@dataclass(frozen=True, slots=True)
class PaperCurve:
    """Row-wise map from scan to lane coordinates, in millimetres.

    At travel position ``u``, the straightened coordinate is
    ``scale * v + offset_mm``. Each array has one entry per scan row.
    """

    u_mm: NDArray[np.float64]
    scale: NDArray[np.float64]
    offset_mm: NDArray[np.float64]

    def with_skew(self, slope: float) -> PaperCurve:
        """Include the fitted residual drift in mm of v per mm of u."""
        return replace(self, offset_mm=self.offset_mm - slope * self.u_mm)

    def lane_v(self, u: float, v: float) -> float:
        """Map a scan position (u, v) to the straight lane frame in mm."""
        scale = np.interp(u, self.u_mm, self.scale)
        offset = np.interp(u, self.u_mm, self.offset_mm)
        return float(v * scale + offset)

    def scan_v(self, u: float, v: float) -> float:
        """Project a lane centre back onto the scan at travel u, all in mm."""
        scale = np.interp(u, self.u_mm, self.scale)
        offset = np.interp(u, self.u_mm, self.offset_mm)
        return float((v - offset) / scale)

    def lane_box(self, box: BBox) -> BBox:
        """Map a text box at its middle row for lane comparisons only."""
        return replace(
            box,
            v0=self.lane_v(box.u_center, box.v0),
            v1=self.lane_v(box.u_center, box.v1),
        )

    def straighten(self, holes: list[Hole], cal: Calibration) -> list[Hole]:
        """Copy hole centroids into the fit frame, retaining original boxes."""
        result = []
        for hole in holes:
            row, col = hole.centroid_px
            v = self.lane_v(row * cal.mm_per_px_u, col * cal.mm_per_px_v)
            result.append(replace(hole, centroid_px=(row, v / cal.mm_per_px_v)))
        return result


def measure_curve(
    mask: NDArray[np.bool_], holes: list[Hole], cal: Calibration
) -> PaperCurve | None:
    """Estimate paper centre and relative width against travel position u.

    Ignore empty rows, narrowing leaders and tears. Require both edges to
    move together over the body of the roll before trying another lane fit.
    """
    height, width = mask.shape
    if len(holes) < 12 or height < 4 or width < 2:
        return None
    rows = np.arange(height)
    left = mask.argmax(axis=1)
    right = width - 1 - mask[:, ::-1].argmax(axis=1)
    present = mask[rows, left]
    if np.count_nonzero(present) < height / 2:
        return None

    widths = right - left + 1
    typical = float(np.median(widths[present]))
    # Allow mild changes in apparent width. Exclude rows in a narrowing
    # leader and rows where an edge is missing.
    body = present & (np.abs(widths - typical) <= 0.075 * typical)
    at_holes = np.rint([h.centroid_px[0] for h in holes]).astype(int)
    if body.mean() < 0.55 or body[at_holes.clip(0, height - 1)].mean() < 0.9:
        return None
    centre = (left + right) / 2
    if np.ptp(centre[body]) < 2:
        return None

    def smooth(values: NDArray[np.float64]) -> NDArray[np.float64]:
        # Suppress isolated edge defects on a scale of about 1% of the scan.
        filled = np.interp(rows, rows[body], values[body])
        radius = max(1, height // 200)
        med = median_filter(filled, size=2 * radius + 1, mode="nearest")
        smoothed = gaussian_filter1d(med, sigma=radius, mode="nearest")
        return np.asarray(smoothed, dtype=np.float64)

    mid = smooth(centre)
    span = smooth(widths.astype(np.float64))
    # A single ragged edge changes the width as much as it moves the
    # centre. For a bend, both edges move in the same direction.
    if np.std(mid[body]) <= max(0.5, 0.5 * np.std(span[body])):
        return None
    scale = typical / span
    offset = ((width - 1) / 2 - mid * scale) * cal.mm_per_px_v
    return PaperCurve(rows.astype(np.float64) * cal.mm_per_px_u, scale, offset)
