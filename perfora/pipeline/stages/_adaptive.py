"""Local perforation contrast for unevenly lit scans.

Work across the roll (columns, v). A long punch can fill a neighbourhood
along u, but there should still be paper on either side of it along v.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from skimage.filters import threshold_otsu


def _paired_edges(
    raw: NDArray[np.bool_],
    gray: NDArray[np.float32],
    paper: NDArray[np.bool_],
    sign: int,
    minimum: float,
) -> NDArray[np.bool_]:
    """Keep horizontal runs with a contrast step on both sides.

    A shadow boundary gives a strong response on just one side. Look two
    pixels inside and outside each end to allow for a blurred transition.
    """
    rows, edges = np.nonzero(np.diff(np.pad(raw, ((0, 0), (1, 1))), axis=1))
    row = rows[::2]
    left, right = edges[::2], edges[1::2] - 1
    mid = (left + right) // 2
    before = np.maximum(left - 2, 0)
    after = np.minimum(right + 2, raw.shape[1] - 1)
    rise = gray[row, np.minimum(left + 2, mid)] - gray[row, before]
    fall = gray[row, np.maximum(right - 2, mid)] - gray[row, after]
    # Both outside samples need their blur radius on the roll. Otherwise
    # light bleeding in from the bed can outline a tapered paper leader.
    keep = (
        paper[row, np.maximum(before - 2, 0)]
        & paper[row, np.minimum(after + 2, raw.shape[1] - 1)]
        & paper[row, before] & paper[row, after]
        & (sign * rise > minimum) & (sign * fall > minimum)
    )
    # nonzero and Boolean indexing both visit runs in row order.
    paired = np.zeros_like(raw)
    paired[raw] = np.repeat(keep, right - left + 1)
    return paired


def _polarity(
    gray: NDArray[np.float32], paper: NDArray[np.bool_], floor: float
) -> tuple[int, bool]:
    """Infer bright (+1) or dark (-1) holes and flag ambiguous tails."""
    height, width = gray.shape
    size = 2 * max(3, width // 11) + 1
    window = (size, max(size, 2 * (height // 8) + 1))
    # The input is zero off the paper. Divide by local paper coverage so
    # neither a narrowing leader nor the scanner bed changes the mean.
    coverage = cv2.blur(
        paper.astype(np.float32), window, borderType=cv2.BORDER_CONSTANT
    )
    mean = cv2.blur(gray, window, borderType=cv2.BORDER_CONSTANT)
    residual = (gray - mean / np.maximum(coverage, 1e-6))[paper]
    low, high = np.quantile(residual, (0.005, 0.995))

    # In a dense chord the gaps can be the minority. Compare to the two
    # side margins on rows wide enough to sample inside the sheet.
    balanced = abs(high + low) < 0.25 * max(high, -low)
    if balanced and np.mean(np.abs(residual) > max(12.0, floor)) > 0.55:
        rows = np.flatnonzero(paper.sum(axis=1) > 16)
        if rows.size:
            left = paper.argmax(axis=1)[rows] + 3
            right = width - 4 - paper[:, ::-1].argmax(axis=1)[rows]
            ref = (gray[rows, left] + gray[rows, right]) / 2
            delta = (gray[rows] - ref[:, None])[paper[rows]]
            low, high = np.quantile(delta, (0.05, 0.95))
    return (1 if high > -low else -1), bool(abs(high + low) < floor)


def _contrast(
    gray: NDArray[np.float32], paper: NDArray[np.bool_], sign: int, radius: int
) -> NDArray[np.float32]:
    """Horizontal white or black top-hat with masked minima and maxima."""
    kernel = np.ones((1, 2 * radius + 1), dtype=np.uint8)
    signed = sign * gray
    low = cv2.erode(np.where(paper, signed, np.float32(np.inf)), kernel)
    background = cv2.dilate(np.where(paper, low, np.float32(-np.inf)), kernel)
    return np.where(paper, signed - background, np.float32(0))


def _noise_level(gray: NDArray[np.float32], paper: NDArray[np.bool_]) -> float:
    """Estimate noise from scan lines which usually stay inside a slot."""
    pairs = paper[1:] & paper[:-1]
    differences = np.abs(np.diff(gray, axis=0))[pairs]
    return float(np.median(differences)) if differences.size else 0.0


def _local_response(
    smooth: NDArray[np.float32],
    paper: NDArray[np.bool_],
    sign: int,
    uncertain: bool,
    floor: float,
) -> tuple[NDArray[np.float32], int]:
    """Choose a cross-roll window by how much strong contrast it retains."""

    def energy(response: NDArray[np.float32]) -> float:
        strong = np.maximum(response - 1.3 * floor, 0.0)
        return float(np.sum(strong * strong))

    # Use the smallest window retaining 95% of the strong response. Wide
    # windows can follow long shadows, narrow ones can miss wide punches.
    radius = max(16, min(192, smooth.shape[1] // 12))
    response = _contrast(smooth, paper, sign, radius)
    strength = energy(response)
    if uncertain:
        # A single small punch may not reach the tail percentiles.
        other = _contrast(smooth, paper, -sign, radius)
        opposite = energy(other)
        if opposite > 2 * strength:
            response, strength, sign = other, opposite, -sign
    while radius > 4:
        radius = max(4, radius // 2)
        smaller = _contrast(smooth, paper, sign, radius)
        if energy(smaller) < 0.95 * strength:
            break
        response = smaller
    return response, sign


def adaptive_mask(
    gray: NDArray[Any], paper: NDArray[np.bool_]
) -> NDArray[np.bool_]:
    """Find candidate perforations on the paper before speckle removal.

    Intensities are in 8-bit grey levels or equivalently scaled floats in
    [0, 1]. The local paper baseline is estimated at several widths without
    assuming a lane pitch or a particular scan resolution.
    """
    g = np.array(gray, dtype=np.float32, copy=True)
    if not paper.any():
        return np.zeros_like(paper)
    lo, hi, _, _ = cv2.minMaxLoc(g, mask=paper.view(np.uint8))
    if lo == hi:
        return np.zeros_like(paper)
    g[~paper] = 0
    if lo >= 0 and hi <= 1:
        g *= 255

    # Require roughly three noise standard deviations, with a minimum
    # contrast of six grey levels even on noiseless paper.
    floor = max(6.0, 3.1 * _noise_level(g, paper))
    sign, uncertain = _polarity(g, paper, floor)

    # A small normalised blur keeps isolated noisy pixels from setting a
    # whole row's background under the morphological opening.
    def blur(a: NDArray[np.float32]) -> NDArray[np.float32]:
        blurred = cv2.GaussianBlur(a, (5, 5), 0.8, borderType=cv2.BORDER_CONSTANT)
        return np.asarray(blurred, dtype=np.float32)

    smooth = blur(g)
    smooth /= np.maximum(blur(paper.astype(np.float32)), np.float32(1e-6))

    response, sign = _local_response(smooth, paper, sign, uncertain, floor)

    # Scanner stripes can recur over much of the sheet. Estimate the
    # spread of the weaker responses separately from perforations.
    edge_floor = max(10.0, 0.7 * floor)
    level = float(threshold_otsu(response[paper]))  # type: ignore[no-untyped-call]
    weak = response[paper & (response <= level)]
    if weak.size:
        stripe_limit = float(weak.mean() + 3.5 * weak.std())
        floor = max(floor, min(0.8 * level, stripe_limit))

    # Compare with the peak contrast nearby. This puts the cutoff near
    # the edge of a blurred punch even if other punches are much brighter.
    peak = cv2.dilate(response, np.ones((9, 9), dtype=np.uint8))
    raw = response > np.maximum(floor, 0.4 * peak)
    return _paired_edges(raw, smooth, paper, sign, edge_floor)
