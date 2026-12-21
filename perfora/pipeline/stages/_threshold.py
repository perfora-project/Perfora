"""Choose between global and local perforation thresholds on the paper."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from skimage.filters import threshold_otsu


def _global_split(
    values: NDArray[Any], *, automatic: bool,
) -> tuple[float, bool, bool] | None:
    """Return the first bright value, whether bright is rarer, and separation."""
    if not values.size:
        return None
    if values.dtype == np.uint8:
        counts = np.bincount(values, minlength=256)
        edges = np.arange(257)
    else:
        counts, edges = np.histogram(values, bins=256)
    if np.count_nonzero(counts) < 2:
        return None

    # Otsu returns the last *dark bin*. Comparing samples to its centre
    # can split one paper tone between classes, even on a clean scan.
    split = int(threshold_otsu(hist=counts)) + 1  # type: ignore[no-untyped-call]
    dark, bright = counts[:split], counts[split:]

    holes_bright = bool(bright.sum() < dark.sum())
    if not automatic:
        return float(edges[split]), holes_bright, True

    def moments(weights: NDArray[np.int64]) -> tuple[float, float]:
        bins = np.arange(len(weights), dtype=np.float64)
        mean = float(np.average(bins, weights=weights))
        spread = float(np.sqrt(np.average((bins - mean) ** 2, weights=weights)))
        return mean, spread

    low, low_sd = moments(dark)
    high, high_sd = moments(bright)
    # Shading can put the split inside the paper itself. Trust the global
    # classes only when their three-standard-deviation ranges don't overlap.
    separated = high + split - low > 3 * (low_sd + high_sd)

    # A second, fainter group of punches may lie on the paper side of
    # Otsu's cut. Look from paper towards the proposed hole polarity.
    # Require a clear gap (ten grey levels, as for local edges) and keep
    # the majority as paper. A continuous ramp has no such gap.
    background = dark if holes_bright else bright[::-1]
    occupied = np.flatnonzero(background)
    if separated and len(occupied) > 1:
        gaps = np.diff(occupied)
        k = int(gaps.argmax())
        scale = 255 if edges[0] >= 0 and edges[-1] <= 1 else 1
        step = float(edges[1] - edges[0]) * scale
        # Resampling can leave gaps between intermediate edge tones.
        # Require two clusters narrower than the gap between them.
        span = max(occupied[k] - occupied[0], occupied[-1] - occupied[k + 1])
        if gaps[k] * step >= 10 and gaps[k] > span:
            boundary = int(occupied[k + 1])
            if 2 * background[:boundary].sum() > values.size:
                split = boundary if holes_bright else len(counts) - boundary
    return float(edges[split]), holes_bright, separated


def _covers_margin(
    raw: NDArray[np.bool_], paper: NDArray[np.bool_]
) -> bool:
    """Check whether the supposed punches cover a long strip at a paper edge."""
    rows = np.flatnonzero(paper.any(axis=1))
    left = paper.argmax(axis=1)[rows]
    right = paper.shape[1] - 1 - paper[:, ::-1].argmax(axis=1)[rows]
    # A dense chord can make the paper the minority. A shadow running
    # along one edge can also separate cleanly into two brightness groups.
    first, last = raw[rows, left], raw[rows, right]
    if (first | last).mean() > 0.5:
        return True
    # A transverse shadow can cover both margins for just a few rows.
    both = np.count_nonzero(first & last)
    return bool(both and 2 * both > np.count_nonzero(raw.any(axis=1)))


def threshold_mask(
    gray: NDArray[Any], paper: NDArray[np.bool_], mode: str
) -> tuple[NDArray[np.bool_], str]:
    """Return the uncleaned perforation mask and the method actually used."""
    if mode not in ("auto", "adaptive", "bright_holes", "dark_holes"):
        raise ValueError(f"Unknown binarization mode: {mode!r}")
    if mode != "adaptive":
        split = _global_split(gray[paper], automatic=mode == "auto")
        if split is None:
            return np.zeros_like(paper), "global"
        cutoff, bright, separated = split
        if mode == "auto":
            if separated:
                raw = (gray >= cutoff if bright else gray < cutoff) & paper
                if not _covers_margin(raw, paper):
                    return raw, "global"
        elif mode == "bright_holes":
            return (gray >= cutoff) & paper, "global"
        else:
            return (gray < cutoff) & paper, "global"

    from perfora.pipeline.stages._adaptive import adaptive_mask

    return adaptive_mask(gray, paper), "adaptive"
