"""Local perforation contrast on shaded paper, with and without a roll mask."""

from __future__ import annotations

import json

import numpy as np
import pytest
from perfora import ImageSource, Session
from perfora.config import Config
from perfora.pipeline.stages.preprocess import binarize, binarize_in_roll

from tests.fixtures.synth import RollSpec, render


def _adaptive(gray: np.ndarray, paper: np.ndarray | None) -> np.ndarray:
    if paper is None:
        return binarize(
            gray, "adaptive", speckle_min_area_px=9, opening_kernel_px=3
        )
    return binarize_in_roll(
        gray, paper, "adaptive", speckle_min_area_px=9, opening_kernel_px=3
    )


def _shaded() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u, v = np.indices((240, 160))
    paper = (v >= np.maximum(4, 52 - u)) & (v < np.minimum(155, 108 + u))
    slots = np.zeros_like(paper)
    slots[64:97, 12:20] = True
    slots[104:190, 72:82] = True
    slots[191:222, 134:144] = True
    # The first hole is darker than the paper near the last one.
    gray = (50 + 0.62 * v + 0.15 * u + 54 * slots).astype(np.uint8)
    return gray, paper, slots


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("invert", [False, True])
@pytest.mark.parametrize("normalised", [False, True])
def test_adaptive_follows_local_paper_brightness(
    masked: bool, invert: bool, normalised: bool
) -> None:
    gray, paper, truth = _shaded()
    if invert:
        gray = 255 - gray
    if masked:
        gray[~paper] = 255
    if normalised:
        gray = gray.astype(np.float32) / 255
    before = gray.copy()
    result = _adaptive(gray, paper if masked else None)
    assert result.dtype == np.bool_
    assert result.shape == gray.shape
    np.testing.assert_array_equal(gray, before)
    assert np.count_nonzero(result & truth) >= 0.98 * truth.sum()
    assert np.count_nonzero(result & ~truth) <= 0.02 * truth.sum()


@pytest.mark.parametrize("slope", [0.0, 0.25])
@pytest.mark.parametrize("invert", [False, True])
def test_strong_holes_do_not_hide_fainter_holes(slope: float, invert: bool) -> None:
    _, v = np.indices((220, 220))
    gray = (60 + slope * v).astype(np.uint8)
    contrast = np.zeros_like(gray)
    contrast[45:84, 26:37] = 165
    contrast[62:97, 67:78] = 165
    contrast[100:138, 124:135] = 40
    contrast[150:189, 172:183] = 40
    gray += contrast
    result = _adaptive(255 - gray if invert else gray, None)
    for delta in (40, 165):
        assert result[contrast == delta].mean() >= 0.95
    assert np.count_nonzero(result & (contrast == 0)) < 0.02 * result.sum()


@pytest.mark.parametrize("invert", [False, True])
def test_vertical_banding_is_weaker_than_the_slots(invert: bool) -> None:
    gray, paper, truth = _shaded()
    v = np.arange(gray.shape[1])
    bands = 16 * np.sin(2 * np.pi * v / 24)
    scan = np.clip(gray + bands + 42 * truth, 0, 255).astype(np.uint8)
    result = _adaptive(255 - scan if invert else scan, paper)
    assert result[truth].mean() > 0.98
    assert np.count_nonzero(result & ~truth) <= 0.02 * truth.sum()


def test_blurred_leader_with_a_shadow_stays_blank() -> None:
    import cv2

    u, v = np.indices((450, 360))
    paper = np.abs(2 * v / 360 - 1) <= np.minimum(1, 0.3 + 6 * u / 450)
    gray = 180 + 0.025 * v + 12 * np.sin(6 * u / 450) - 60 * (v > 0.46 * 360)
    scan = np.where(paper, gray, 15).astype(np.float32)
    blurred = cv2.GaussianBlur(scan, (0, 0), 1.25).astype(np.uint8)
    assert not _adaptive(blurred, paper).any()


@pytest.mark.parametrize("width", [5, 23])
def test_long_slots_of_different_widths_on_a_narrow_crop(width: int) -> None:
    u, v = np.indices((140, 100))
    truth = (np.abs(v - 50) < width / 2) & (u > 30) & (u < 115)
    gray = (70 + 0.31 * v + 75 * truth).astype(np.uint8)
    result = _adaptive(gray, None)
    assert result[truth].mean() >= 0.98
    assert np.count_nonzero(result & ~truth) <= 0.02 * truth.sum()


@pytest.mark.parametrize("invert", [False, True])
@pytest.mark.parametrize("dense", [False, True])
def test_polarity_with_a_single_hole_or_dense_chord(
    invert: bool, dense: bool
) -> None:
    u, v = np.indices((280, 380))
    paper = (v >= 7) & (v < 373)
    if dense:
        # A chord covers more than half of the available paper.
        lanes = (v >= 20) & (v < 360) & ((v - 20) % 17 < 11)
        truth = lanes & (u > 16) & (u < 264)
    else:
        # One punch is too small to affect the brightness percentiles.
        truth = (v >= 290) & (v < 297) & (u > 89) & (u < 110)
    gray = (60 + 0.11 * v + 0.06 * u + 90 * truth).astype(np.uint8)
    gray[~paper] = 255
    result = _adaptive(255 - gray if invert else gray, paper)
    assert result[truth].mean() >= 0.98
    assert np.count_nonzero(result & ~truth) <= 0.02 * truth.sum()


def test_no_paper_or_constant_paper_gives_an_empty_mask() -> None:
    gray = np.arange(49, dtype=np.uint8).reshape(7, 7)
    paper = np.zeros_like(gray, dtype=bool)
    assert not _adaptive(gray, paper).any()
    paper[2, 3] = True
    assert not _adaptive(gray, paper).any()


def test_adaptive_honours_speckle_and_opening_settings() -> None:
    gray = np.full((100, 80), 70, dtype=np.uint8)
    gray[10:14, 16:20] = 230
    gray[60:90, 30:32] = 230
    gray[40:65, 50:60] = 230
    result = binarize(gray, "adaptive", speckle_min_area_px=20, opening_kernel_px=3)
    expected = np.zeros_like(gray, dtype=bool)
    expected[40:65, 50:60] = True
    np.testing.assert_array_equal(result, expected)


def test_scanner_bed_cannot_bias_the_local_background() -> None:
    gray, paper, truth = _shaded()
    a = _adaptive(np.where(paper, gray, 0), paper)
    b = _adaptive(np.where(paper, gray, 255), paper)
    np.testing.assert_array_equal(a, b)
    assert not a[~paper].any()
    assert a[truth].mean() >= 0.98


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("lighting", ["uniform", "gradient", "shadow"])
def test_blank_paper_stays_blank(masked: bool, lighting: str) -> None:
    gray, paper, _ = _shaded()
    gray[:] = 120
    if lighting != "uniform":
        gray[:] = np.linspace(60, 180, gray.shape[1])
    if lighting == "shadow":
        gray[:, 70:] -= 55
    result = _adaptive(gray, paper if masked else None)
    assert not result.any()


@pytest.mark.parametrize("regime", ["bright_holes", "dark_holes"])
def test_adaptive_session_recovers_notes_under_uneven_lighting(regime: str) -> None:
    spec = RollSpec(
        n_lanes=20, dpi=150, illumination=0.45, regime=regime, noise=3
    )
    scan, truth = render(spec)
    source = ImageSource(scan, dpi=spec.dpi)
    s = Session(source)
    s.run_to("preprocess")
    original = s.ctx.mask.copy()
    s.apply_override(binarization_mode="adaptive")
    assert s.cursor == 0
    doc = s.run_all()
    assert doc.lane_model.n_lanes == spec.n_lanes
    assert doc.lane_model.pitch_mm == pytest.approx(spec.pitch_mm, rel=0.01)
    assert len(doc.notes) == len(truth.notes)
    for note, expected in zip(doc.notes, truth.notes, strict=True):
        assert note.lane == expected.lane
        assert note.u_start_mm == pytest.approx(expected.u_start_mm, abs=0.5)
        assert note.u_end_mm == pytest.approx(expected.u_end_mm, abs=0.5)
    assert s.preview("preprocess").summary["mode"] == "adaptive"
    restored = Session.restore(json.loads(json.dumps(s.snapshot())), source)
    np.testing.assert_array_equal(restored.ctx.mask, s.ctx.mask)
    assert restored.ctx.notes == doc.notes
    s.apply_override(binarization_mode=None)
    s.run_to("preprocess")
    np.testing.assert_array_equal(s.ctx.mask, original)


@pytest.mark.parametrize("mode", ["auto", "bright_holes", "dark_holes"])
def test_global_modes_keep_their_polarity(mode: str) -> None:
    gray = np.full((80, 48), 180, dtype=np.uint8)
    gray[12:50, 14:24] = 30
    paper = np.ones_like(gray, dtype=bool)
    expected = gray == (180 if mode == "bright_holes" else 30)
    cfg = Config()
    opts = dict(
        speckle_min_area_px=cfg.speckle_min_area_px,
        opening_kernel_px=cfg.opening_kernel_px,
    )
    np.testing.assert_array_equal(binarize(gray, mode, **opts), expected)
    np.testing.assert_array_equal(binarize_in_roll(gray, paper, mode, **opts), expected)
