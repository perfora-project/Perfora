"""Perforation masks on shaded scans and individual watershed components."""

from __future__ import annotations

import json

import numpy as np
import pytest
from perfora import ImageSource, Session, VideoSource
from perfora.pipeline.stages.holes import _watershed_labels
from perfora.pipeline.stages.preprocess import binarize, binarize_in_roll

from tests.fixtures.synth import RollSpec, render, synth_video


def _mask(
    gray: np.ndarray, paper: np.ndarray | None = None, mode: str = "auto"
) -> np.ndarray:
    opts = dict(speckle_min_area_px=9, opening_kernel_px=3)
    if paper is None:
        return binarize(gray, mode, **opts)
    return binarize_in_roll(gray, paper, mode, **opts)


@pytest.mark.parametrize("floating", [False, True])
@pytest.mark.parametrize("masked", [False, True])
def test_global_threshold_keeps_the_entire_lower_bin(
    masked: bool, floating: bool
) -> None:
    # With a floating histogram, the bin containing 90 is centred at
    # 89.97. Comparing the grey values with that centre splits the paper.
    gray = np.full((160, 120), 89, dtype=np.uint8)
    gray[:, ::2] = 90
    gray[20:130, 24:34] = 255
    truth = gray == 255
    paper = np.ones_like(truth) if masked else None
    scan = gray.astype(np.float32) / 255 if floating else gray
    for mode in ("auto", "bright_holes"):
        np.testing.assert_array_equal(_mask(scan, paper, mode), truth)
    np.testing.assert_array_equal(_mask(scan, paper, "dark_holes"), ~truth)


@pytest.mark.parametrize("invert", [False, True])
@pytest.mark.parametrize("masked", [False, True])
def test_auto_recovers_holes_on_both_ends_of_a_gradient(
    invert: bool, masked: bool
) -> None:
    _, v = np.indices((200, 180))
    truth = np.zeros(v.shape, dtype=bool)
    truth[20:90, 18:28] = True
    truth[80:130, 78:88] = True
    truth[110:185, 153:163] = True
    gray = (45 + 0.8 * v + 54 * truth).astype(np.uint8)
    if invert:
        gray = 255 - gray
    paper = (v > 6) & (v < 173) if masked else None
    if paper is not None:
        gray[~paper] = 0
    original = gray.copy()
    result = _mask(gray, paper)
    np.testing.assert_array_equal(gray, original)
    assert result.dtype == np.bool_
    assert result[truth].mean() > 0.98
    assert np.count_nonzero(result & ~truth) < 0.02 * truth.sum()
    if paper is not None:
        assert not result[~paper].any()


@pytest.mark.parametrize("invert", [False, True])
def test_auto_includes_a_fainter_group_of_punches(invert: bool) -> None:
    gray = np.full((180, 160), 65, dtype=np.uint8)
    gray[50:85, 15:22] = 222
    gray[50:85, 90:97] = 105
    truth = gray > 65
    scan = 255 - gray if invert else gray
    np.testing.assert_array_equal(_mask(scan), truth)
    # An explicit polarity still requests the single global Otsu split.
    mode = "dark_holes" if invert else "bright_holes"
    np.testing.assert_array_equal(_mask(scan, mode=mode), gray == 222)


@pytest.mark.parametrize("invert", [False, True])
def test_auto_can_find_punches_covering_most_of_the_sheet(invert: bool) -> None:
    u, v = np.indices((280, 380))
    truth = (v >= 20) & (v < 360) & ((v - 20) % 17 < 11) & (u > 16) & (u < 264)
    assert truth.mean() > 0.5
    gray = np.where(truth, 210, 60).astype(np.uint8)
    np.testing.assert_array_equal(_mask(255 - gray if invert else gray), truth)


@pytest.mark.parametrize("lighting", ["flat", "gradient", "shadow", "cross_shadow"])
def test_auto_keeps_blank_paper_empty(lighting: str) -> None:
    gray = np.full((180, 140), 140, dtype=np.uint8)
    if lighting == "gradient":
        gray[:] = np.linspace(55, 210, gray.shape[1])
    if lighting == "shadow":
        gray[:, :42] -= 70
    if lighting == "cross_shadow":
        gray[:35] -= 70
    assert not _mask(gray).any()
    assert not _mask(gray, np.zeros_like(gray, dtype=bool)).any()


def test_preview_shows_automatic_choice_and_forced_mode_after_replay() -> None:
    spec = RollSpec(n_lanes=20, dpi=150, illumination=0.45, regime="dark_holes")
    scan, truth = render(spec)
    source = ImageSource(scan, dpi=spec.dpi)
    s = Session(source)
    doc = s.run_all()
    automatic = s.ctx.mask.copy()
    preview = s.preview("preprocess")
    assert preview.summary["mode"] == "auto"
    assert preview.summary["threshold_method"] == "adaptive"
    assert len(doc.notes) == len(truth.notes)
    assert [n.lane for n in doc.notes] == [n.lane for n in truth.notes]
    s.apply_override(binarization_mode="dark_holes")
    s.run_to("preprocess")
    assert s.preview("preprocess").summary["threshold_method"] == "global"
    restored = Session.restore(json.loads(json.dumps(s.snapshot())), source)
    np.testing.assert_array_equal(restored.ctx.mask, s.ctx.mask)
    restored.apply_override(binarization_mode=None)
    restored.run_to("preprocess")
    assert restored.preview("preprocess").summary["threshold_method"] == "adaptive"
    np.testing.assert_array_equal(restored.ctx.mask, automatic)


@pytest.mark.parametrize("dpi", [127, 150])
def test_video_interpolation_does_not_create_a_faint_punch_class(dpi: int) -> None:
    spec = RollSpec(dpi=dpi, roll_length_mm=80, n_lanes=12)
    frames, _, _ = synth_video(spec, base_speed_px=1.0, wobble_px=3.0)
    s = Session(VideoSource(frames, dpi=dpi))
    s.run_to("lanes")
    assert s.ctx.lane_model.pitch_mm == pytest.approx(spec.pitch_mm, rel=0.02)
    auto = s.ctx.mask.copy()
    s.apply_override(binarization_mode="bright_holes")
    s.run_to("preprocess")
    np.testing.assert_array_equal(auto, s.ctx.mask)


def test_auto_keeps_global_threshold_for_clear_paper() -> None:
    spec = RollSpec(n_lanes=20, dpi=150)
    s = Session(ImageSource(render(spec)[0], dpi=spec.dpi))
    s.run_to("preprocess")
    assert s.preview("preprocess").summary["threshold_method"] == "global"


def test_watershed_preserves_flat_ridges_and_separate_edge_punches() -> None:
    mask = np.zeros((160, 120), dtype=bool)
    mask[15:141, 25:35] = True
    mask[:4, 88:92] = True
    labels = _watershed_labels(mask, 4)
    np.testing.assert_array_equal(labels > 0, mask)
    assert len(np.unique(labels[mask])) == 2
    assert labels[15, 25] == labels[140, 34]


@pytest.mark.parametrize("width", [7, 10])
def test_watershed_does_not_seed_the_bridge_between_slots(width: int) -> None:
    mask = np.zeros((150, 120), dtype=bool)
    mask[20:129, 34:34 + width] = True
    mask[14:115, 64:64 + width] = True
    mask[75:77, 34:70] = True
    labels = _watershed_labels(mask, 5)
    np.testing.assert_array_equal(labels > 0, mask)
    assert len(np.unique(labels[mask])) == 2
    assert labels[23, 36] == labels[120, 36] != labels[23, 66]


def test_watershed_keeps_a_flat_component_filling_the_crop() -> None:
    mask = np.ones((2, 12), dtype=bool)
    np.testing.assert_array_equal(_watershed_labels(mask, 4), 1)


def test_watershed_spacing_does_not_suppress_a_neighbouring_component() -> None:
    mask = np.zeros((50, 60), dtype=bool)
    mask[8:20, 5:17] = True
    mask[10:15, 18:23] = True
    mask[35:38, 45:48] = True
    labels = _watershed_labels(mask, 12)
    np.testing.assert_array_equal(labels > 0, mask)
    assert len(np.unique(labels[mask])) == 3
