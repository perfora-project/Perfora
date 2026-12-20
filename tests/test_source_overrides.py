"""Source corrections through Session, including replay from a JSON snapshot."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from perfora import ImageSource, Session, VideoSource
from perfora.config import Config
from perfora.errors import PerforaError
from perfora.pipeline import Overrides

from tests.fixtures.synth import RollSpec, render, synth_video


def test_image_override_rebuilds_from_original_and_clears_results() -> None:
    spec = RollSpec()
    bgr, _ = render(spec)
    source = ImageSource(bgr, physical_width_mm=spec.roll_width_mm)
    session = Session(source, config=Config(min_note_len_mm=20))
    before = session.run_all()
    assert before.review_queue and session.ctx.debug
    original = session.ctx.image

    session.apply_override(orientation="rot90", n_lanes=spec.n_lanes)
    rotated = session.ctx.image
    np.testing.assert_array_equal(rotated.gray, np.rot90(original.gray, -1))
    assert rotated.calibration.mm_per_px_v == pytest.approx(
        spec.roll_width_mm / rotated.gray.shape[1]
    )
    assert session.cursor == 0 and session.preview() is None
    assert session.ctx.mask is None and session.ctx.holes == []
    assert session.ctx.lane_model is None
    assert session.ctx.texts == session.ctx.notes == session.ctx.review == []
    assert session.ctx.debug == {}
    assert session.ctx.overrides.n_lanes == spec.n_lanes
    np.testing.assert_array_equal(source.to_roll_image().gray, original.gray)

    session.step()
    session.apply_override(orientation="rot90")
    assert session.ctx.image is rotated and session.cursor == 1
    session.apply_override(orientation=None)
    np.testing.assert_array_equal(session.ctx.image.gray, original.gray)
    assert session.ctx.image.calibration == original.calibration
    assert session.ctx.overrides.n_lanes == spec.n_lanes
    session.apply_override(n_lanes=None)
    assert session.run_all().notes == before.notes


def test_seeded_corners_and_orientation_replay_before_preprocessing() -> None:
    spec = RollSpec(dpi=254)
    bgr, _ = render(spec)
    # The source downsizes this scan. The user supplies original pixel coordinates.
    cfg = Config(max_image_px=700)
    source = ImageSource(bgr, dpi=spec.dpi, orientation="rot90", config=cfg)
    corners = [(180, 180), (680, 180), (680, 1080), (180, 1080)]
    overrides = Overrides(page_corners_px=corners, orientation="as_is")
    session = Session(source, overrides=overrides)
    expected = ImageSource(
        bgr, dpi=spec.dpi, page_corners_px=corners, orientation="as_is", config=cfg
    ).to_roll_image()
    np.testing.assert_array_equal(session.ctx.image.gray, expected.gray)
    assert session.ctx.image.calibration == expected.calibration
    assert session.ctx.image.roll_mask is None
    session.run_to("preprocess")
    restored = Session.restore(json.loads(json.dumps(session.snapshot())), source)
    assert restored.cursor == 1
    np.testing.assert_array_equal(restored.ctx.image.color, expected.color)
    np.testing.assert_array_equal(restored.ctx.mask, session.ctx.mask)

    restored.apply_override(page_corners_px=None)
    assert restored.cursor == 0
    assert restored.ctx.image.gray.shape[0] > restored.ctx.image.gray.shape[1]
    restored.apply_override(orientation=None)
    np.testing.assert_array_equal(restored.ctx.image.gray, source.to_roll_image().gray)


def test_editing_the_same_corner_list_rebuilds_from_the_scan() -> None:
    bgr, _ = render(RollSpec())
    corners = [(100, 100), (400, 100), (400, 800), (100, 800)]
    session = Session(ImageSource(bgr), overrides=Overrides(page_corners_px=corners))
    session.step()
    snapshot = session.snapshot()

    # A UI may reuse its list of handles as the user drags an edge.
    corners[1:3] = [(500, 100), (500, 800)]
    assert session.snapshot() == snapshot
    session.apply_override(page_corners_px=corners)
    assert session.cursor == 0
    assert session.ctx.image.gray.shape == (700, 400)


def test_video_roi_and_travel_can_be_changed_and_reset_independently() -> None:
    spec = RollSpec(dpi=150, roll_length_mm=80, n_lanes=12)
    frames, _, _ = synth_video(spec, base_speed_px=3.0)
    h, w = frames[0].shape[:2]
    roi = (4, 0, w - 8, h)
    source = VideoSource(frames, travel="up", physical_width_mm=spec.roll_width_mm)
    session = Session(source, overrides=Overrides(roi_px=roi))
    cropped = session.ctx.image
    assert cropped.gray.shape[1] == w - 8
    assert cropped.calibration.mm_per_px_v == pytest.approx(
        spec.roll_width_mm / (w - 8)
    )
    session.step()
    session.apply_override(travel="down")
    assert session.cursor == 0 and session.ctx.mask is None
    np.testing.assert_array_equal(session.ctx.image.gray, cropped.gray[::-1])

    session.step()
    restored = Session.restore(json.loads(json.dumps(session.snapshot())), source)
    assert restored.cursor == 1
    np.testing.assert_array_equal(restored.ctx.image.gray, cropped.gray[::-1])
    np.testing.assert_array_equal(restored.ctx.mask, session.ctx.mask)
    restored.apply_override(roi_px=None)
    full = source.to_roll_image()
    assert full.gray.shape[1] == w
    np.testing.assert_array_equal(restored.ctx.image.gray, full.gray[::-1])
    restored.apply_override(travel=None)
    np.testing.assert_array_equal(restored.ctx.image.gray, full.gray)


def test_failed_source_edit_leaves_completed_session_usable(tmp_path: Path) -> None:
    spec = RollSpec()
    bgr, _ = render(spec)
    path = tmp_path / "scan.png"
    assert cv2.imwrite(str(path), bgr)
    session = Session(ImageSource(path, dpi=spec.dpi))
    before = session.run_all()
    image = session.ctx.image
    snapshot = session.snapshot()
    path.rename(tmp_path / "moved.png")

    with pytest.raises(PerforaError, match="unknown override"):
        session.apply_override(orientation="rot90", unknown=True)
    assert session.snapshot() == snapshot
    with pytest.raises(PerforaError, match="Cannot read image"):
        session.apply_override(orientation="rot90", n_lanes=7)
    assert session.snapshot() == snapshot
    assert session.ctx.image is image
    assert session.run_all() == before
    # No source file is needed for later-stage corrections.
    session.apply_override(n_lanes=spec.n_lanes, travel="down")
    assert session.run_all().lane_model.n_lanes == spec.n_lanes
    assert session.ctx.image is image
