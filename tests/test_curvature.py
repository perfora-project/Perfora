"""Curvature must improve lane assignment without moving the source geometry."""

from __future__ import annotations

import json
from dataclasses import replace

import cv2
import numpy as np
import pytest
from perfora import ImageSource, Session
from perfora.config import Config
from perfora.model.document import RollDocument, TextScope
from perfora.pipeline.overrides import NoteEdit, TextEdit
from perfora.pipeline.stages.text import TextStage
from perfora.sources.base import RollImage
from perfora.text.base import DetBox
from perfora.text.engine import TextEngine

from tests.fixtures.synth import RollSpec, render


def _scan(
    amplitude: float = 0.8,
    vary_width: bool = False,
    *,
    regime: str = "bright_holes",
    illumination: float = 0.0,
    noise: float = 0.0,
) -> tuple[Session, RollDocument]:
    """Bend the paper and punches together, leaving all travel positions intact."""
    spec = RollSpec(
        n_lanes=16, dpi=127, pitch_mm=3.2, roll_length_mm=160,
        regime=regime, illumination=illumination, noise=noise,
    )
    spec.notes = [
        (lane, u, u + 3)
        for lane in range(spec.n_lanes)
        for u in (7 + (lane % 4) + 20 * k for k in range(8))
    ]
    image, truth = render(spec)
    rows = np.arange(image.shape[0]) - image.shape[0] / 2
    px_per_mm = spec.dpi / 25.4
    wave = np.cos(4 * np.pi * rows / (spec.roll_length_mm * px_per_mm))
    displacement = amplitude * spec.pitch_mm * px_per_mm * wave
    if vary_width:
        height, width = image.shape[:2]
        u, v = np.indices((height, width), dtype=np.float32)
        scale = 1 + 0.05 * np.cos(2 * np.pi * rows / (spec.roll_length_mm * px_per_mm))
        sample = (v - width / 2 - displacement[:, None]) / scale[:, None] + width / 2
        image = cv2.remap(
            image, sample.astype(np.float32), u, cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    else:
        for row, shift in zip(image, np.rint(displacement).astype(int), strict=True):
            row[:] = np.roll(row, shift, axis=0)
    return Session(ImageSource(image, dpi=spec.dpi)), truth


@pytest.mark.parametrize(
    ("amplitude", "vary_width"), [(0.35, False), (0.8, False), (0.875, True)]
)
def test_curved_roll_recovers_lanes_and_travel(
    amplitude: float, vary_width: bool
) -> None:
    s, truth = _scan(amplitude, vary_width)
    s.run_to("holes")
    holes = s.ctx.holes.copy()
    image = s.ctx.image.gray.copy()
    doc = s.run_all()

    assert doc.lane_model.n_lanes == 16
    assert doc.lane_model.pitch_mm == pytest.approx(3.2, rel=0.01)
    assert len(doc.notes) == len(truth.notes) == 128
    for note, expected in zip(doc.notes, truth.notes, strict=True):
        assert note.lane == expected.lane
        assert note.u_start_mm == pytest.approx(expected.u_start_mm, abs=0.2)
        assert note.u_end_mm == pytest.approx(expected.u_end_mm, abs=0.2)
    assert not doc.review_queue
    assert s.ctx.holes == holes
    np.testing.assert_array_equal(s.ctx.image.gray, image)


def test_opencv_mask_keeps_the_same_curved_lanes() -> None:
    s, truth = _scan()
    # A custom source can supply a 0/255 mask, as accepted by preprocessing.
    s.ctx.image.roll_mask = s.ctx.image.roll_mask.astype(np.uint8) * 255
    s.run_to("notes")
    assert s.ctx.lane_model.n_lanes == 16
    assert [n.lane for n in s.ctx.notes] == [n.lane for n in truth.notes]


def test_lane_and_note_overlays_track_the_original_holes() -> None:
    s, _ = _scan()
    s.run_to("notes")
    lanes = s.preview("lanes")
    assert lanes.summary["curvature_corrected"]
    paths = [o.data for o in lanes.overlays if o.kind == "polyline"]
    assert len(paths) == 16
    curves = [np.asarray(path) for path in paths]
    spans = s.preview("notes").overlays[0].data
    for hole in s.ctx.holes:
        u, v = hole.centroid_px
        assert any(abs(np.interp(u, p[:, 1], p[:, 0]) - v) < 2 for p in curves)
        assert any(u0 <= u <= u1 and v0 <= v <= v1 for u0, v0, u1, v1 in spans)
    assert lanes.rasterize(s.ctx.image).shape[:2] == s.ctx.image.gray.shape


def test_disable_and_reenable_curvature_in_a_session() -> None:
    s, truth = _scan()
    corrected = s.run_all()
    holes = s.ctx.holes
    assert [n.lane for n in corrected.notes] == [n.lane for n in truth.notes]
    s.apply_override(lane_curvature=False)
    assert s.cursor == 2 and s.ctx.holes is holes
    raw = s.run_all()
    assert raw.notes != corrected.notes
    assert not s.preview("lanes").summary["curvature_corrected"]
    replay = Session.restore(json.loads(json.dumps(s.snapshot())), s.source)
    assert replay.ctx.notes == raw.notes
    s.apply_override(lane_curvature=None)
    assert s.run_all() == corrected


def test_held_out_section_can_veto_a_better_overall_fit() -> None:
    s, _ = _scan()
    s.run_to("holes")
    paper = s.ctx.image.roll_mask
    assert paper is not None
    # The second quarter disagrees slightly with the holes. Pooling all
    # four would hide that the original grid predicts this section better.
    for row in paper[200:400]:
        row[:] = np.roll(row, 2 if np.argmax(row) < 13 else -2)
    s.run_to("notes")
    assert not s.preview("lanes").summary["curvature_corrected"]
    original = s.ctx.notes
    s.apply_override(lane_curvature=False)
    s.run_to("notes")
    assert s.ctx.notes == original


def test_explicit_grid_and_separate_axis_calibration() -> None:
    source = _scan()[0].source
    s = Session(source, config=Config(lane_curvature=False))
    cal = s.ctx.image.calibration
    s.ctx.image.calibration = replace(cal, mm_per_px_u=0.4)
    s.run_to("lanes")
    assert not s.preview("lanes").summary["curvature_corrected"]

    s.apply_override(
        lane_curvature=True, lane_v0_mm=8.6, lane_pitch_mm=3.2, n_lanes=16
    )
    s.run_to("notes")
    assert s.preview("lanes").summary["curvature_corrected"]
    assert s.ctx.lane_model.v0_mm == pytest.approx(8.6)
    assert s.ctx.lane_model.pitch_mm == pytest.approx(3.2)
    assert [n.lane for n in s.ctx.notes] == [i for i in range(16) for _ in range(8)]
    assert s.ctx.notes[0].u_start_mm == pytest.approx(14.0)
    assert not s.ctx.review


@pytest.mark.parametrize("regime", ["bright_holes", "dark_holes"])
def test_shaded_curve_preserves_silent_lane_zero_and_mask(regime: str) -> None:
    s, truth = _scan(regime=regime, illumination=0.45, noise=3)
    s.apply_override(binarization_mode="adaptive")
    s.run_to("notes")
    # The bend moves paper and holes together. The 60 mm sheet stays
    # 300 px wide at 127 dpi, even where the lighting is weakest.
    mask = s.ctx.image.roll_mask
    assert mask is not None
    assert np.median(mask.sum(axis=1)) == pytest.approx(300, abs=1)
    assert s.preview("lanes").summary["curvature_corrected"]
    assert [n.lane for n in s.ctx.notes] == [n.lane for n in truth.notes]
    assert len(s.ctx.holes) == len(truth.notes)

    # Leave a silent lane before the first punch in the straightened grid.
    holes = s.ctx.holes
    s.apply_override(lane_v0_mm=5.4, lane_pitch_mm=3.2, n_lanes=17)
    doc = s.run_all()
    assert s.ctx.holes is holes
    assert s.ctx.lane_curve is not None
    assert doc.lane_model.v0_mm == 5.4
    assert doc.lane_model.n_lanes == 17
    for note, expected in zip(doc.notes, truth.notes, strict=True):
        assert note.lane == expected.lane + 1
        assert note.u_start_mm == pytest.approx(expected.u_start_mm, abs=0.2)
        assert note.u_end_mm == pytest.approx(expected.u_end_mm, abs=0.2)
    replay = Session.restore(json.loads(json.dumps(s.snapshot())), s.source)
    assert replay.ctx.notes == doc.notes
    np.testing.assert_array_equal(replay.ctx.mask, s.ctx.mask)
    assert replay.ctx.lane_curve is not None


def test_manual_timeline_links_follow_curved_lanes_after_note_removal() -> None:
    class Detector:
        id = "fixture"

        def detect(self, image: RollImage) -> list[DetBox]:
            return [DetBox((29, 240, 2, 4))]

    s, _ = _scan()
    s.ctx.config = replace(s.ctx.config, header_frac=0.4)
    s.apply_override(note_edits=[NoteEdit(op="remove", ref_id=0)])
    s.run_to("notes")
    stage = TextStage(TextEngine(Detector(), []))
    stage.run(s.ctx)
    (original,) = s.ctx.texts
    assert original.scope == TextScope.GLOBAL_HEADER
    assert not original.associated_note_ids

    # Both boxes sit on the third punch of lane 0, now note index 1.
    s.apply_override(
        text_edits=[
            TextEdit(op="set_scope", ref_id=0, scope="timeline"),
            TextEdit(
                op="add", text="p", scope="timeline", bbox_mm=(48, 5.8, 48.8, 6.2)
            ),
        ]
    )
    stage.run(s.ctx)
    edited, added = s.ctx.texts
    assert edited.associated_note_ids == added.associated_note_ids == (1,)
    assert edited.bbox_mm == original.bbox_mm
    assert added.bbox_mm.v_span == pytest.approx((5.8, 6.2))
    assert edited.needs_review and not added.needs_review


def test_extra_lanes_need_evidence_between_the_occupied_lanes() -> None:
    # A half-pitch comb can predict the held-out holes almost perfectly
    # while doubling every lane number. All 13 lanes here are in use.
    spec = RollSpec(
        n_lanes=13, margin_mm=6.2, pitch_mm=3.2, dpi=254, roll_length_mm=128
    )
    rng = np.random.default_rng(1)
    spec.notes = [
        (lane, u, u + rng.uniform(1.4, 8.8))
        for lane in range(spec.n_lanes)
        for u in 32 * np.arange(4) + rng.uniform(3, 18, 4)
    ]
    image, _ = render(spec)
    rows = np.arange(len(image)) - len(image) / 2
    shifts = np.rint(10 * np.sin(rows * 3 * np.pi / 1280 + 0.2)).astype(int)
    for row, shift in zip(image, shifts, strict=True):
        row[:] = np.roll(row, shift, axis=0)
    s = Session(ImageSource(image, dpi=spec.dpi))
    s.run_to("notes")
    assert s.ctx.lane_model.pitch_mm == pytest.approx(spec.pitch_mm, rel=0.1)


def test_text_is_associated_in_lane_coordinates_but_keeps_its_scan_box() -> None:
    class Detector:
        id = "fixture"

        def detect(self, image: RollImage) -> list[DetBox]:
            # The third note of lane zero bends left at 48 mm.
            return [DetBox((31, 240, 2, 4))]

    s, _ = _scan()
    s.run_to("notes")
    TextStage(TextEngine(Detector(), [])).run(s.ctx)
    (region,) = s.ctx.texts
    assert region.scope == TextScope.TIMELINE
    assert region.associated_note_ids == (2,)
    assert region.bbox_mm.v_span == pytest.approx((6.2, 6.6))


@pytest.mark.parametrize(
    "edges", ["straight", "missing", "ragged", "taper", "misleading"]
)
def test_straight_notes_reject_misleading_edges(edges: str) -> None:
    s, truth = _scan(0.0)
    s.run_to("holes")
    paper = s.ctx.image.roll_mask
    assert paper is not None
    if edges == "missing":
        s.ctx.image.roll_mask = None
    elif edges != "straight":
        # Keep the holes straight. Even a smooth change in both margins
        # doesn't warrant a correction unless the notes follow it.
        for i, row in enumerate(paper):
            offset = round(12 * np.sin(4 * np.pi * i / len(paper)))
            if edges == "ragged":
                row[: abs(offset)] = False
            elif edges == "taper":
                inset = round(30 * i / len(paper))
                row[:inset] = False
                row[len(row) - inset :] = False
            else:
                row[: 12 + offset] = False
                row[len(row) - 12 + offset :] = False
    s.run_to("notes")
    assert [n.lane for n in s.ctx.notes] == [n.lane for n in truth.notes]
    assert not s.ctx.review
    assert not s.preview("lanes").summary["curvature_corrected"]
