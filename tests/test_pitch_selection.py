"""Whole-roll pitch selection and harmonic alternatives in the lane preview."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import perfora
import pytest
from perfora import ImageSource, Session
from perfora.config import Config
from perfora.pipeline import Overrides
from perfora.pipeline._pitch import centroid_skew

from tests.fixtures.synth import RollSpec, render


def _alternating(*extra: int) -> ImageSource:
    # A single row of chords on even lanes. Only the shorter second row
    # distinguishes a 3 mm pitch from a 6 mm pitch.
    spec = RollSpec(
        dpi=254,
        n_lanes=21,
        notes=[(lane, 15, 21) for lane in range(0, 21, 2)]
        + [(lane, 30, 32) for lane in extra],
    )
    return ImageSource(render(spec)[0], dpi=spec.dpi)


def test_half_pitch_cannot_win_by_inserting_empty_lanes() -> None:
    # The discrete FFT peak is near 15 px, but successive occupied lanes
    # are about 30 px apart. The estimated grid used to have 37 lanes.
    spec = RollSpec(n_lanes=19, pitch_mm=3.2, margin_mm=5.5, dpi=238)
    scan, _ = render(spec)
    doc = perfora.process(ImageSource(scan, dpi=spec.dpi))
    assert doc.lane_model.pitch_mm == pytest.approx(3.2, rel=0.01)
    assert doc.lane_model.n_lanes == 19
    assert [note.lane for note in doc.notes] == list(range(19))
    assert not any(r.ref_kind == "lane_model" for r in doc.review_queue)


def test_subpixel_grid_does_not_pick_up_skew_from_rounding() -> None:
    spec = RollSpec(n_lanes=15, dpi=254)
    s = Session(ImageSource(render(spec)[0], dpi=spec.dpi))
    s.run_to("holes")
    # Simulate the subpixel positions after paper-edge correction. The
    # centroids are on a perfect grid, but its period is not integral.
    s.ctx.holes = [
        replace(h, centroid_px=(60 + (j % 4) * 75, 60 + j * 30.33))
        for j, h in enumerate(s.ctx.holes)
    ]
    s.run_to("lanes")
    assert s.ctx.debug["lane_skew_mm"] == pytest.approx(0.0)


def test_skew_requires_measurable_drift_across_the_observed_rows() -> None:
    # A short validation band can appear to tilt by a fraction of a pixel.
    # Extrapolating that slope to the next band shifts the entire grid.
    rows = np.linspace(0, 100, 12)
    centres = 45 + 19.3 * np.arange(len(rows))
    assert centroid_skew(rows, centres + 0.006 * rows, 19.3, Config()) == 0.0
    rows *= 5
    assert centroid_skew(rows, centres + 0.006 * rows, 19.3, Config()) == pytest.approx(
        0.006
    )


def test_single_fragment_cannot_force_pitch_narrower_than_punches() -> None:
    spec = RollSpec(n_lanes=15, dpi=254)
    s = Session(ImageSource(render(spec)[0], dpi=spec.dpi))
    s.run_to("holes")
    fragment = replace(
        s.ctx.holes[0], centroid_px=(795.0, 105.0), bbox_px=(785, 97, 805, 114)
    )
    s.ctx.holes.append(fragment)
    doc = s.run_all()
    assert doc.lane_model.pitch_mm == pytest.approx(3.0, abs=0.01)
    assert doc.lane_model.n_lanes == 15
    assert any(r.reason.value == "ambiguous_lane" for r in doc.review_queue)


def test_repeated_punches_on_one_intermediate_lane_still_prompt_review() -> None:
    s = Session(_alternating(3))
    s.run_to("holes")
    short = max(s.ctx.holes, key=lambda h: h.centroid_px[0])
    top, left, bottom, right = short.bbox_px
    repeat = replace(
        short,
        centroid_px=(short.centroid_px[0] + 100, short.centroid_px[1]),
        bbox_px=(top + 100, left, bottom + 100, right),
    )
    s.ctx.holes.append(repeat)
    s.run_to("lanes")
    assert s.preview("lanes").summary["alternative_pitch_mm"] == pytest.approx(6.0)


def test_short_intervening_notes_rule_out_double_pitch() -> None:
    doc = Session(_alternating(3, 9)).run_all()
    assert doc.lane_model.pitch_mm == pytest.approx(3.0, abs=0.01)
    assert doc.lane_model.confidence > 0.95
    assert [n.lane for n in doc.notes] == sorted([*range(0, 21, 2), 3, 9])
    assert not any(r.ref_kind == "lane_model" for r in doc.review_queue)


def test_one_intervening_punch_keeps_both_grids_visible() -> None:
    s = Session(_alternating(3))
    s.run_to("lanes")
    assert s.ctx.lane_model.pitch_mm == pytest.approx(3.0, abs=0.01)
    assert s.preview("lanes").summary["alternative_pitch_mm"] == pytest.approx(6.0)
    assert len(s.ctx.review) == 1
    assert 3 in [n.lane for n in s.run_all().notes]


def test_silent_intermediate_lanes_prompt_one_grid_review(tmp_path: Path) -> None:
    s = Session(_alternating())
    doc = s.run_all()
    assert doc.lane_model.pitch_mm == pytest.approx(6.0, abs=0.01)
    assert s.preview("lanes").summary["alternative_pitch_mm"] == pytest.approx(3.0)
    flag, = [r for r in doc.review_queue if r.ref_kind == "lane_model"]
    assert flag.reason.value == "ambiguous_pitch"
    assert flag.ref_id == 0
    assert flag.confidence == doc.lane_model.confidence < 1
    path = tmp_path / "alternating.perfora.json"
    perfora.write(doc, path)
    assert perfora.read(path) == doc

    s.rerun_from("lanes")
    assert s.ctx.review == doc.review_queue
    s.apply_override(resolved_reviews={("lane_model", 0)})
    accepted = s.run_all()
    assert not any(r.ref_kind == "lane_model" for r in accepted.review_queue)
    assert accepted.lane_model == doc.lane_model
    replay = Session.restore(json.loads(json.dumps(s.snapshot())), s.source)
    assert replay.ctx.review == accepted.review_queue
    replay.apply_override(resolved_reviews=set())
    assert replay.run_all().review_queue == doc.review_queue

    replay.apply_override(lane_pitch_mm=3.0)
    fixed = replay.run_all()
    assert [n.lane for n in fixed.notes] == list(range(0, 21, 2))
    assert not any(r.ref_kind == "lane_model" for r in fixed.review_queue)
    assert replay.preview("lanes").summary.get("alternative_pitch_mm") is None


def test_alternative_respects_pitch_search_bounds() -> None:
    s = Session(_alternating(3), config=Config(max_pitch_px=50))
    doc = s.run_all()
    assert doc.lane_model.pitch_mm == pytest.approx(3.0, abs=0.01)
    assert not any(r.ref_kind == "lane_model" for r in doc.review_queue)
    assert "alternative_pitch_mm" not in s.preview("lanes").summary


def test_supplied_count_or_pitch_takes_precedence() -> None:
    for cfg, ov in [
        (Config(n_lanes=21), Overrides()),
        (Config(), Overrides(n_lanes=21)),
        (Config(), Overrides(lane_pitch_mm=3.0, lane_v0_mm=6.0)),
    ]:
        doc = Session(_alternating(), config=cfg, overrides=ov).run_all()
        assert doc.lane_model.n_lanes == 21
        assert doc.lane_model.pitch_mm == pytest.approx(3.0, abs=0.01)
        assert not any(r.ref_kind == "lane_model" for r in doc.review_queue)
