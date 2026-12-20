"""Lane zero is a physical position, even when the first lanes are silent."""

from __future__ import annotations

import json
from pathlib import Path

import perfora
import pytest
from perfora import ImageSource, Session
from perfora.config import Config
from perfora.model.document import ReviewReason
from perfora.pipeline import Overrides

from tests.fixtures.synth import RollSpec, default_notes, render


@pytest.mark.parametrize(("first", "stop"), [(3, 16), (0, 13), (3, 14)])
@pytest.mark.parametrize("pitch", [None, 3.0])
def test_known_count_preserves_silent_edge_lanes(
    first: int, stop: int, pitch: float | None
) -> None:
    spec = RollSpec(n_lanes=16, dpi=254)
    spec.notes = default_notes(spec)[first:stop]
    scan, _ = render(spec)
    session = Session(
        ImageSource(scan, dpi=spec.dpi),
        config=Config(n_lanes=spec.n_lanes),
        overrides=Overrides(lane_v0_mm=spec.v0_mm, lane_pitch_mm=pitch),
    )

    doc = session.run_all()

    assert doc.lane_model.v0_mm == spec.v0_mm
    assert doc.lane_model.n_lanes == spec.n_lanes
    assert doc.lane_model.pitch_mm == pytest.approx(spec.pitch_mm, rel=0.01)
    assert [note.lane for note in doc.notes] == list(range(first, stop))
    assert not doc.review_queue


def test_wide_margins_do_not_double_measured_pitch() -> None:
    spec = RollSpec(n_lanes=8, margin_mm=10.0, dpi=254)
    spec.notes = default_notes(spec)[1:-1]
    scan, _ = render(spec)
    session = Session(
        ImageSource(scan, dpi=spec.dpi),
        overrides=Overrides(lane_v0_mm=spec.v0_mm, n_lanes=spec.n_lanes),
    )
    doc = session.run_all()

    assert doc.lane_model.pitch_mm == pytest.approx(spec.pitch_mm, rel=0.01)
    assert [n.lane for n in doc.notes] == list(range(1, 7))
    assert not doc.review_queue


def test_alternating_lanes_keep_their_numbers_along_the_roll() -> None:
    spec = RollSpec(n_lanes=33, pitch_mm=2.3, dpi=130)
    spec.roll_length_mm = spec.roll_width_mm * 2.5
    # Play the same even lanes near each end. A spurious skew correction
    # can move the second run to the neighbouring silent lanes.
    spec.notes = [
        (lane, u, u + 6.0)
        for lane in range(0, spec.n_lanes, 2)
        for u in (10.0 + lane % 5 * 4, spec.roll_length_mm - 30.0 + lane % 5 * 4)
    ]
    scan, truth = render(spec)
    session = Session(
        ImageSource(scan, dpi=spec.dpi),
        overrides=Overrides(lane_v0_mm=spec.v0_mm, n_lanes=spec.n_lanes),
    )
    doc = session.run_all()

    assert [n.lane for n in doc.notes] == [n.lane for n in truth.notes]
    assert not doc.review_queue


def test_sparse_asymmetric_grid_with_session_count() -> None:
    spec = RollSpec(n_lanes=19, dpi=254)
    notes = default_notes(spec)
    spec.notes = [notes[i] for i in (0, 3, 4, 16, 18)]
    scan, _ = render(spec)
    # Allow one extra, silent lane in the left margin. The supplied centre
    # is deliberately between pixels, and the rightmost lane is in use.
    origin = spec.v0_mm - spec.pitch_mm + 0.013
    session = Session(
        ImageSource(scan, dpi=spec.dpi),
        config=Config(n_lanes=spec.n_lanes),
        overrides=Overrides(lane_v0_mm=origin, n_lanes=spec.n_lanes + 1),
    )
    doc = session.run_all()

    assert doc.lane_model.v0_mm == origin
    assert doc.lane_model.n_lanes == spec.n_lanes + 1
    assert doc.lane_model.pitch_mm == pytest.approx(spec.pitch_mm, rel=0.01)
    assert [n.lane for n in doc.notes] == [1, 4, 5, 17, 19]
    assert not doc.review_queue


def test_zero_origin_auto_count_and_session_replay(tmp_path: Path) -> None:
    spec = RollSpec(n_lanes=16, dpi=254)
    spec.notes = default_notes(spec)[3:-2]
    scan, _ = render(spec)
    source = ImageSource(scan, dpi=spec.dpi)
    session = Session(source)
    session.apply_override(lane_pitch_mm=spec.pitch_mm)
    relative = session.run_all()
    assert relative.notes[0].lane == 0
    holes = session.ctx.holes

    # The margin is two pitches. With an origin at zero, the first note is
    # five pitches from the origin and the last is fifteen pitches away.
    session.apply_override(lane_v0_mm=0.0)
    assert session.cursor == 2 and session.ctx.holes is holes
    doc = session.run_all()
    assert doc.lane_model.v0_mm == 0.0
    assert doc.lane_model.n_lanes == 16
    assert [n.lane for n in doc.notes] == list(range(5, 16))
    assert session.preview("lanes").overlays[0].data[0] == 0.0
    fields = {f["key"]: f["current"] for f in session.interaction_points("lanes")}
    assert fields["lane_v0_mm"] == 0.0

    restored = Session.restore(json.loads(json.dumps(session.snapshot())), source)
    assert restored.ctx.lane_model == doc.lane_model
    assert restored.ctx.notes == doc.notes
    path = tmp_path / "anchored.perfora.json"
    perfora.write(doc, path)
    assert perfora.read(path) == doc

    session.apply_override(lane_v0_mm=None)
    assert session.run_all() == relative


def test_one_late_hole_cannot_establish_skew() -> None:
    spec = RollSpec(
        n_lanes=8, dpi=254, roll_length_mm=270.0, notes=[(3, 250.0, 256.0)]
    )
    scan, _ = render(spec)
    session = Session(
        ImageSource(scan, dpi=spec.dpi),
        overrides=Overrides(lane_v0_mm=spec.v0_mm, lane_pitch_mm=spec.pitch_mm),
    )
    doc = session.run_all()

    assert doc.lane_model.n_lanes == 4
    assert [n.lane for n in doc.notes] == [3]
    assert not doc.review_queue


@pytest.mark.parametrize("count", [None, 1])
def test_holes_before_lane_zero_stay_visible_for_review(count: int | None) -> None:
    spec = RollSpec(n_lanes=8, dpi=254, notes=[(1, 10.0, 16.0)])
    scan, _ = render(spec)
    origin = spec.lane_v_center_mm(4)
    session = Session(
        ImageSource(scan, dpi=spec.dpi),
        overrides=Overrides(
            lane_v0_mm=origin, lane_pitch_mm=spec.pitch_mm, n_lanes=count
        ),
    )
    doc = session.run_all()
    assert doc.lane_model.v0_mm == origin
    assert doc.lane_model.n_lanes == 1
    assert len(doc.notes) == 1
    assert doc.notes[0].lane == 0
    assert doc.notes[0].v_center_mm == origin
    assert any(
        r.reason == ReviewReason.AMBIGUOUS_LANE and r.ref_id == 0
        for r in doc.review_queue
    )
