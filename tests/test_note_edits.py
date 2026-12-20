"""Note reviews and text links after corrections to a synthetic roll."""

from __future__ import annotations

import json
from pathlib import Path

import perfora
import pytest
from perfora.config import Config
from perfora.model.document import ReviewItem, ReviewReason
from perfora.pipeline import NoteEdit, PipelineContext, Session, default_pipeline
from perfora.pipeline.stages.holes import Hole
from perfora.pipeline.stages.notes import NoteAssembly
from perfora.pipeline.stages.text import TextStage
from perfora.sources.base import RollImage
from perfora.sources.image_source import ImageSource
from perfora.text.base import DetBox
from perfora.text.engine import TextEngine

from tests.fixtures.synth import RollSpec, render


def _context() -> PipelineContext:
    # At 10 px/mm the lane centres are 60, 90 and 120 px. Only the second
    # hole is off centre (1 mm against a 0.75 mm tolerance).
    spec = RollSpec(dpi=254, n_lanes=3)
    bgr, gt = render(spec)
    return PipelineContext(
        image=ImageSource(bgr, dpi=spec.dpi).to_roll_image(),
        config=Config(),
        lane_model=gt.lane_model,
        holes=[
            Hole((100, 57, 150, 64), (125, 60), 350),
            Hole((200, 97, 250, 104), (225, 100), 350),
            Hole((300, 117, 350, 124), (325, 120), 350),
        ],
    )


def test_deleting_ambiguous_note_leaves_clean_neighbour_alone() -> None:
    ctx = _context()
    ctx.overrides.note_edits = [NoteEdit("remove", ref_id=1)]
    NoteAssembly().run(ctx)
    assert [n.lane for n in ctx.notes] == [0, 2]
    assert ctx.review == []


def test_reviews_follow_original_note_through_removal_and_addition() -> None:
    ctx = _context()
    ctx.overrides.note_edits = [
        NoteEdit("remove", ref_id=0),
        NoteEdit("move", ref_id=1, u_end_mm=27),
        NoteEdit("add", lane=0, u_start_mm=41, u_end_mm=45),
        NoteEdit("move", ref_id=3, u_end_mm=41.5),
    ]
    ctx.overrides.resolved_reviews = {("note", 0), ("text", 1)}
    NoteAssembly().run(ctx)
    assert [n.u_end_mm for n in ctx.notes] == [27, 35, 41.5]
    assert [(r.ref_id, r.reason) for r in ctx.review] == [
        (0, ReviewReason.AMBIGUOUS_LANE),
        (0, ReviewReason.SHORT_OR_NOISY_NOTE),
        (2, ReviewReason.SHORT_OR_NOISY_NOTE),
    ]
    assert all(r.confidence == ctx.notes[r.ref_id].confidence for r in ctx.review)


@pytest.mark.parametrize("lane", [1, 2])
def test_confirming_or_changing_lane_keeps_the_short_note_review(lane: int) -> None:
    ctx = _context()
    ctx.overrides.note_edits = [
        NoteEdit("move", ref_id=1, lane=lane, u_end_mm=20.5)
    ]
    NoteAssembly().run(ctx)
    assert ctx.notes[1].v_center_mm == 6 + lane * 3
    assert [(r.ref_id, r.reason) for r in ctx.review] == [
        (1, ReviewReason.SHORT_OR_NOISY_NOTE)
    ]

    ctx.overrides.note_edits.append(NoteEdit("move", ref_id=1, u_end_mm=25))
    NoteAssembly().run(ctx)
    assert ctx.review == []


def test_resizing_recomputes_confidence_without_confirming_lane() -> None:
    ctx = _context()
    ctx.config = Config(note_conf_min=0.9)
    ctx.overrides.note_edits = [NoteEdit("move", ref_id=0, u_start_mm=14.5)]
    NoteAssembly().run(ctx)
    assert ctx.notes[0].confidence == pytest.approx(0.75)
    assert ctx.review[0].confidence == ctx.notes[0].confidence
    assert ctx.review[0].reason is ReviewReason.SHORT_OR_NOISY_NOTE
    assert ctx.review[1].reason is ReviewReason.AMBIGUOUS_LANE


def test_repeating_note_stage_replaces_only_its_own_reviews() -> None:
    ctx = _context()
    other = ReviewItem(ReviewReason.UNCERTAIN_SCOPE, "text", 1, 0.5, "scope")
    ctx.review.append(other)
    stage = NoteAssembly()
    stage.run(ctx)
    before = list(ctx.review)
    stage.run(ctx)
    assert ctx.review == before

    ctx.overrides.resolved_reviews = {("note", 1)}
    stage.run(ctx)
    assert ctx.review == [other]


class _Detector:
    id = "synthetic"

    def detect(self, image: RollImage) -> list[DetBox]:
        # A timeline annotation spanning lane 8 at u=20..22 mm.
        return [DetBox((290, 200, 20, 20))]


def _session() -> Session:
    spec = RollSpec(dpi=254)
    bgr, _ = render(spec)
    stages = default_pipeline().stages
    stages[-1] = TextStage(TextEngine(_Detector(), []))
    return Session(
        ImageSource(bgr, dpi=spec.dpi), stages=stages, config=Config(assoc_pad_mm=0)
    )


def test_text_only_resolution_changes_leave_notes_cached() -> None:
    session = _session()
    session.run_all()
    notes = session.ctx.notes
    session.apply_override(resolved_reviews={("text", 0)})
    assert session.ctx.notes is notes
    session.run_all()
    session.apply_override(resolved_reviews=set())
    assert session.ctx.notes is notes


def test_resubmitting_the_sessions_own_review_set_applies_in_place_changes() -> None:
    session = _session()
    session.apply_override(note_edits=[NoteEdit("move", ref_id=8, u_end_mm=17.5)])
    before = session.run_all()
    assert any(r.ref_kind == "note" and r.ref_id == 8 for r in before.review_queue)

    resolutions = session.ctx.overrides.resolved_reviews
    resolutions.add(("note", 8))
    session.apply_override(resolved_reviews=resolutions)
    assert all(r.ref_kind != "note" for r in session.run_all().review_queue)

    session.ctx.overrides.resolved_reviews.clear()
    session.apply_override(resolved_reviews=session.ctx.overrides.resolved_reviews)
    assert session.run_all() == before


def test_note_edits_and_resolutions_survive_session_and_json(tmp_path: Path) -> None:
    session = _session()
    original = session.run_all()
    assert original.texts[0].associated_note_ids == (8,)

    session.apply_override(
        note_edits=[
            NoteEdit("remove", ref_id=0),
            NoteEdit("move", ref_id=8, u_start_mm=20, u_end_mm=20.5),
        ]
    )
    edited = session.run_all()
    assert edited.texts[0].associated_note_ids == (7,)
    assert [(r.ref_kind, r.ref_id) for r in edited.review_queue] == [
        ("note", 7),
        ("text", 0),
    ]

    session.apply_override(resolved_reviews={("note", 8)})
    assert session.cursor == 3
    assert session.step().new_reviews == []
    accepted = session.run_all()
    assert accepted.notes == edited.notes
    assert accepted.review_queue == [edited.review_queue[1]]
    snapshot = json.loads(json.dumps(session.snapshot()))
    resumed = Session.restore(snapshot, session.source, stages=session.stages)
    restored = resumed.run_all()
    assert restored.notes == accepted.notes
    assert restored.texts == accepted.texts
    assert restored.review_queue == accepted.review_queue
    path = tmp_path / "edited.perfora.json"
    perfora.write(accepted, path)
    assert perfora.read(path) == accepted

    session.apply_override(resolved_reviews=set())
    assert session.run_all() == edited
