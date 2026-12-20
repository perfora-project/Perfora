"""Phase 2 DoD tests for the TextStage and text-edit overrides."""

from __future__ import annotations

from typing import Any

import perfora
from perfora.config import Config
from perfora.model.document import ReviewItem, ReviewReason, TextKind, TextScope
from perfora.pipeline.context import PipelineContext
from perfora.pipeline.overrides import TextEdit
from perfora.pipeline.session import Session
from perfora.pipeline.stages.holes import HoleExtraction
from perfora.pipeline.stages.lanes import LaneFinding
from perfora.pipeline.stages.notes import NoteAssembly
from perfora.pipeline.stages.preprocess import Preprocess
from perfora.pipeline.stages.text import TextStage
from perfora.sources.base import RollImage
from perfora.sources.image_source import ImageSource
from perfora.text.base import DetBox, RecognitionResult
from perfora.text.engine import TextEngine

from tests.fixtures.synth import RollSpec, render

# At 254 dpi the roll is 120 mm long and the header ends at 14.4 mm.
_HEADER_EDGE = DetBox((280, 110, 40, 25))
_TIMELINE = DetBox((280, 200, 40, 20))


class _FakeDetector:
    id = "fake"

    def __init__(self, *boxes: DetBox) -> None:
        self.boxes = list(boxes)

    def detect(self, image: RollImage) -> list[DetBox]:
        return self.boxes


class _WeakRecognizer:
    id = "weak"
    handles = TextKind.UNKNOWN

    def recognize(self, crop: Any) -> RecognitionResult:
        return RecognitionResult("frte", 0.2)


def _geometry_stages() -> list[Any]:
    return [Preprocess(), HoleExtraction(), LaneFinding(), NoteAssembly()]


def _context() -> PipelineContext:
    spec = RollSpec(dpi=254, notes=[(8, 12, 24), (15, 12, 24)])
    bgr, gt = render(spec)
    return PipelineContext(
        image=ImageSource(bgr, dpi=spec.dpi).to_roll_image(),
        config=Config(),
        lane_model=gt.lane_model,
        notes=gt.notes,
    )


def test_text_stage_detection_only_no_backends() -> None:
    # Full default pipeline (no OCR extras) still decodes geometry; any text
    # regions are detection-only and the core path is unaffected.
    spec = RollSpec()
    bgr, gt = render(spec)
    doc = perfora.process(ImageSource(bgr, dpi=spec.dpi))
    assert len(doc.notes) == len(gt.notes)
    assert doc.lane_model is not None
    for t in doc.texts:
        assert t.recognized_by == ""
        assert t.needs_review


def test_text_edit_override_applied() -> None:
    spec = RollSpec(dpi=254)
    bgr, _gt = render(spec)
    stages = [*_geometry_stages(), TextStage(TextEngine(_FakeDetector(_TIMELINE), []))]
    session = Session(ImageSource(bgr, dpi=spec.dpi), stages=stages, config=Config())
    session.run_all()
    assert len(session.ctx.texts) == 1
    assert session.ctx.texts[0].recognized_by == ""  # detection only
    assert session.ctx.texts[0].associated_note_ids

    session.apply_override(
        text_edits=[
            TextEdit(op="set_text", ref_id=0, text="forte"),
            TextEdit(op="set_scope", ref_id=0, scope=TextScope.GLOBAL_HEADER.value),
        ]
    )
    assert session.cursor == 4  # back to the text stage
    session.rerun_from("text")

    region = session.ctx.texts[0]
    assert region.text == "forte"
    assert region.scope is TextScope.GLOBAL_HEADER
    assert region.recognized_by == "user"
    assert not region.needs_review
    assert region.associated_note_ids == ()
    assert not any(r.ref_kind == "text" for r in session.ctx.review)


def test_text_stage_add_and_remove_edits() -> None:
    ctx = _context()
    stage = TextStage(TextEngine(_FakeDetector(_TIMELINE, _HEADER_EDGE), []))
    note = ReviewItem(ReviewReason.AMBIGUOUS_LANE, "note", 0, 0.5, "check lane")
    ctx.review.append(note)
    ctx.overrides.text_edits = [
        TextEdit(op="remove", ref_id=0),
        TextEdit(op="set_kind", ref_id=1, kind="handwritten"),
        TextEdit(
            op="add",
            text="Composer",
            scope=TextScope.GLOBAL_HEADER.value,
            kind=TextKind.PRINTED.value,
            bbox_mm=(0.0, 0.0, 5.0, 20.0),
        ),
    ]
    stage.run(ctx)
    remaining, added = ctx.texts
    assert remaining.kind is TextKind.HANDWRITTEN
    assert added.text == "Composer" and added.recognized_by == "user"
    assert not added.needs_review and added.associated_note_ids == ()
    assert ctx.review[0] == note
    assert [(r.ref_id, r.reason) for r in ctx.review[1:]] == [
        (0, ReviewReason.DETECTED_NOT_RECOGNIZED),
        (0, ReviewReason.UNCERTAIN_SCOPE),
    ]


def test_retyping_keeps_only_the_scope_question() -> None:
    ctx = _context()
    stage = TextStage(TextEngine(_FakeDetector(_HEADER_EDGE), [_WeakRecognizer()]))
    ctx.overrides.text_edits = [TextEdit(op="set_text", ref_id=0, text="forte")]
    stage.run(ctx)
    assert [r.reason for r in ctx.review] == [ReviewReason.UNCERTAIN_SCOPE]
    assert ctx.texts[0].confidence == 0.2
    assert ctx.texts[0].needs_review
    assert stage.preview(ctx).summary["n_review"] == 1

    # Confirming the original scope is also an explicit decision.
    ctx.overrides.text_edits.append(
        TextEdit(op="set_scope", ref_id=0, scope="global_header")
    )
    stage.run(ctx)
    assert ctx.review == []
    assert not ctx.texts[0].needs_review


def test_blank_edits_still_need_a_transcription() -> None:
    ctx = _context()
    stage = TextStage(TextEngine(_FakeDetector(_TIMELINE), [_WeakRecognizer()]))
    ctx.overrides.text_edits = [
        TextEdit(op="set_text", ref_id=0, text=""),
        TextEdit(op="add", bbox_mm=(20, 49, 22, 53)),
    ]
    stage.run(ctx)
    assert [(r.ref_id, r.reason) for r in ctx.review] == [
        (0, ReviewReason.DETECTED_NOT_RECOGNIZED),
        (1, ReviewReason.DETECTED_NOT_RECOGNIZED),
    ]
    assert all(t.needs_review for t in ctx.texts)

    ctx.overrides.text_edits.append(TextEdit(op="set_text", ref_id=1, text="p"))
    ctx.overrides.resolved_reviews = {("text", 0)}
    stage.run(ctx)
    assert ctx.review == []
    assert not any(t.needs_review for t in ctx.texts)


def test_timeline_edits_link_notes_and_keep_unresolved_ocr() -> None:
    ctx = _context()
    stage = TextStage(TextEngine(_FakeDetector(_HEADER_EDGE), [_WeakRecognizer()]))
    ctx.overrides.text_edits = [
        TextEdit(op="set_scope", ref_id=0, scope="timeline"),
        TextEdit(op="add", scope="timeline", text="p", bbox_mm=(20, 49, 22, 53)),
    ]
    stage.run(ctx)
    assert [t.associated_note_ids for t in ctx.texts] == [(0,), (1,)]
    assert [r.reason for r in ctx.review] == [ReviewReason.LOW_OCR_CONFIDENCE]
    assert [t.needs_review for t in ctx.texts] == [True, False]


def test_resolving_a_text_review_invalidates_the_text_stage() -> None:
    spec = RollSpec(dpi=254)
    bgr, _ = render(spec)
    stage = TextStage(TextEngine(_FakeDetector(_HEADER_EDGE), []))
    session = Session(
        ImageSource(bgr, dpi=spec.dpi), stages=[*_geometry_stages(), stage]
    )
    before = session.run_all()
    assert len([r for r in before.review_queue if r.ref_kind == "text"]) == 2

    session.apply_override(resolved_reviews={("text", 0)})
    assert session.cursor == 4
    result = session.step()
    assert result.new_reviews == []
    assert result.preview.summary["n_review"] == 0
    assert not session.run_all().texts[0].needs_review

    session.apply_override(resolved_reviews=set())
    assert session.run_all() == before


def test_removing_a_resolved_region_does_not_resolve_its_neighbour() -> None:
    ctx = _context()
    stage = TextStage(TextEngine(_FakeDetector(_HEADER_EDGE, _TIMELINE), []))
    ctx.overrides.resolved_reviews = {("text", 0), ("note", 1)}
    ctx.overrides.text_edits = [TextEdit(op="remove", ref_id=0)]
    stage.run(ctx)
    assert [(r.ref_id, r.reason) for r in ctx.review] == [
        (0, ReviewReason.DETECTED_NOT_RECOGNIZED)
    ]
    assert ctx.texts[0].needs_review
