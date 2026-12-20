"""Text stage: orchestrate detect -> recognize -> scope -> associate (§6) + edits.

Runs a :class:`~perfora.text.engine.TextEngine` (the default offline engine when
none is supplied) and applies user edits before publishing regions and reviews.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar

from perfora.model.document import ReviewReason, TextKind, TextRegion, TextScope
from perfora.model.geometry import BBox
from perfora.pipeline.preview import Overlay, StagePreview
from perfora.pipeline.stages.base import InteractionField
from perfora.review.queue import text_review_item
from perfora.text.associate import associate

if TYPE_CHECKING:
    from perfora.model.document import ReviewItem
    from perfora.pipeline.context import PipelineContext
    from perfora.text.engine import TextEngine

__all__ = ["TextStage"]


class TextStage:
    """Detect/recognize/scope/associate text and apply user text edits."""

    name: str = "text"
    consumes: ClassVar[tuple[str, ...]] = ("text_edits", "resolved_reviews")
    produces: ClassVar[tuple[str, ...]] = ("texts",)

    def __init__(self, engine: TextEngine | None = None) -> None:
        self._engine = engine

    def _get_engine(self) -> TextEngine:
        if self._engine is None:
            from perfora.text.engine import default_text_engine

            self._engine = default_text_engine()
        return self._engine

    def run(self, ctx: PipelineContext) -> None:
        """Update text regions, note associations and outstanding text reviews."""
        if ctx.lane_model is None:
            return
        engine = self._get_engine()
        texts, reviews = engine.run(
            ctx.image, ctx.lane_model, ctx.notes, ctx.config
        )
        if ctx.overrides.text_edits or ctx.overrides.resolved_reviews:
            texts, reviews = _apply_text_edits(texts, reviews, ctx)
        ctx.texts = texts
        # Direct stage reruns don't go through Session.invalidate_from().
        ctx.review = [item for item in ctx.review if item.ref_kind != "text"]
        ctx.review.extend(reviews)

    # -- preview / interaction ------------------------------------------- #
    def preview(self, ctx: PipelineContext) -> StagePreview | None:
        mm_u = ctx.image.calibration.mm_per_px_u
        mm_v = ctx.image.calibration.mm_per_px_v
        boxes = []
        labels = []
        for t in ctx.texts:
            x = t.bbox_mm.v0 / mm_v
            y = t.bbox_mm.u0 / mm_u
            w = (t.bbox_mm.v1 - t.bbox_mm.v0) / mm_v
            h = (t.bbox_mm.u1 - t.bbox_mm.u0) / mm_u
            boxes.append((x, y, w, h))
            tag = t.text or "?"
            if t.needs_review:
                tag += " [review]"
            labels.append((x, max(0.0, y - 2.0), tag))
        n_review = sum(1 for t in ctx.texts if t.needs_review)
        engine = self._get_engine()
        recognizers = (
            ", ".join(type(r).__name__ for r in engine.recognizers) or "none"
        )
        return StagePreview(
            base="color",
            overlays=(
                Overlay(kind="boxes", data=boxes, style={"color": (0, 0, 255)}),
                Overlay(kind="labels", data=labels),
            ),
            summary={
                "n_texts": len(ctx.texts),
                "n_review": n_review,
                "detector": type(engine.detector).__name__,
                "recognizers": recognizers,
            },
        )

    def interaction_points(self, ctx: PipelineContext) -> list[InteractionField]:
        # Text edits are item-based (retype/rescope/add/remove); a UI/CLI walks
        # the review queue and applies TextEdit overrides per region.
        return []


def _apply_text_edits(
    texts: list[TextRegion], reviews: list[ReviewItem], ctx: PipelineContext
) -> tuple[list[TextRegion], list[ReviewItem]]:
    """Keep edit targets stable until all edits and resolutions are applied."""
    pending: dict[int, dict[ReviewReason, ReviewItem]] = defaultdict(dict)
    for item in reviews:
        pending[item.ref_id][item.reason] = item

    result: list[TextRegion | None] = list(texts)
    for e in ctx.overrides.text_edits:
        if e.op == "add":
            bbox = BBox(*e.bbox_mm) if e.bbox_mm is not None else BBox(0, 0, 0, 0)
            result.append(
                TextRegion(
                    text=e.text or "",
                    bbox_mm=bbox,
                    scope=TextScope(e.scope) if e.scope else TextScope.GLOBAL_MARGIN,
                    kind=TextKind(e.kind) if e.kind else TextKind.UNKNOWN,
                    confidence=1.0,
                    recognized_by="user",
                    needs_review=False,
                )
            )
            continue
        if e.ref_id is None or not (0 <= e.ref_id < len(result)):
            continue
        old = result[e.ref_id]
        if old is None:
            continue
        if e.op == "remove":
            result[e.ref_id] = None
        elif e.op == "set_text":
            result[e.ref_id] = replace(old, text=e.text or "", recognized_by="user")
        elif e.op == "set_scope" and e.scope is not None:
            result[e.ref_id] = replace(old, scope=TextScope(e.scope))
            pending[e.ref_id].pop(ReviewReason.UNCERTAIN_SCOPE, None)
        elif e.op == "set_kind" and e.kind is not None:
            result[e.ref_id] = replace(old, kind=TextKind(e.kind))

    final: list[TextRegion] = []
    remaining: list[ReviewItem] = []
    for i, region in enumerate(result):
        if region is None:
            continue
        links = region.associated_note_ids
        if i >= len(texts) or region.scope != texts[i].scope:
            links = (
                associate(region.bbox_mm, ctx.notes, ctx.config)
                if region.scope == TextScope.TIMELINE
                else ()
            )

        items = pending[i]
        if ("text", i) in ctx.overrides.resolved_reviews:
            items.clear()
        elif region.recognized_by == "user":
            # A blank transcription still needs a reading, even on a new box.
            items.pop(ReviewReason.DETECTED_NOT_RECOGNIZED, None)
            items.pop(ReviewReason.LOW_OCR_CONFIDENCE, None)
            reading = text_review_item(i, region, ctx.config)
            if reading is not None:
                items[reading.reason] = reading

        new_id = len(final)
        remaining.extend(replace(item, ref_id=new_id) for item in items.values())
        final.append(
            replace(region, associated_note_ids=links, needs_review=bool(items))
        )
    return final, remaining
