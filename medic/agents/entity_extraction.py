from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal, cast
from uuid import uuid4

from medic.models.bert_loader import ASSERTION_MODEL, NER_MODEL, load_pipeline
from medic.schemas import ClinicalEntity, ClinicalNote, SectionedNote

EntityType = Literal["problem", "treatment", "test", "medication", "anatomy"]
AssertionType = Literal["present", "absent", "possible", "conditional", "hypothetical"]

ENTITY_TYPE_MAP: dict[str, EntityType] = {
    "problem": "problem",
    "treatment": "treatment",
    "test": "test",
    "medication": "medication",
    "anatomy": "anatomy",
}
ASSERTION_LABEL_MAP: dict[str, AssertionType] = {
    "present": "present",
    "absent": "absent",
    "possible": "possible",
    "conditional": "conditional",
    "hypothetical": "hypothetical",
}

NEGATION_PATTERNS = (
    re.compile(r"\bdenies?\b", re.IGNORECASE),
    re.compile(r"\bno\b", re.IGNORECASE),
    re.compile(r"\bwithout\b", re.IGNORECASE),
)
POSSIBLE_PATTERNS = (
    re.compile(r"\bpossible\b", re.IGNORECASE),
    re.compile(r"\bconcern for\b", re.IGNORECASE),
    re.compile(r"\bsuspected\b", re.IGNORECASE),
)


@dataclass(frozen=True)
class RawEntitySpan:
    text: str
    entity_group: str
    score: float
    section_name: str
    start: int
    end: int


def normalize_entity_type(
    entity_group: str,
) -> EntityType:
    normalized = entity_group.lower().replace("-", "_")
    if normalized in ENTITY_TYPE_MAP:
        return ENTITY_TYPE_MAP[normalized]
    return "problem"


def infer_assertion_from_context(
    context: str,
) -> tuple[AssertionType, float]:
    for pattern in NEGATION_PATTERNS:
        if pattern.search(context):
            return ("absent", 0.99)
    for pattern in POSSIBLE_PATTERNS:
        if pattern.search(context):
            return ("possible", 0.85)
    return ("present", 0.8)


def extract_context_window(text: str, start: int, end: int, window_chars: int = 160) -> str:
    context_start = max(0, start - window_chars)
    context_end = min(len(text), end + window_chars)
    return text[context_start:context_end]


def locate_section_offsets(note_text: str, sections: dict[str, str]) -> dict[str, tuple[int, int]]:
    offsets: dict[str, tuple[int, int]] = {}
    cursor = 0
    for name, section_text in sections.items():
        if not section_text.strip():
            continue
        position = note_text.find(section_text, cursor)
        if position == -1:
            position = note_text.find(section_text)
        if position == -1:
            continue
        offsets[name] = (position, position + len(section_text))
        cursor = position + len(section_text)
    return offsets


class EntityExtractionAgent:
    def __init__(self, context_window_chars: int = 160) -> None:
        self.context_window_chars = context_window_chars

    def _ner_pipeline(self) -> Any:
        return load_pipeline(
            task=NER_MODEL.task,
            model_id=NER_MODEL.model_id,
            aggregation_strategy="simple",
        )

    def _assertion_pipeline(self) -> Any:
        return load_pipeline(task=ASSERTION_MODEL.task, model_id=ASSERTION_MODEL.model_id)

    def _extract_raw_spans(self, sectioned_note: SectionedNote) -> list[RawEntitySpan]:
        raw_spans: list[RawEntitySpan] = []
        ner_pipeline = self._ner_pipeline()
        for section_name, section_text in sectioned_note.sections.items():
            if not section_text.strip():
                continue
            results = cast(list[dict[str, Any]], ner_pipeline(section_text))
            for result in results:
                raw_spans.append(
                    RawEntitySpan(
                        text=cast(str, result["word"]),
                        entity_group=cast(str, result["entity_group"]),
                        score=float(cast(float, result["score"])),
                        section_name=section_name,
                        start=int(cast(int, result["start"])),
                        end=int(cast(int, result["end"])),
                    )
                )
        return raw_spans

    def extract(self, note: ClinicalNote, sectioned_note: SectionedNote) -> list[ClinicalEntity]:
        section_offsets = locate_section_offsets(note.text, sectioned_note.sections)
        assertion_pipeline = self._assertion_pipeline()
        entities: list[ClinicalEntity] = []

        for raw_span in self._extract_raw_spans(sectioned_note):
            if raw_span.section_name not in section_offsets:
                continue
            section_start, _ = section_offsets[raw_span.section_name]
            char_start = section_start + raw_span.start
            char_end = section_start + raw_span.end
            context_window = extract_context_window(
                note.text,
                char_start,
                char_end,
                window_chars=self.context_window_chars,
            )
            assertion_results = cast(list[dict[str, Any]], assertion_pipeline(context_window))
            best_assertion = assertion_results[0] if assertion_results else None
            inferred_assertion, inferred_confidence = infer_assertion_from_context(context_window)

            if best_assertion is not None:
                raw_label = cast(str, best_assertion["label"]).lower()
                mapped_label: AssertionType = ASSERTION_LABEL_MAP.get(raw_label, inferred_assertion)
                assertion_confidence = float(cast(float, best_assertion["score"]))
            else:
                mapped_label = inferred_assertion
                assertion_confidence = inferred_confidence

            entity_confidence = min(1.0, raw_span.score * assertion_confidence)
            entities.append(
                ClinicalEntity(
                    entity_id=f"e_{uuid4().hex[:8]}",
                    text=raw_span.text,
                    entity_type=normalize_entity_type(raw_span.entity_group),
                    assertion=mapped_label,
                    source_note_id=note.note_id,
                    char_start=char_start,
                    char_end=char_end,
                    confidence=entity_confidence,
                )
            )

        return entities
