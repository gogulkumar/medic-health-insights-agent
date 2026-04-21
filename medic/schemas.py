from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=False)


class ClinicalNote(StrictModel):
    note_id: str
    patient_id: str
    note_type: Literal["admission", "progress", "procedure", "consult", "discharge"]
    timestamp: datetime
    author_role: str | None = None
    text: str
    specialty: str | None = None


class SectionedNote(StrictModel):
    note_id: str
    sections: dict[str, str]


class ClinicalEntity(StrictModel):
    entity_id: str
    text: str
    entity_type: Literal["problem", "treatment", "test", "medication", "anatomy"]
    assertion: Literal["present", "absent", "possible", "conditional", "hypothetical"]
    source_note_id: str
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    confidence: float = Field(ge=0.0, le=1.0)


class TimelineEvent(StrictModel):
    event_id: str
    timestamp: datetime
    event_type: Literal[
        "admission",
        "diagnosis",
        "procedure",
        "med_change",
        "lab_result",
        "consult",
        "transfer",
        "discharge",
    ]
    description: str
    related_entities: list[str]
    source_note_ids: list[str]


class PendingItem(StrictModel):
    item_type: Literal[
        "pending_lab",
        "pending_consult",
        "pending_imaging",
        "follow_up_required",
        "med_reconciliation_gap",
    ]
    description: str
    ordered_date: datetime | None = None
    expected_resolution: str | None = None
    source_note_id: str


class Citation(StrictModel):
    claim_id: str
    source_note_id: str
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    extracted_text: str


class SBARDraft(StrictModel):
    situation: str
    background: str
    assessment: str
    recommendation: str
    pending_items_section: str
    citations: list[Citation]


class CriticFeedback(StrictModel):
    iteration: int = Field(ge=0)
    issue_type: Literal[
        "unsupported_claim",
        "missing_pending_item",
        "negation_violation",
        "sbar_structure",
        "captains_log",
    ]
    location: str
    detail: str
    suggested_fix: str


class MedChange(StrictModel):
    medication_name: str
    status: Literal["new", "changed", "discontinued", "unchanged"]
    admission_value: str | None = None
    discharge_value: str | None = None
    rationale: str | None = None
    source_note_ids: list[str] = Field(default_factory=list)


class MedReconResult(StrictModel):
    changes: list[MedChange] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)


class FinalSummary(StrictModel):
    sbar: SBARDraft
    confidence_scores: dict[str, float]
    pending_items: list[PendingItem]
    citations: list[Citation]
    metadata: dict[str, str | int | float]

