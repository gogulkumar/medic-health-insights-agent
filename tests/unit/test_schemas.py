from __future__ import annotations

from datetime import datetime

import pytest
from pydantic import ValidationError

from medic.schemas import (
    Citation,
    ClinicalEntity,
    ClinicalNote,
    CriticFeedback,
    FinalSummary,
    MedChange,
    MedReconResult,
    PendingItem,
    SBARDraft,
    SectionedNote,
    TimelineEvent,
)


def test_clinical_note_validation() -> None:
    note = ClinicalNote(
        note_id="n-001",
        patient_id="p-001",
        note_type="admission",
        timestamp=datetime(2026, 4, 21, 9, 30),
        author_role="attending",
        text="Patient admitted with shortness of breath.",
        specialty="General Medicine",
    )
    assert note.note_type == "admission"


def test_sectioned_note_accepts_mapping() -> None:
    sectioned = SectionedNote(note_id="n-001", sections={"HPI": "Dyspnea", "A&P": "Treat CHF"})
    assert "HPI" in sectioned.sections


def test_clinical_entity_rejects_invalid_confidence() -> None:
    with pytest.raises(ValidationError):
        ClinicalEntity(
            entity_id="e-001",
            text="chest pain",
            entity_type="problem",
            assertion="present",
            source_note_id="n-001",
            char_start=0,
            char_end=10,
            confidence=1.1,
        )


def test_timeline_event_validation() -> None:
    event = TimelineEvent(
        event_id="t-001",
        timestamp=datetime(2026, 4, 21, 10, 0),
        event_type="admission",
        description="Presented to ED with chest pain",
        related_entities=["e-001"],
        source_note_ids=["n-001"],
    )
    assert event.event_type == "admission"


def test_pending_item_validation() -> None:
    pending = PendingItem(
        item_type="pending_lab",
        description="Blood cultures pending",
        ordered_date=datetime(2026, 4, 20, 8, 0),
        expected_resolution="within 48 hours",
        source_note_id="progress_note_4",
    )
    assert pending.item_type == "pending_lab"


def test_citation_validation() -> None:
    citation = Citation(
        claim_id="c-001",
        source_note_id="n-001",
        char_start=5,
        char_end=16,
        extracted_text="chest pain",
    )
    assert citation.claim_id == "c-001"


def test_sbar_draft_validation() -> None:
    draft = SBARDraft(
        situation="Admitted for chest pain.",
        background="History of CAD.",
        assessment="Treated medically and improved.",
        recommendation="Follow up with cardiology.",
        pending_items_section="PENDING ITEMS REQUIRING FOLLOW-UP:\n• Troponin trend pending.",
        citations=[],
    )
    assert "PENDING ITEMS" in draft.pending_items_section


def test_critic_feedback_validation() -> None:
    feedback = CriticFeedback(
        iteration=1,
        issue_type="unsupported_claim",
        location="assessment",
        detail="Statement lacks source support.",
        suggested_fix="Remove unsupported clause.",
    )
    assert feedback.iteration == 1


def test_med_change_and_med_recon_result_validation() -> None:
    change = MedChange(
        medication_name="metoprolol",
        status="new",
        discharge_value="25 mg daily",
        rationale="Started for rate control",
        source_note_ids=["n-004"],
    )
    recon = MedReconResult(changes=[change], gaps=["No rationale documented for aspirin"])
    assert recon.changes[0].medication_name == "metoprolol"


def test_final_summary_validation() -> None:
    draft = SBARDraft(
        situation="Admitted for chest pain.",
        background="History of CAD.",
        assessment="Treated medically and improved.",
        recommendation="Follow up with cardiology.",
        pending_items_section="PENDING ITEMS REQUIRING FOLLOW-UP:\n• Troponin trend pending.",
        citations=[],
    )
    summary = FinalSummary(
        sbar=draft,
        confidence_scores={"situation": 0.9},
        pending_items=[],
        citations=[],
        metadata={"iteration_count": 1, "generation_seconds": 3.2, "model_version": "v1"},
    )
    assert summary.metadata["iteration_count"] == 1

