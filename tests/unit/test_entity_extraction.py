from __future__ import annotations

from medic.agents.entity_extraction import (
    extract_context_window,
    infer_assertion_from_context,
    locate_section_offsets,
    normalize_entity_type,
)


def test_infer_assertion_from_context_marks_absent_entities() -> None:
    label, confidence = infer_assertion_from_context("Patient denies chest pain and shortness of breath.")
    assert label == "absent"
    assert confidence > 0.9


def test_infer_assertion_from_context_marks_possible_entities() -> None:
    label, confidence = infer_assertion_from_context("Possible pneumonia versus atelectasis on x-ray.")
    assert label == "possible"
    assert confidence > 0.8


def test_locate_section_offsets_round_trips_to_source_text() -> None:
    note_text = "HPI: Chest pain. A&P: Continue aspirin."
    sections = {"HPI": "HPI: Chest pain.", "A&P": "A&P: Continue aspirin."}
    offsets = locate_section_offsets(note_text, sections)
    start, end = offsets["A&P"]
    assert note_text[start:end] == "A&P: Continue aspirin."


def test_extract_context_window_keeps_entity_centered() -> None:
    text = "0123456789 chest pain 0123456789"
    window = extract_context_window(text, 11, 21, window_chars=5)
    assert "chest pain" in window


def test_normalize_entity_type_defaults_unknown_groups_to_problem() -> None:
    assert normalize_entity_type("medication") == "medication"
    assert normalize_entity_type("unknown_group") == "problem"
