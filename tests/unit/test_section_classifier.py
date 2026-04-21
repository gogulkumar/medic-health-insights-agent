from __future__ import annotations

from medic.agents.section_classifier import (
    ScoredSentence,
    apply_sticky_sections,
    detect_header_section,
    sentence_tokenize,
)


def test_sentence_tokenize_splits_basic_note() -> None:
    sentences = sentence_tokenize("HPI: Chest pain improved. Plan: discharge tomorrow.\nLabs stable.")
    assert len(sentences) >= 2


def test_detect_header_section_recognizes_common_headers() -> None:
    assert detect_header_section("HPI: Presented with dyspnea") == "HPI"
    assert detect_header_section("Assessment/Plan: continue diuresis") == "A&P"
    assert detect_header_section("Random sentence") is None


def test_apply_sticky_sections_inherits_previous_label_for_other_sentences() -> None:
    scored = [
        ScoredSentence(text="HPI: Presented with dyspnea", section="HPI", score=0.9),
        ScoredSentence(text="Symptoms began two days ago.", section="Other", score=0.4),
        ScoredSentence(text="Plan: discharge tomorrow.", section="Plan", score=0.92),
    ]
    adjusted = apply_sticky_sections(scored)
    assert adjusted[1].section == "HPI"
    assert adjusted[2].section == "Plan"

