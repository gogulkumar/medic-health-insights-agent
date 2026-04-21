from __future__ import annotations

import re
from dataclasses import dataclass
from typing import cast

import torch

from medic.models.bert_loader import SECTION_CLASSIFIER_MODEL, embed_texts
from medic.schemas import ClinicalNote, SectionedNote

SECTION_ANCHORS: dict[str, str] = {
    "HPI": "History of present illness describing the reason for admission and recent symptoms.",
    "ROS": "Review of systems documenting symptoms denied or reported by organ system.",
    "PMH": "Past medical history including chronic conditions and prior diagnoses.",
    "FH": "Family history of illnesses affecting relatives.",
    "SH": "Social history including smoking, alcohol, home, and support context.",
    "A&P": "Assessment and plan explaining active diagnoses and treatment plan.",
    "Labs": "Laboratory data, imaging, and objective study results.",
    "Meds": "Medication list including home medications and medication changes.",
    "Plan": "Next steps, follow-up, pending orders, discharge planning, and recommendations.",
    "Other": "Administrative or uncategorized note content.",
}

HEADER_PATTERN = re.compile(
    r"^(hpi|history of present illness|ros|review of systems|pmh|past medical history|"
    r"family history|social history|assessment|plan|assessment/?plan|labs?|meds?|medications?)\b",
    re.IGNORECASE,
)

HEADER_TO_SECTION = {
    "hpi": "HPI",
    "history of present illness": "HPI",
    "ros": "ROS",
    "review of systems": "ROS",
    "pmh": "PMH",
    "past medical history": "PMH",
    "family history": "FH",
    "social history": "SH",
    "assessment": "A&P",
    "plan": "Plan",
    "assessment/plan": "A&P",
    "labs": "Labs",
    "lab": "Labs",
    "meds": "Meds",
    "medications": "Meds",
    "medication": "Meds",
}


@dataclass(frozen=True)
class ScoredSentence:
    text: str
    section: str
    score: float


def sentence_tokenize(text: str) -> list[str]:
    try:
        import spacy

        try:
            nlp = spacy.load("en_core_sci_sm")
        except OSError:
            try:
                nlp = spacy.load("en_core_web_sm")
            except OSError:
                nlp = spacy.blank("en")
                nlp.add_pipe("sentencizer")

        doc = nlp(text)
        sentences = [sentence.text.strip() for sentence in doc.sents if sentence.text.strip()]
        if sentences:
            return sentences
    except Exception:
        pass

    # TODO(human-decision): Tune sentence splitting on dictated notes if clinical punctuation breaks this fallback.
    return [chunk.strip() for chunk in re.split(r"(?<=[.!?])\s+|\n+", text) if chunk.strip()]


def detect_header_section(sentence: str) -> str | None:
    normalized = sentence.strip().rstrip(":").lower()
    match = HEADER_PATTERN.match(normalized)
    if match is None:
        return None
    return HEADER_TO_SECTION.get(match.group(1).lower())


def apply_sticky_sections(scored_sentences: list[ScoredSentence]) -> list[ScoredSentence]:
    adjusted: list[ScoredSentence] = []
    previous_section: str | None = None
    for scored in scored_sentences:
        header_section = detect_header_section(scored.text)
        if header_section is not None:
            adjusted_sentence = ScoredSentence(scored.text, header_section, max(scored.score, 0.95))
        elif scored.section == "Other" and previous_section is not None:
            adjusted_sentence = ScoredSentence(scored.text, previous_section, scored.score)
        else:
            adjusted_sentence = scored
        adjusted.append(adjusted_sentence)
        previous_section = adjusted_sentence.section
    return adjusted


class SectionClassifierAgent:
    def __init__(self, similarity_threshold: float = 0.7) -> None:
        self.similarity_threshold = similarity_threshold

    def _score_sentences(self, sentences: list[str]) -> list[ScoredSentence]:
        if not sentences:
            return []

        anchors = list(SECTION_ANCHORS.items())
        anchor_vectors = embed_texts([anchor_text for _, anchor_text in anchors], SECTION_CLASSIFIER_MODEL.model_id)
        sentence_vectors = embed_texts(sentences, SECTION_CLASSIFIER_MODEL.model_id)
        similarities = torch.nn.functional.cosine_similarity(
            sentence_vectors.unsqueeze(1),
            anchor_vectors.unsqueeze(0),
            dim=2,
        )

        scored_sentences: list[ScoredSentence] = []
        for index, sentence in enumerate(sentences):
            row = similarities[index]
            top_score, top_index = torch.max(row, dim=0)
            section_name = anchors[int(top_index)][0]
            score_value = float(top_score.item())
            if score_value < self.similarity_threshold:
                section_name = "Other"
            scored_sentences.append(
                ScoredSentence(text=sentence, section=section_name, score=score_value)
            )
        return apply_sticky_sections(scored_sentences)

    def classify(self, note: ClinicalNote) -> SectionedNote:
        sentences = sentence_tokenize(note.text)
        scored_sentences = self._score_sentences(sentences)
        sections: dict[str, list[str]] = {section: [] for section in SECTION_ANCHORS}
        for scored in scored_sentences:
            sections[scored.section].append(scored.text)

        section_text = {
            section: " ".join(lines).strip()
            for section, lines in sections.items()
            if lines or section in {"HPI", "A&P"}
        }
        section_text.setdefault("HPI", "")
        section_text.setdefault("A&P", "")
        return SectionedNote(note_id=note.note_id, sections=section_text)
