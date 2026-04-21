from __future__ import annotations

import json
import logging
import random
import re
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import cast

import pandas as pd

from medic.config import DEFAULT_GOLD_LABELS_PATH, DEFAULT_SYNTHETIC_HOSPITALIZATIONS_PATH

LOGGER = logging.getLogger(__name__)

TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9]+")
PROCEDURE_HINTS = ("procedure", "operation", "operative", "appendectomy", "catheterization")
CONSULT_HINTS = ("consult", "recommend", "follow-up", "follow up")
PROGRESS_HINTS = ("progress", "daily", "improved", "stable", "plan")


def _tokenize(text: str) -> set[str]:
    return {token.lower() for token in TOKEN_PATTERN.findall(text)}


def _jaccard_similarity(left: str, right: str) -> float:
    left_tokens = _tokenize(left)
    right_tokens = _tokenize(right)
    if not left_tokens or not right_tokens:
        return 0.0
    intersection = len(left_tokens & right_tokens)
    union = len(left_tokens | right_tokens)
    return intersection / union


def _jaccard_similarity_tokens(left_tokens: set[str], right_tokens: set[str]) -> float:
    if not left_tokens or not right_tokens:
        return 0.0
    intersection = len(left_tokens & right_tokens)
    union = len(left_tokens | right_tokens)
    return intersection / union


def _infer_note_type(description: str, text: str, rank_within_case: int) -> str:
    haystack = f"{description} {text}".lower()
    if any(hint in haystack for hint in PROCEDURE_HINTS):
        return "procedure"
    if any(hint in haystack for hint in CONSULT_HINTS):
        return "consult"
    if rank_within_case == 0:
        return "admission"
    if rank_within_case == 4:
        return "discharge"
    if any(hint in haystack for hint in PROGRESS_HINTS):
        return "progress"
    return "progress"


def _build_case_notes(case_id: str, case_rows: pd.DataFrame, start_date: datetime) -> list[dict[str, object]]:
    notes: list[dict[str, object]] = []
    for idx, row in enumerate(case_rows.itertuples(index=False)):
        timestamp = start_date + timedelta(days=idx)
        description = cast(str, row.description)
        transcription = cast(str, row.transcription)
        note_type = _infer_note_type(description, transcription, idx)
        notes.append(
            {
                "note_id": f"{case_id}_note_{idx + 1}",
                "patient_id": case_id,
                "note_type": note_type,
                "timestamp": timestamp.isoformat(),
                "author_role": None,
                "specialty": cast(str, row.medical_specialty),
                "text": transcription,
                "source_note_source_id": cast(str, row.note_source_id),
                "source_sample_name": cast(str, row.sample_name),
            }
        )
    if notes:
        notes[-1]["note_type"] = "discharge"
    return notes


def synthesize_hospitalizations(
    inpatient_notes: pd.DataFrame,
    target_cases: int = 100,
    notes_per_case_min: int = 3,
    notes_per_case_max: int = 5,
    seed: int = 7,
) -> list[dict[str, object]]:
    if inpatient_notes.empty:
        raise ValueError("Cannot synthesize hospitalizations from an empty inpatient note table.")

    rng = random.Random(seed)
    sorted_notes = inpatient_notes.sort_values(
        by=["medical_specialty_normalized", "text_length"], ascending=[True, False]
    ).reset_index(drop=True)
    note_records = list(sorted_notes.to_dict(orient="records"))
    token_cache = {
        cast(str, record["note_source_id"]): _tokenize(cast(str, record["transcription"]))
        for record in note_records
    }
    records_by_specialty: defaultdict[str, list[dict[str, object]]] = defaultdict(list)
    for record in note_records:
        records_by_specialty[cast(str, record["medical_specialty_normalized"])].append(record)

    cases: list[dict[str, object]] = []

    for case_number in range(target_cases):
        anchor = note_records[case_number % len(note_records)]
        anchor_note_source_id = cast(str, anchor["note_source_id"])
        anchor_tokens = token_cache[anchor_note_source_id]
        specialty_key = cast(str, anchor["medical_specialty_normalized"])
        specialty_pool = records_by_specialty[specialty_key]
        fallback_pool = note_records if len(specialty_pool) < notes_per_case_max else specialty_pool
        sampled_pool = fallback_pool[:250]

        scored_neighbors: list[tuple[float, dict[str, object]]] = []
        for candidate in sampled_pool:
            if candidate["note_source_id"] == anchor["note_source_id"]:
                continue
            candidate_note_source_id = cast(str, candidate["note_source_id"])
            candidate_tokens = token_cache[candidate_note_source_id]
            score = _jaccard_similarity_tokens(anchor_tokens, candidate_tokens)
            if candidate["medical_specialty_normalized"] == anchor["medical_specialty_normalized"]:
                score += 0.15
            scored_neighbors.append((score, candidate))

        scored_neighbors.sort(key=lambda item: item[0], reverse=True)
        desired_count = rng.randint(notes_per_case_min, notes_per_case_max)
        selected_candidates = [anchor] + [row for _, row in scored_neighbors[: desired_count - 1]]

        case_rows = pd.DataFrame(selected_candidates).drop_duplicates(subset=["note_source_id"]).head(
            notes_per_case_max
        )
        while len(case_rows) < notes_per_case_min:
            top_up = note_records[rng.randrange(len(note_records))]
            case_rows = (
                pd.concat([case_rows, pd.DataFrame([top_up])], ignore_index=True)
                .drop_duplicates(subset=["note_source_id"])
                .head(notes_per_case_max)
            )

        case_rows = case_rows.sort_values(by="text_length", ascending=False).reset_index(drop=True)
        case_id = f"case_{case_number + 1:03d}"
        start_date = datetime(2026, 4, 1) + timedelta(days=case_number % 30)
        cases.append(
            {
                "case_id": case_id,
                "patient_id": case_id,
                "anchor_specialty": anchor["medical_specialty"],
                "synthesis_method": "lexical_similarity_fallback",
                "notes": _build_case_notes(case_id, case_rows, start_date),
            }
        )

    return cases


def save_hospitalizations(
    hospitalizations: list[dict[str, object]],
    output_path: Path = DEFAULT_SYNTHETIC_HOSPITALIZATIONS_PATH,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(hospitalizations, indent=2), encoding="utf-8")
    return output_path


def bootstrap_gold_labels(
    hospitalizations: list[dict[str, object]],
    output_path: Path = DEFAULT_GOLD_LABELS_PATH,
    target_cases: int = 10,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload: list[dict[str, object]] = []
    for hospitalization in hospitalizations[:target_cases]:
        case_id = cast(str, hospitalization["case_id"])
        notes = cast(list[dict[str, object]], hospitalization["notes"])
        payload.append(
            {
                "case_id": case_id,
                "status": "needs_human_labeling",
                "source_note_ids": [cast(str, note["note_id"]) for note in notes],
                "gold_sbar": {
                    "situation": "",
                    "background": "",
                    "assessment": "",
                    "recommendation": "",
                    "pending_items_section": "",
                },
                "gold_pending_items": [],
                "notes": "TODO(human-decision): Hand-label this synthesized hospitalization for evaluation.",
            }
        )
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def summarize_note_type_distribution(hospitalizations: list[dict[str, object]]) -> dict[str, int]:
    counts: defaultdict[str, int] = defaultdict(int)
    for hospitalization in hospitalizations:
        for note in cast(list[dict[str, object]], hospitalization["notes"]):
            counts[cast(str, note["note_type"])] += 1
    return dict(sorted(counts.items()))
