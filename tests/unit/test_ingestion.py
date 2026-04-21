from __future__ import annotations

from pathlib import Path

import pandas as pd

from medic.ingestion.hf_loader import filter_inpatient_notes
from medic.ingestion.synthesizer import bootstrap_gold_labels, synthesize_hospitalizations


def _sample_raw_notes() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "sample_name": "Admission H&P",
                "medical_specialty": "General Medicine",
                "description": "admission note",
                "transcription": "Admitted for dyspnea and edema. Echo ordered.",
            },
            {
                "sample_name": "Daily Progress",
                "medical_specialty": "General Medicine",
                "description": "progress note",
                "transcription": "Improved with diuresis. Blood culture pending.",
            },
            {
                "sample_name": "Cardiology Consult",
                "medical_specialty": "Cardiovascular / Pulmonary",
                "description": "consult note",
                "transcription": "Recommend beta blocker and outpatient follow-up.",
            },
            {
                "sample_name": "Surgery Op Note",
                "medical_specialty": "Surgery",
                "description": "operative note",
                "transcription": "Procedure completed without complications.",
            },
            {
                "sample_name": "Clinic Follow-up",
                "medical_specialty": "Orthopedic",
                "description": "outpatient note",
                "transcription": "Seen for chronic knee pain.",
            },
        ]
    )


def test_filter_inpatient_notes_keeps_expected_specialties() -> None:
    filtered = filter_inpatient_notes(_sample_raw_notes())
    assert len(filtered) == 4
    assert set(filtered["medical_specialty_normalized"]) == {
        "general medicine",
        "cardiovascular / pulmonary",
        "surgery",
    }


def test_synthesize_hospitalizations_creates_requested_case_count() -> None:
    filtered = filter_inpatient_notes(_sample_raw_notes())
    hospitalizations = synthesize_hospitalizations(filtered, target_cases=5, seed=11)
    assert len(hospitalizations) == 5
    for hospitalization in hospitalizations:
        notes = hospitalization["notes"]
        assert 3 <= len(notes) <= 5
        assert notes[0]["note_type"] in {"admission", "procedure", "consult", "progress"}
        assert notes[-1]["note_type"] == "discharge"


def test_bootstrap_gold_labels_marks_cases_for_human_labeling(tmp_path: Path) -> None:
    filtered = filter_inpatient_notes(_sample_raw_notes())
    hospitalizations = synthesize_hospitalizations(filtered, target_cases=3, seed=3)
    output_path = tmp_path / "gold_labels.json"
    bootstrap_gold_labels(hospitalizations, output_path=output_path, target_cases=2)
    payload = output_path.read_text(encoding="utf-8")
    assert "needs_human_labeling" in payload
    assert "case_001" in payload
