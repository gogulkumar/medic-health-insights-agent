from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from medic.config import (
    DEFAULT_INPATIENT_NOTES_PATH,
    HF_DATASET_ID,
    INPATIENT_SPECIALTIES,
    RAW_DATA_DIR,
)

LOGGER = logging.getLogger(__name__)

SPECIALTY_CANDIDATE_COLUMNS = ("medical_specialty", "specialty", "description")
TEXT_CANDIDATE_COLUMNS = ("transcription", "text", "note_text", "description")
TITLE_CANDIDATE_COLUMNS = ("sample_name", "title", "keywords")


def _load_hf_dataset(dataset_id: str) -> pd.DataFrame:
    try:
        from datasets import DatasetDict, load_dataset
    except ImportError as exc:  # pragma: no cover - exercised in runtime environments
        raise RuntimeError(
            "The 'datasets' package is required to download Hugging Face data."
        ) from exc

    dataset = load_dataset(dataset_id)
    if isinstance(dataset, DatasetDict):
        frames = [split.to_pandas() for split in dataset.values()]
        return pd.concat(frames, ignore_index=True)
    return dataset.to_pandas()


def _build_fallback_dataframe() -> pd.DataFrame:
    fallback_rows = [
        {
            "sample_name": "CHF Exacerbation Admission",
            "medical_specialty": "General Medicine",
            "description": "Admission H&P",
            "transcription": (
                "Admitted with worsening shortness of breath and lower extremity edema. "
                "Started on IV diuresis. Echocardiogram ordered."
            ),
        },
        {
            "sample_name": "CHF Daily Progress",
            "medical_specialty": "General Medicine",
            "description": "Progress note",
            "transcription": (
                "Breathing improved after diuresis. Blood cultures pending. Plan for discharge "
                "if oxygenation remains stable."
            ),
        },
        {
            "sample_name": "Cardiology Consult",
            "medical_specialty": "Cardiovascular / Pulmonary",
            "description": "Consult note",
            "transcription": (
                "Cardiology consulted for reduced ejection fraction. Recommend beta blocker "
                "initiation and outpatient follow-up."
            ),
        },
        {
            "sample_name": "Appendectomy Operative Note",
            "medical_specialty": "Surgery",
            "description": "Procedure note",
            "transcription": (
                "Laparoscopic appendectomy performed for acute appendicitis without complication."
            ),
        },
        {
            "sample_name": "Orthopedic Follow-up",
            "medical_specialty": "Orthopedic",
            "description": "Outpatient note",
            "transcription": "Seen in clinic for chronic knee pain.",
        },
    ]
    return pd.DataFrame(fallback_rows)


def _normalize_raw_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    specialty_column = next(
        (column for column in SPECIALTY_CANDIDATE_COLUMNS if column in raw_df.columns),
        None,
    )
    text_column = next((column for column in TEXT_CANDIDATE_COLUMNS if column in raw_df.columns), None)
    title_column = next(
        (column for column in TITLE_CANDIDATE_COLUMNS if column in raw_df.columns),
        None,
    )

    if specialty_column is None or text_column is None:
        raise ValueError(
            "Dataset does not contain recognizable specialty/text columns needed for ingestion."
        )

    normalized = pd.DataFrame(
        {
            "note_source_id": raw_df.index.astype(str),
            "sample_name": raw_df[title_column].fillna("untitled note") if title_column else "untitled note",
            "medical_specialty": raw_df[specialty_column].fillna("unknown"),
            "description": raw_df.get("description", "").fillna(""),
            "transcription": raw_df[text_column].fillna(""),
        }
    )

    normalized["medical_specialty_normalized"] = (
        normalized["medical_specialty"].astype(str).str.strip().str.lower()
    )
    normalized["text_length"] = normalized["transcription"].astype(str).str.len()
    return normalized


def filter_inpatient_notes(raw_df: pd.DataFrame) -> pd.DataFrame:
    normalized = _normalize_raw_dataframe(raw_df)
    filtered = normalized[
        normalized["medical_specialty_normalized"].isin(INPATIENT_SPECIALTIES)
    ].copy()
    filtered = filtered[filtered["transcription"].str.strip() != ""].reset_index(drop=True)
    filtered["inpatient_rank"] = filtered["text_length"].rank(method="dense", ascending=False).astype(int)
    return filtered


def save_inpatient_notes(df: pd.DataFrame, output_path: Path = DEFAULT_INPATIENT_NOTES_PATH) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    return output_path


def save_raw_snapshot(raw_df: pd.DataFrame, dataset_id: str = HF_DATASET_ID) -> Path:
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_path = RAW_DATA_DIR / "medical_transcriptions_snapshot.json"
    payload = {
        "dataset_id": dataset_id,
        "row_count": int(len(raw_df)),
        "columns": list(raw_df.columns),
    }
    snapshot_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return snapshot_path


def download_and_prepare_inpatient_notes(
    dataset_id: str = HF_DATASET_ID,
    output_path: Path = DEFAULT_INPATIENT_NOTES_PATH,
) -> pd.DataFrame:
    try:
        LOGGER.info("Downloading dataset %s", dataset_id)
        raw_df = _load_hf_dataset(dataset_id)
    except Exception as exc:  # pragma: no cover - depends on remote env
        LOGGER.warning(
            "Falling back to bundled sample notes because dataset download failed: %s",
            exc,
        )
        raw_df = _build_fallback_dataframe()

    save_raw_snapshot(raw_df, dataset_id=dataset_id)
    filtered = filter_inpatient_notes(raw_df)
    save_inpatient_notes(filtered, output_path=output_path)
    return filtered


def ensure_minimum_row_count(df: pd.DataFrame, minimum_rows: int) -> None:
    actual_rows = len(df)
    if actual_rows < minimum_rows:
        raise ValueError(f"Expected at least {minimum_rows} rows, found {actual_rows}.")

