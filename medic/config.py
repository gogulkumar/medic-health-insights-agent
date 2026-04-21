from __future__ import annotations

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EVAL_DATA_DIR = DATA_DIR / "eval"
SYNTHETIC_DATA_DIR = DATA_DIR / "synthetic"

HF_DATASET_ID = "tchebonenko/MedicalTranscriptions"
INPATIENT_SPECIALTIES = {
    "general medicine",
    "cardiovascular / pulmonary",
    "cardiovascular-pulmonary",
    "surgery",
    "pulmonary",
    "cardiovascular",
}

DEFAULT_INPATIENT_NOTES_PATH = PROCESSED_DATA_DIR / "inpatient_notes.parquet"
DEFAULT_SYNTHETIC_HOSPITALIZATIONS_PATH = SYNTHETIC_DATA_DIR / "hospitalizations.json"
DEFAULT_GOLD_LABELS_PATH = EVAL_DATA_DIR / "gold_labels.json"
