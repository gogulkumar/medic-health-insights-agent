from __future__ import annotations

import argparse
import logging
from pathlib import Path

from medic.config import DEFAULT_INPATIENT_NOTES_PATH, HF_DATASET_ID
from medic.ingestion.hf_loader import download_and_prepare_inpatient_notes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download and filter MEDIC inpatient notes.")
    parser.add_argument("--dataset-id", default=HF_DATASET_ID, help="Hugging Face dataset identifier.")
    parser.add_argument(
        "--output",
        default=str(DEFAULT_INPATIENT_NOTES_PATH),
        help="Path for the filtered inpatient parquet file.",
    )
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args()
    output_path = Path(args.output)
    filtered = download_and_prepare_inpatient_notes(dataset_id=args.dataset_id, output_path=output_path)
    print(f"Wrote {len(filtered)} inpatient notes to {args.output}")


if __name__ == "__main__":
    main()
