from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from medic.config import (
    DEFAULT_GOLD_LABELS_PATH,
    DEFAULT_INPATIENT_NOTES_PATH,
    DEFAULT_SYNTHETIC_HOSPITALIZATIONS_PATH,
)
from medic.ingestion.synthesizer import (
    bootstrap_gold_labels,
    save_hospitalizations,
    summarize_note_type_distribution,
    synthesize_hospitalizations,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Synthesize MEDIC hospitalization cases.")
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPATIENT_NOTES_PATH),
        help="Path to the filtered inpatient parquet file.",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_SYNTHETIC_HOSPITALIZATIONS_PATH),
        help="Path for synthesized hospitalizations JSON.",
    )
    parser.add_argument(
        "--gold-output",
        default=str(DEFAULT_GOLD_LABELS_PATH),
        help="Path for the bootstrapped gold-label template JSON.",
    )
    parser.add_argument("--cases", type=int, default=100, help="Number of hospitalization cases to synthesize.")
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    gold_output_path = Path(args.gold_output)
    inpatient_notes = pd.read_parquet(input_path)
    hospitalizations = synthesize_hospitalizations(inpatient_notes, target_cases=args.cases)
    save_hospitalizations(hospitalizations, output_path=output_path)
    bootstrap_gold_labels(hospitalizations, output_path=gold_output_path)
    distribution = summarize_note_type_distribution(hospitalizations)
    print(f"Wrote {len(hospitalizations)} synthetic hospitalizations to {args.output}")
    print(f"Bootstrapped gold-label template at {args.gold_output}")
    print(f"Note type distribution: {distribution}")


if __name__ == "__main__":
    main()
