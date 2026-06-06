"""Merge structured, text, and label tables into a final modeling dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import DATA_DIR, ensure_project_dirs
from src.logging_setup import setup_logging

DEFAULT_STRUCTURED_PATH = DATA_DIR / "structured_features.csv"
DEFAULT_TEXT_PATH = DATA_DIR / "text_features.csv"
DEFAULT_LABELS_PATH = DATA_DIR / "labels.csv"
DEFAULT_OUTPUT_PATH = DATA_DIR / "final_dataset.csv"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="Create the final merged readmission dataset.")
    parser.add_argument(
        "--structured-path",
        type=Path,
        default=DEFAULT_STRUCTURED_PATH,
        help="Path to structured admission-level features.",
    )
    parser.add_argument(
        "--text-path",
        type=Path,
        default=DEFAULT_TEXT_PATH,
        help="Path to cleaned discharge-summary text features.",
    )
    parser.add_argument(
        "--labels-path",
        type=Path,
        default=DEFAULT_LABELS_PATH,
        help="Path to readmission labels.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Destination CSV for the final merged dataset.",
    )
    return parser.parse_args()


def ensure_unique_key(dataframe: pd.DataFrame, name: str) -> None:
    """Raise if an input table does not have one row per `hadm_id`."""

    if dataframe["hadm_id"].duplicated().any():
        msg = f"{name} contains duplicate hadm_id values."
        raise ValueError(msg)


def print_class_balance(labels: pd.Series) -> None:
    """Print class-balance counts and proportions."""

    counts = labels.value_counts().sort_index()
    proportions = labels.value_counts(normalize=True).sort_index().mul(100)

    print("class balance:")
    for label_value in counts.index:
        print(
            f"  label={label_value}: count={int(counts[label_value]):,} "
            f"({proportions[label_value]:.2f}%)"
        )


def main() -> None:
    """Merge the prepared feature tables into the final dataset."""

    ensure_project_dirs()
    args = parse_args()
    logger = setup_logging(name="final_dataset", log_file="final_dataset.log")

    for path in (args.structured_path, args.text_path, args.labels_path):
        if not path.exists():
            msg = f"Required file not found: {path}"
            raise FileNotFoundError(msg)

    logger.info("Loading structured features from %s", args.structured_path)
    structured = pd.read_csv(args.structured_path)
    ensure_unique_key(structured, "structured_features")

    logger.info("Loading text features from %s", args.text_path)
    text_features = pd.read_csv(args.text_path)
    ensure_unique_key(text_features, "text_features")

    logger.info("Loading labels from %s", args.labels_path)
    labels = pd.read_csv(args.labels_path, usecols=["hadm_id", "readmission_label"])
    ensure_unique_key(labels, "labels")

    logger.info("Merging structured and text features")
    final_dataset = structured.merge(text_features, on="hadm_id", how="inner", validate="one_to_one")

    logger.info("Merging labels")
    final_dataset = final_dataset.merge(labels, on="hadm_id", how="inner", validate="one_to_one")
    final_dataset = final_dataset.sort_values(by=["subject_id", "hadm_id"], kind="mergesort").reset_index(drop=True)

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    final_dataset.to_csv(args.output_path, index=False)

    logger.info("Saved %s final rows to %s", f"{len(final_dataset):,}", args.output_path)
    print(f"final dataset shape: {final_dataset.shape}")
    print(f"final dataset saved to: {args.output_path}")
    print_class_balance(final_dataset["readmission_label"])


if __name__ == "__main__":
    main()
