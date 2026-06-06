"""Create patient-level train/validation/test splits without leakage."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DATA_DIR, ensure_project_dirs
from src.logging_setup import setup_logging

DEFAULT_INPUT_PATH = DATA_DIR / "final_dataset_fixed.csv"
DEFAULT_TRAIN_PATH = DATA_DIR / "train.csv"
DEFAULT_VAL_PATH = DATA_DIR / "val.csv"
DEFAULT_TEST_PATH = DATA_DIR / "test.csv"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="Create patient-level train/val/test splits for MIMIC-IV.")
    parser.add_argument(
        "--input-path",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Path to the repaired final dataset.",
    )
    parser.add_argument(
        "--train-path",
        type=Path,
        default=DEFAULT_TRAIN_PATH,
        help="Destination CSV for the training split.",
    )
    parser.add_argument(
        "--val-path",
        type=Path,
        default=DEFAULT_VAL_PATH,
        help="Destination CSV for the validation split.",
    )
    parser.add_argument(
        "--test-path",
        type=Path,
        default=DEFAULT_TEST_PATH,
        help="Destination CSV for the test split.",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.70,
        help="Train split ratio.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.10,
        help="Validation split ratio.",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.20,
        help="Test split ratio.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducible patient splits.",
    )
    return parser.parse_args()


def validate_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> None:
    """Ensure the requested split ratios are valid."""

    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-9:
        msg = f"Split ratios must sum to 1.0, got {total:.6f}."
        raise ValueError(msg)


def load_dataset(file_path: Path) -> pd.DataFrame:
    """Load the repaired final dataset."""

    return pd.read_csv(file_path, low_memory=False, memory_map=True)


def validate_dataset(dataframe: pd.DataFrame) -> None:
    """Ensure the required columns are present for patient-level splitting."""

    required_columns = {"subject_id", "hadm_id", "readmission_label"}
    missing_columns = sorted(required_columns - set(dataframe.columns))
    if missing_columns:
        msg = f"Missing required columns: {', '.join(missing_columns)}"
        raise ValueError(msg)

    if dataframe["subject_id"].isna().any():
        msg = "subject_id contains missing values."
        raise ValueError(msg)


def split_subject_ids(
    subject_ids: pd.Series,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    random_state: int,
) -> tuple[set[int], set[int], set[int]]:
    """Split unique patients into train, validation, and test sets."""

    train_subjects, temp_subjects = train_test_split(
        subject_ids.to_numpy(),
        test_size=(val_ratio + test_ratio),
        random_state=random_state,
        shuffle=True,
    )

    val_fraction_of_temp = val_ratio / (val_ratio + test_ratio)
    val_subjects, test_subjects = train_test_split(
        temp_subjects,
        train_size=val_fraction_of_temp,
        random_state=random_state,
        shuffle=True,
    )

    return set(train_subjects), set(val_subjects), set(test_subjects)


def build_split(dataframe: pd.DataFrame, subject_ids: set[int]) -> pd.DataFrame:
    """Return all admissions belonging to the requested patient set."""

    split = dataframe[dataframe["subject_id"].isin(subject_ids)].copy()
    return split.sort_values(by=["subject_id", "hadm_id"], kind="mergesort").reset_index(drop=True)


def validate_no_overlap(train_ids: set[int], val_ids: set[int], test_ids: set[int]) -> None:
    """Ensure the patient-level split has zero overlap across subsets."""

    if train_ids & val_ids:
        raise ValueError("Train and validation subject_id sets overlap.")
    if train_ids & test_ids:
        raise ValueError("Train and test subject_id sets overlap.")
    if val_ids & test_ids:
        raise ValueError("Validation and test subject_id sets overlap.")


def validate_patient_coverage(
    all_ids: set[int],
    train_ids: set[int],
    val_ids: set[int],
    test_ids: set[int],
) -> None:
    """Ensure every patient appears in exactly one split."""

    assigned_ids = train_ids | val_ids | test_ids
    if assigned_ids != all_ids:
        missing_ids = all_ids - assigned_ids
        extra_ids = assigned_ids - all_ids
        msg = (
            "Patient split coverage failed: "
            f"{len(missing_ids):,} missing IDs and {len(extra_ids):,} unexpected IDs."
        )
        raise ValueError(msg)


def validate_full_coverage(
    dataframe: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    """Ensure every row is assigned to exactly one split."""

    total_rows = len(train_df) + len(val_df) + len(test_df)
    if total_rows != len(dataframe):
        msg = "Split row counts do not sum to the original dataset size."
        raise ValueError(msg)


def print_split_summary(name: str, dataframe: pd.DataFrame) -> None:
    """Print row counts, patient counts, and class balance for one split."""

    class_counts = dataframe["readmission_label"].value_counts().sort_index()
    class_props = dataframe["readmission_label"].value_counts(normalize=True).sort_index().mul(100)

    print(f"{name} split:")
    print(f"  rows: {len(dataframe):,}")
    print(f"  unique patients: {dataframe['subject_id'].nunique():,}")
    for label_value in class_counts.index:
        print(
            f"  label={label_value}: count={int(class_counts[label_value]):,} "
            f"({class_props[label_value]:.2f}%)"
        )


def save_split(dataframe: pd.DataFrame, output_path: Path) -> None:
    """Write one dataset split to disk."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(output_path, index=False)


def main() -> None:
    """Create train/validation/test patient-level splits."""

    ensure_project_dirs()
    args = parse_args()
    logger = setup_logging(name="patient_splits", log_file="patient_splits.log")

    validate_ratios(args.train_ratio, args.val_ratio, args.test_ratio)

    if not args.input_path.exists():
        msg = f"Input file not found: {args.input_path}"
        raise FileNotFoundError(msg)

    logger.info("Loading repaired dataset from %s", args.input_path)
    dataset = load_dataset(args.input_path)
    validate_dataset(dataset)

    unique_subject_ids = pd.Series(sorted(dataset["subject_id"].astype("int64").unique()))
    logger.info("Splitting %s unique patients", f"{len(unique_subject_ids):,}")
    train_ids, val_ids, test_ids = split_subject_ids(
        subject_ids=unique_subject_ids,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_state=args.random_state,
    )

    validate_no_overlap(train_ids, val_ids, test_ids)
    validate_patient_coverage(set(unique_subject_ids), train_ids, val_ids, test_ids)

    logger.info("Mapping patient IDs back to admissions")
    train_df = build_split(dataset, train_ids)
    val_df = build_split(dataset, val_ids)
    test_df = build_split(dataset, test_ids)

    validate_full_coverage(dataset, train_df, val_df, test_df)
    print("Patient leakage check: PASSED - no subject_id overlap across splits.")
    print("Coverage check: PASSED - every row is assigned to exactly one split.")

    save_split(train_df, args.train_path)
    save_split(val_df, args.val_path)
    save_split(test_df, args.test_path)

    logger.info(
        "Saved train/val/test splits to %s, %s, and %s",
        args.train_path,
        args.val_path,
        args.test_path,
    )

    print_split_summary("Train", train_df)
    print_split_summary("Validation", val_df)
    print_split_summary("Test", test_df)


if __name__ == "__main__":
    main()
