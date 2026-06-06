"""Repair and validate the final MIMIC-IV modeling dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_DIR, ensure_project_dirs
from src.logging_setup import setup_logging

DEFAULT_INPUT_PATH = DATA_DIR / "final_dataset.csv"
DEFAULT_OUTPUT_PATH = DATA_DIR / "final_dataset_fixed.csv"

ADMISSION_TYPE_MAP = {
    "EW EMER.": "EMERGENCY",
    "DIRECT EMER.": "EMERGENCY",
    "URGENT": "EMERGENCY",
    "EU OBSERVATION": "EMERGENCY",
    "OBSERVATION ADMIT": "EMERGENCY",
    "DIRECT OBSERVATION": "EMERGENCY",
    "AMBULATORY OBSERVATION": "EMERGENCY",
    "ELECTIVE": "ELECTIVE",
    "SURGICAL SAME DAY ADMISSION": "ELECTIVE",
}

GENDER_MAP = {"F": 0, "M": 1}

LAB_BASE_NAMES = (
    "creatinine",
    "hemoglobin",
    "potassium",
    "sodium",
    "platelet_count",
    "white_blood_cell_count",
    "glucose",
    "bun",
)

LAB_VALUE_COLUMNS = tuple(
    column_name
    for lab_name in LAB_BASE_NAMES
    for column_name in (f"{lab_name}_min", f"{lab_name}_max")
)

REQUIRED_COLUMNS = {
    "subject_id",
    "hadm_id",
    "gender",
    "length_of_stay",
    "admission_type",
    "prior_admission_count",
    "icu_stay_flag",
    "charlson_comorbidity_index",
    "abnormal_lab_count",
    "prescription_count",
    "cleaned_text",
    "readmission_label",
    *LAB_VALUE_COLUMNS,
}

INTEGER_OUTPUT_COLUMNS = {
    "subject_id",
    "hadm_id",
    "gender",
    "prior_admission_count",
    "icu_stay_flag",
    "charlson_comorbidity_index",
    "abnormal_lab_count",
    "prescription_count",
    "readmission_label",
}

NUMERIC_FILL_EXCLUDE = {"subject_id", "hadm_id", "readmission_label"}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="Fix and validate the final MIMIC-IV dataset.")
    parser.add_argument(
        "--input-path",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Path to the input final dataset.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path to the repaired final dataset.",
    )
    return parser.parse_args()


def load_dataset(file_path: Path) -> pd.DataFrame:
    """Load the full final dataset with pandas."""

    return pd.read_csv(file_path, low_memory=False, memory_map=True)


def validate_columns(dataframe: pd.DataFrame) -> None:
    """Ensure the expected columns are present before fixing the dataset."""

    missing_columns = sorted(REQUIRED_COLUMNS - set(dataframe.columns))
    if missing_columns:
        msg = f"Missing required columns: {', '.join(missing_columns)}"
        raise ValueError(msg)


def drop_empty_text_rows(dataframe: pd.DataFrame, logger) -> pd.DataFrame:
    """Remove rows that do not contain usable discharge-summary text."""

    text_series = dataframe["cleaned_text"].fillna("").astype(str).str.strip()
    kept = dataframe.loc[text_series.ne("")].copy()
    dropped = len(dataframe) - len(kept)
    logger.info("Dropped %s rows with null or empty cleaned_text.", f"{dropped:,}")
    return kept


def deduplicate_rows(dataframe: pd.DataFrame, logger) -> pd.DataFrame:
    """Drop exact duplicates and enforce one row per admission."""

    deduplicated = dataframe.drop_duplicates().copy()
    exact_removed = len(dataframe) - len(deduplicated)
    if exact_removed:
        logger.warning("Removed %s exact duplicate rows.", f"{exact_removed:,}")

    if deduplicated["hadm_id"].duplicated().any():
        duplicate_count = int(deduplicated["hadm_id"].duplicated().sum())
        logger.warning(
            "Found %s duplicate hadm_id rows after exact deduplication. Keeping the first occurrence per hadm_id.",
            f"{duplicate_count:,}",
        )
        deduplicated = deduplicated.drop_duplicates(subset=["hadm_id"], keep="first").copy()

    return deduplicated


def clean_admission_type(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Map raw admission types into grouped categories."""

    cleaned = dataframe.copy()
    admission_type = cleaned["admission_type"].fillna("").astype(str).str.strip()
    cleaned["admission_type"] = admission_type.map(ADMISSION_TYPE_MAP).fillna("OTHER")
    return cleaned


def convert_gender_to_binary(dataframe: pd.DataFrame, logger) -> pd.DataFrame:
    """Convert gender to a binary numeric feature."""

    cleaned = dataframe.copy()
    raw_gender = cleaned["gender"].fillna("").astype(str).str.strip().str.upper()
    unknown_count = int((~raw_gender.isin(GENDER_MAP)).sum())
    if unknown_count:
        logger.warning("Found %s gender values outside {F, M}; they will be median-imputed later.", f"{unknown_count:,}")
    cleaned["gender"] = raw_gender.map(GENDER_MAP)
    return cleaned


def sanitize_negative_lab_values(dataframe: pd.DataFrame, logger) -> pd.DataFrame:
    """Replace invalid negative lab values with missing values before imputation."""

    cleaned = dataframe.copy()
    negative_mask = cleaned.loc[:, LAB_VALUE_COLUMNS] < 0
    negative_value_count = int(negative_mask.sum().sum())
    if negative_value_count:
        logger.warning(
            "Found %s negative lab values. Replacing them with NaN before imputation.",
            f"{negative_value_count:,}",
        )
        cleaned.loc[:, LAB_VALUE_COLUMNS] = cleaned.loc[:, LAB_VALUE_COLUMNS].mask(negative_mask)
    return cleaned


def recompute_abnormal_lab_count(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Rebuild the abnormal lab count from admission-level lab feature thresholds."""

    cleaned = dataframe.copy()

    abnormal_flags = pd.DataFrame(
        {
            "creatinine": cleaned["creatinine_max"] > 1.3,
            "hemoglobin": cleaned["hemoglobin_min"] < 12,
            "potassium": (cleaned["potassium_min"] < 3.5) | (cleaned["potassium_max"] > 5.0),
            "sodium": (cleaned["sodium_min"] < 135) | (cleaned["sodium_max"] > 145),
            "platelet_count": (cleaned["platelet_count_min"] < 150) | (cleaned["platelet_count_max"] > 400),
            "white_blood_cell_count": (
                (cleaned["white_blood_cell_count_min"] < 4) | (cleaned["white_blood_cell_count_max"] > 11)
            ),
            "glucose": cleaned["glucose_max"] > 140,
            "bun": cleaned["bun_max"] > 20,
        },
        index=cleaned.index,
    ).fillna(False)

    cleaned["abnormal_lab_count"] = abnormal_flags.sum(axis=1).astype("int64")
    return cleaned


def validate_lab_aggregation(dataframe: pd.DataFrame) -> None:
    """Report how often selected lab minima and maxima are identical."""

    print("lab min/max equality check:")
    warning_needed = False
    for lab_name in ("creatinine", "hemoglobin", "potassium", "sodium"):
        equal_pct = (dataframe[f"{lab_name}_min"].eq(dataframe[f"{lab_name}_max"]).mean()) * 100
        print(f"  {lab_name}: {equal_pct:.2f}% of rows have min == max")
        if equal_pct > 50:
            warning_needed = True

    if warning_needed:
        print("Possible aggregation issue in lab extraction")


def fill_missing_numeric_with_median(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Fill numeric feature gaps with column medians."""

    cleaned = dataframe.copy()
    numeric_columns = cleaned.select_dtypes(include=["number"]).columns.tolist()

    for column in numeric_columns:
        if column in NUMERIC_FILL_EXCLUDE:
            continue
        median_value = cleaned[column].median()
        if pd.isna(median_value):
            median_value = 0
        cleaned[column] = cleaned[column].fillna(median_value)

    return cleaned


def add_log_transforms(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Add optional log-transformed features for skewed counts and LOS."""

    cleaned = dataframe.copy()
    cleaned["los_log"] = np.log1p(np.clip(cleaned["length_of_stay"], a_min=0, a_max=None))
    cleaned["prescription_log"] = np.log1p(np.clip(cleaned["prescription_count"], a_min=0, a_max=None))
    return cleaned


def finalize_dtypes(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Cast key columns to stable output dtypes."""

    cleaned = dataframe.copy()
    for column in INTEGER_OUTPUT_COLUMNS:
        cleaned[column] = cleaned[column].round().astype("int64")
    return cleaned


def print_class_balance(labels: pd.Series) -> None:
    """Print readmission class counts and proportions."""

    counts = labels.value_counts().sort_index()
    proportions = labels.value_counts(normalize=True).sort_index().mul(100)

    print("class balance:")
    for label_value in counts.index:
        print(f"  label={label_value}: count={int(counts[label_value]):,} ({proportions[label_value]:.2f}%)")


def print_summary_stats(dataframe: pd.DataFrame) -> None:
    """Print high-signal numeric summary statistics."""

    print("summary stats:")
    print(dataframe.describe(include="number").transpose())


def print_missing_values(dataframe: pd.DataFrame) -> None:
    """Print the total number of missing values."""

    print(f"missing values: {int(dataframe.isna().sum().sum()):,}")


def print_abnormal_lab_distribution(dataframe: pd.DataFrame) -> None:
    """Print the distribution of the repaired abnormal lab count."""

    distribution = dataframe["abnormal_lab_count"].value_counts().sort_index()
    print("abnormal_lab_count distribution:")
    for value, count in distribution.items():
        print(f"  {int(value)}: {int(count):,}")


def print_sanity_checks(dataframe: pd.DataFrame) -> None:
    """Print the requested final validation summaries."""

    print(f"dataset shape: {dataframe.shape}")
    print_class_balance(dataframe["readmission_label"])
    print_summary_stats(dataframe)
    print_missing_values(dataframe)
    print_abnormal_lab_distribution(dataframe)


def fix_final_dataset(dataframe: pd.DataFrame, logger) -> pd.DataFrame:
    """Apply all requested dataset repairs in a stable, testable sequence."""

    fixed = dataframe.sort_values(by=["subject_id", "hadm_id"], kind="mergesort").reset_index(drop=True)
    fixed = drop_empty_text_rows(fixed, logger)
    fixed = deduplicate_rows(fixed, logger)
    fixed = clean_admission_type(fixed)
    fixed = convert_gender_to_binary(fixed, logger)
    fixed = sanitize_negative_lab_values(fixed, logger)

    validate_lab_aggregation(fixed)

    fixed = recompute_abnormal_lab_count(fixed)
    fixed = fill_missing_numeric_with_median(fixed)
    fixed = add_log_transforms(fixed)
    fixed = finalize_dtypes(fixed)

    if fixed["hadm_id"].duplicated().any():
        msg = "Fixed dataset still contains duplicate hadm_id values."
        raise ValueError(msg)

    return fixed


def main() -> None:
    """Load, fix, validate, and save the final dataset."""

    ensure_project_dirs()
    args = parse_args()
    logger = setup_logging(name="final_dataset_fix", log_file="final_dataset_fix.log")

    if not args.input_path.exists():
        msg = f"Input file not found: {args.input_path}"
        raise FileNotFoundError(msg)

    logger.info("Loading final dataset from %s", args.input_path)
    dataset = load_dataset(args.input_path)
    validate_columns(dataset)

    logger.info("Applying dataset repairs")
    fixed_dataset = fix_final_dataset(dataset, logger)

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    fixed_dataset.to_csv(args.output_path, index=False)

    logger.info("Saved %s repaired rows to %s", f"{len(fixed_dataset):,}", args.output_path)
    print_sanity_checks(fixed_dataset)
    print(f"saved to: {args.output_path}")


if __name__ == "__main__":
    main()
