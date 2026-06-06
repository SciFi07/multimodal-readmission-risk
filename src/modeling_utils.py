"""Reusable helpers for readmission modeling experiments."""

from __future__ import annotations

import json
import pickle
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score

DEFAULT_ID_COLUMNS = ["subject_id", "hadm_id"]


def set_seed(seed: int, *, cudnn_benchmark: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch for reproducible experiments."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.benchmark = cudnn_benchmark
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = True


def get_device(require_cuda: bool = False) -> torch.device:
    """Return the current torch device, optionally requiring CUDA."""

    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. In Kaggle, enable GPU acceleration.")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_data_dir(
    data_dir: Path,
    required_files: Sequence[str] = ("train.csv", "val.csv", "test.csv"),
) -> Path:
    """Locate the directory that contains the expected split CSV files."""

    if all((data_dir / file_name).exists() for file_name in required_files):
        return data_dir

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for first_required_file in kaggle_input.rglob(required_files[0]):
            candidate_dir = first_required_file.parent
            if all((candidate_dir / file_name).exists() for file_name in required_files):
                print(f"Auto-detected data directory: {candidate_dir}")
                return candidate_dir

    required_display = ", ".join(required_files)
    raise FileNotFoundError(
        f"Could not find {required_display}. Pass the correct folder with --data-dir. Tried: {data_dir}"
    )


def load_csv_split(
    file_path: Path,
    required_columns: Sequence[str],
    *,
    usecols: Sequence[str] | None = None,
    low_memory: bool = False,
    memory_map: bool = True,
    nrows: int | None = None,
) -> pd.DataFrame:
    """Load a split CSV and verify that its required columns are present."""

    if not file_path.exists():
        raise FileNotFoundError(f"Split file not found: {file_path}")

    dataframe = pd.read_csv(
        file_path,
        usecols=usecols,
        low_memory=low_memory,
        memory_map=memory_map,
        nrows=nrows,
    )
    validate_required_columns(dataframe, required_columns, file_path)
    return dataframe


def validate_required_columns(
    dataframe: pd.DataFrame,
    required_columns: Sequence[str],
    file_path: Path,
) -> None:
    """Ensure that a dataframe contains the required columns."""

    missing_columns = sorted(set(required_columns) - set(dataframe.columns))
    if missing_columns:
        raise ValueError(f"{file_path} is missing required columns: {', '.join(missing_columns)}")


def validate_binary_target(
    dataframe: pd.DataFrame,
    target_column: str,
    file_path: Path,
) -> None:
    """Ensure the target column is present, non-null, and binary."""

    if dataframe[target_column].isna().any():
        raise ValueError(f"{file_path} contains missing {target_column} values.")

    labels = set(dataframe[target_column].dropna().astype(int).unique().tolist())
    if not labels.issubset({0, 1}):
        raise ValueError(f"{file_path} contains non-binary labels: {sorted(labels)}")


def validate_non_empty_text(
    dataframe: pd.DataFrame,
    text_column: str,
    file_path: Path,
) -> None:
    """Ensure the text column does not contain empty strings."""

    empty_text_count = dataframe[text_column].fillna("").astype(str).str.strip().eq("").sum()
    if empty_text_count:
        raise ValueError(f"{file_path} contains {empty_text_count:,} empty {text_column} rows.")


def validate_patient_level_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    subject_column: str = "subject_id",
) -> None:
    """Guard against patient leakage across train, validation, and test splits."""

    train_ids = set(train_df[subject_column])
    val_ids = set(val_df[subject_column])
    test_ids = set(test_df[subject_column])

    if train_ids & val_ids:
        raise ValueError("Patient leakage detected: train and validation splits overlap.")
    if train_ids & test_ids:
        raise ValueError("Patient leakage detected: train and test splits overlap.")
    if val_ids & test_ids:
        raise ValueError("Patient leakage detected: validation and test splits overlap.")


def evaluate_binary_predictions(
    y_true: pd.Series | np.ndarray,
    y_probability: np.ndarray,
    *,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute binary classification metrics from probabilities."""

    y_true_array = np.asarray(y_true, dtype=np.int64)
    y_probability_array = np.asarray(y_probability, dtype=np.float32)
    y_prediction = (y_probability_array >= threshold).astype(np.int64)
    return {
        "auroc": float(roc_auc_score(y_true_array, y_probability_array)),
        "auprc": float(average_precision_score(y_true_array, y_probability_array)),
        "accuracy": float(accuracy_score(y_true_array, y_prediction)),
        "f1": float(f1_score(y_true_array, y_prediction)),
    }


def build_prediction_frame(
    dataframe: pd.DataFrame,
    model_name: str,
    split_name: str,
    y_probability: np.ndarray,
    *,
    target_column: str,
    id_columns: Sequence[str] = DEFAULT_ID_COLUMNS,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Create a traceable prediction dataframe for one model and split."""

    prediction_frame = dataframe[list(id_columns) + [target_column]].copy()
    prediction_frame.insert(0, "model", model_name)
    prediction_frame.insert(1, "split", split_name)
    prediction_frame["readmission_probability"] = np.asarray(y_probability, dtype=np.float32)
    prediction_frame["readmission_prediction"] = (
        prediction_frame["readmission_probability"].to_numpy() >= threshold
    ).astype(int)
    return prediction_frame


def print_class_balance(name: str, labels: pd.Series | np.ndarray) -> None:
    """Print count and percentage for the binary target."""

    label_series = pd.Series(labels, copy=False).astype(int)
    counts = label_series.value_counts().sort_index()
    proportions = label_series.value_counts(normalize=True).sort_index().mul(100)
    print(f"{name} class balance:")
    for label_value in counts.index.tolist():
        print(f"  label={label_value}: count={int(counts[label_value]):,} ({proportions[label_value]:.2f}%)")


def save_json(data: Any, file_path: Path) -> None:
    """Save JSON data to disk."""

    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def save_pickle(obj: Any, file_path: Path) -> None:
    """Save a pickled Python object."""

    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("wb") as file:
        pickle.dump(obj, file)
