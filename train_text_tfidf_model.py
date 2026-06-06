"""Train a text-only TF-IDF Logistic Regression model for readmission prediction."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)

from src.config import DATA_DIR, OUTPUTS_DIR, ensure_project_dirs
from src.logging_setup import setup_logging

ID_COLUMNS = ["subject_id", "hadm_id"]
TEXT_COLUMN = "cleaned_text"
TARGET_COLUMN = "readmission_label"
REQUIRED_COLUMNS = ID_COLUMNS + [TEXT_COLUMN, TARGET_COLUMN]
MODEL_NAME = "tfidf_logistic_regression"

DEFAULT_TRAIN_PATH = DATA_DIR / "train.csv"
DEFAULT_VAL_PATH = DATA_DIR / "val.csv"
DEFAULT_TEST_PATH = DATA_DIR / "test.csv"
DEFAULT_MODELS_DIR = OUTPUTS_DIR / "models"
DEFAULT_PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
DEFAULT_METRICS_DIR = OUTPUTS_DIR / "metrics"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="Train a text-only TF-IDF readmission model.")
    parser.add_argument("--train-path", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--val-path", type=Path, default=DEFAULT_VAL_PATH)
    parser.add_argument("--test-path", type=Path, default=DEFAULT_TEST_PATH)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--predictions-dir", type=Path, default=DEFAULT_PREDICTIONS_DIR)
    parser.add_argument("--metrics-dir", type=Path, default=DEFAULT_METRICS_DIR)
    parser.add_argument("--max-features", type=int, default=20_000)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def load_text_split(file_path: Path) -> pd.DataFrame:
    """Load only IDs, cleaned text, and target to minimize memory use."""

    if not file_path.exists():
        raise FileNotFoundError(f"Split file not found: {file_path}")

    dataframe = pd.read_csv(
        file_path,
        usecols=REQUIRED_COLUMNS,
        low_memory=False,
        memory_map=True,
    )
    validate_split(dataframe, file_path)
    dataframe[TEXT_COLUMN] = dataframe[TEXT_COLUMN].fillna("").astype(str)
    return dataframe


def validate_split(dataframe: pd.DataFrame, file_path: Path) -> None:
    """Validate columns and target values before model training."""

    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(dataframe.columns))
    if missing_columns:
        msg = f"{file_path} is missing required columns: {', '.join(missing_columns)}"
        raise ValueError(msg)

    if dataframe[TARGET_COLUMN].isna().any():
        raise ValueError(f"{file_path} contains missing readmission labels.")

    empty_text_count = dataframe[TEXT_COLUMN].fillna("").astype(str).str.strip().eq("").sum()
    if empty_text_count:
        raise ValueError(f"{file_path} contains {empty_text_count:,} empty cleaned_text rows.")


def validate_patient_level_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    """Confirm no patient appears in more than one split."""

    train_ids = set(train_df["subject_id"])
    val_ids = set(val_df["subject_id"])
    test_ids = set(test_df["subject_id"])

    if train_ids & val_ids:
        raise ValueError("Patient leakage detected: train and validation splits overlap.")
    if train_ids & test_ids:
        raise ValueError("Patient leakage detected: train and test splits overlap.")
    if val_ids & test_ids:
        raise ValueError("Patient leakage detected: validation and test splits overlap.")


def build_vectorizer(max_features: int) -> TfidfVectorizer:
    """Create a sparse TF-IDF vectorizer for unigram and bigram text features."""

    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        dtype=np.float32,
        lowercase=False,
    )


def build_model(random_state: int) -> LogisticRegression:
    """Create a class-balanced sparse Logistic Regression classifier."""

    return LogisticRegression(
        solver="liblinear",
        class_weight="balanced",
        max_iter=1_000,
        random_state=random_state,
    )


def get_text_and_target(dataframe: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Separate cleaned discharge text and target labels."""

    return dataframe[TEXT_COLUMN], dataframe[TARGET_COLUMN].astype(int)


def evaluate_predictions(y_true: pd.Series, y_probability: np.ndarray) -> dict[str, float]:
    """Evaluate probability predictions with threshold 0.5 for class metrics."""

    y_pred = (y_probability >= 0.5).astype(int)
    return {
        "auroc": roc_auc_score(y_true, y_probability),
        "auprc": average_precision_score(y_true, y_probability),
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }


def build_prediction_frame(
    dataframe: pd.DataFrame,
    split_name: str,
    y_probability: np.ndarray,
) -> pd.DataFrame:
    """Create traceable predictions for one split."""

    prediction_frame = dataframe[ID_COLUMNS + [TARGET_COLUMN]].copy()
    prediction_frame.insert(0, "model", MODEL_NAME)
    prediction_frame.insert(1, "split", split_name)
    prediction_frame["readmission_probability"] = y_probability
    prediction_frame["readmission_prediction"] = (y_probability >= 0.5).astype(int)
    return prediction_frame


def save_pickle(obj: Any, file_path: Path) -> None:
    """Save a fitted model artifact."""

    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("wb") as file:
        pickle.dump(obj, file)


def save_metrics(metrics: list[dict[str, Any]], metrics_dir: Path) -> None:
    """Save metrics in CSV and JSON formats."""

    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_df = pd.DataFrame(metrics).sort_values(["model", "split"]).reset_index(drop=True)
    metrics_df.to_csv(metrics_dir / "text_tfidf_metrics.csv", index=False)

    with (metrics_dir / "text_tfidf_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)


def save_predictions(predictions: list[pd.DataFrame], predictions_dir: Path) -> None:
    """Save validation and test predictions in one tidy CSV."""

    predictions_dir.mkdir(parents=True, exist_ok=True)
    prediction_df = pd.concat(predictions, ignore_index=True)
    prediction_df.to_csv(predictions_dir / "text_tfidf_predictions.csv", index=False)


def print_class_balance(name: str, y: pd.Series) -> None:
    """Print target class balance for a split."""

    counts = y.value_counts().sort_index()
    proportions = y.value_counts(normalize=True).sort_index().mul(100)
    print(f"{name} class balance:")
    for label_value in counts.index:
        print(f"  label={label_value}: count={int(counts[label_value]):,} ({proportions[label_value]:.2f}%)")


def print_metrics(metrics: list[dict[str, Any]]) -> None:
    """Print a compact metrics table."""

    metrics_df = pd.DataFrame(metrics).sort_values(["model", "split"])
    display_columns = ["model", "split", "auroc", "auprc", "accuracy", "f1"]
    print("\nText-only TF-IDF model metrics:")
    print(metrics_df[display_columns].to_string(index=False, float_format=lambda value: f"{value:.4f}"))


def train_and_evaluate(args: argparse.Namespace) -> None:
    """Run the full text-only TF-IDF training workflow."""

    ensure_project_dirs()
    logger = setup_logging(name="text_tfidf_model", log_file="text_tfidf_model.log")

    logger.info("Loading text-only train, validation, and test splits")
    train_df = load_text_split(args.train_path)
    val_df = load_text_split(args.val_path)
    test_df = load_text_split(args.test_path)
    validate_patient_level_splits(train_df, val_df, test_df)
    print("Patient leakage check: PASSED - no subject_id overlap across splits.")

    train_text, y_train = get_text_and_target(train_df)
    val_text, y_val = get_text_and_target(val_df)
    test_text, y_test = get_text_and_target(test_df)

    print_class_balance("Train", y_train)
    print_class_balance("Validation", y_val)
    print_class_balance("Test", y_test)

    vectorizer = build_vectorizer(max_features=args.max_features)
    model = build_model(random_state=args.random_state)

    logger.info("Fitting TF-IDF vectorizer on training text")
    X_train = vectorizer.fit_transform(train_text)
    logger.info("TF-IDF train matrix shape: %s", X_train.shape)

    logger.info("Training %s", MODEL_NAME)
    model.fit(X_train, y_train)

    metrics: list[dict[str, Any]] = []
    predictions: list[pd.DataFrame] = []
    evaluation_splits = {
        "validation": (val_df, val_text, y_val),
        "test": (test_df, test_text, y_test),
    }

    for split_name, (split_df, split_text, y_split) in evaluation_splits.items():
        logger.info("Transforming and evaluating %s split", split_name)
        X_split = vectorizer.transform(split_text)
        y_probability = model.predict_proba(X_split)[:, 1]
        split_metrics = evaluate_predictions(y_split, y_probability)
        split_metrics.update({"model": MODEL_NAME, "split": split_name})
        metrics.append(split_metrics)
        predictions.append(build_prediction_frame(split_df, split_name, y_probability))

    save_pickle(vectorizer, args.models_dir / "text_tfidf_vectorizer.pkl")
    save_pickle(model, args.models_dir / "text_logistic_regression_model.pkl")
    save_metrics(metrics, args.metrics_dir)
    save_predictions(predictions, args.predictions_dir)
    print_metrics(metrics)

    logger.info("Saved vectorizer and model to %s", args.models_dir)
    logger.info("Saved predictions to %s", args.predictions_dir)
    logger.info("Saved metrics to %s", args.metrics_dir)


def main() -> None:
    """CLI entry point."""

    train_and_evaluate(parse_args())


if __name__ == "__main__":
    main()
