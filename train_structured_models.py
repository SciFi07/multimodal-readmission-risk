"""Train structured-only readmission models on patient-level splits."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.config import DATA_DIR, OUTPUTS_DIR, ensure_project_dirs
from src.logging_setup import setup_logging

ID_COLUMNS = ["subject_id", "hadm_id"]
TARGET_COLUMN = "readmission_label"
TEXT_COLUMN = "cleaned_text"
EXCLUDED_FEATURE_COLUMNS = set(ID_COLUMNS + [TARGET_COLUMN, TEXT_COLUMN])

DEFAULT_TRAIN_PATH = DATA_DIR / "train.csv"
DEFAULT_VAL_PATH = DATA_DIR / "val.csv"
DEFAULT_TEST_PATH = DATA_DIR / "test.csv"
DEFAULT_MODELS_DIR = OUTPUTS_DIR / "models"
DEFAULT_PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
DEFAULT_METRICS_DIR = OUTPUTS_DIR / "metrics"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="Train structured-only readmission prediction models.")
    parser.add_argument("--train-path", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--val-path", type=Path, default=DEFAULT_VAL_PATH)
    parser.add_argument("--test-path", type=Path, default=DEFAULT_TEST_PATH)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--predictions-dir", type=Path, default=DEFAULT_PREDICTIONS_DIR)
    parser.add_argument("--metrics-dir", type=Path, default=DEFAULT_METRICS_DIR)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--xgb-n-estimators", type=int, default=300)
    return parser.parse_args()


def get_use_columns(file_path: Path) -> list[str]:
    """Read only non-text columns to avoid loading discharge summaries into memory."""

    columns = pd.read_csv(file_path, nrows=0).columns.tolist()
    return [column for column in columns if column != TEXT_COLUMN]


def load_split(file_path: Path) -> pd.DataFrame:
    """Load one split with only structured features, IDs, and target."""

    if not file_path.exists():
        raise FileNotFoundError(f"Split file not found: {file_path}")

    usecols = get_use_columns(file_path)
    dataframe = pd.read_csv(file_path, usecols=usecols, low_memory=False, memory_map=True)
    validate_required_columns(dataframe, file_path)
    return dataframe


def validate_required_columns(dataframe: pd.DataFrame, file_path: Path) -> None:
    """Ensure the columns needed for training and traceable predictions exist."""

    required_columns = set(ID_COLUMNS + [TARGET_COLUMN])
    missing_columns = sorted(required_columns - set(dataframe.columns))
    if missing_columns:
        msg = f"{file_path} is missing required columns: {', '.join(missing_columns)}"
        raise ValueError(msg)


def validate_patient_level_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    """Guard against patient leakage across train, validation, and test splits."""

    train_ids = set(train_df["subject_id"])
    val_ids = set(val_df["subject_id"])
    test_ids = set(test_df["subject_id"])

    if train_ids & val_ids:
        raise ValueError("Patient leakage detected: train and validation splits overlap.")
    if train_ids & test_ids:
        raise ValueError("Patient leakage detected: train and test splits overlap.")
    if val_ids & test_ids:
        raise ValueError("Patient leakage detected: validation and test splits overlap.")


def get_feature_columns(dataframe: pd.DataFrame) -> list[str]:
    """Return all structured feature columns, excluding IDs, text, and label."""

    feature_columns = [column for column in dataframe.columns if column not in EXCLUDED_FEATURE_COLUMNS]
    if not feature_columns:
        raise ValueError("No structured feature columns found.")
    return feature_columns


def split_features_and_target(
    dataframe: pd.DataFrame,
    feature_columns: list[str],
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate model inputs from the readmission target."""

    return dataframe[feature_columns].copy(), dataframe[TARGET_COLUMN].astype(int).copy()


def infer_column_types(dataframe: pd.DataFrame, feature_columns: list[str]) -> tuple[list[str], list[str]]:
    """Identify numeric and categorical feature columns for preprocessing."""

    feature_frame = dataframe[feature_columns]
    numeric_columns = feature_frame.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_columns = [column for column in feature_columns if column not in numeric_columns]
    return numeric_columns, categorical_columns


def make_one_hot_encoder() -> OneHotEncoder:
    """Create a version-compatible one-hot encoder."""

    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor(numeric_columns: list[str], categorical_columns: list[str]) -> ColumnTransformer:
    """Build train-only preprocessing for structured features."""

    transformers: list[tuple[str, Pipeline, list[str]]] = []

    if numeric_columns:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, numeric_columns))

    if categorical_columns:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("one_hot", make_one_hot_encoder()),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical_columns))

    return ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=False)


def calculate_scale_pos_weight(y_train: pd.Series) -> float:
    """Return XGBoost's class-imbalance weight as negative / positive labels."""

    class_counts = y_train.value_counts()
    negative_count = int(class_counts.get(0, 0))
    positive_count = int(class_counts.get(1, 0))
    if positive_count == 0:
        raise ValueError("Training target contains no positive readmission labels.")
    return negative_count / positive_count


def build_models(
    numeric_columns: list[str],
    categorical_columns: list[str],
    y_train: pd.Series,
    random_state: int,
    xgb_n_estimators: int,
) -> dict[str, Pipeline]:
    """Create structured-only model pipelines with train-only preprocessing."""

    scale_pos_weight = calculate_scale_pos_weight(y_train)

    logistic_regression = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(numeric_columns, categorical_columns)),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2_000,
                    random_state=random_state,
                ),
            ),
        ]
    )

    xgboost = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(numeric_columns, categorical_columns)),
            (
                "model",
                XGBClassifier(
                    n_estimators=xgb_n_estimators,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    objective="binary:logistic",
                    eval_metric="logloss",
                    scale_pos_weight=scale_pos_weight,
                    random_state=random_state,
                    n_jobs=-1,
                    tree_method="hist",
                ),
            ),
        ]
    )

    return {
        "logistic_regression": logistic_regression,
        "xgboost": xgboost,
    }


def evaluate_predictions(y_true: pd.Series, y_probability: np.ndarray) -> dict[str, float]:
    """Compute threshold-independent and threshold-based classification metrics."""

    y_pred = (y_probability >= 0.5).astype(int)
    return {
        "auroc": roc_auc_score(y_true, y_probability),
        "auprc": average_precision_score(y_true, y_probability),
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }


def predict_probabilities(model: Pipeline, features: pd.DataFrame) -> np.ndarray:
    """Return positive-class probabilities for a fitted classifier pipeline."""

    if hasattr(model, "predict_proba"):
        return model.predict_proba(features)[:, 1]
    raise AttributeError("Model pipeline does not expose predict_proba().")


def build_prediction_frame(
    dataframe: pd.DataFrame,
    model_name: str,
    split_name: str,
    y_probability: np.ndarray,
) -> pd.DataFrame:
    """Create a traceable prediction dataframe for one model/split pair."""

    prediction_frame = dataframe[ID_COLUMNS + [TARGET_COLUMN]].copy()
    prediction_frame.insert(0, "model", model_name)
    prediction_frame.insert(1, "split", split_name)
    prediction_frame["readmission_probability"] = y_probability
    prediction_frame["readmission_prediction"] = (y_probability >= 0.5).astype(int)
    return prediction_frame


def save_pickle(obj: Any, file_path: Path) -> None:
    """Save a fitted model pipeline."""

    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("wb") as file:
        pickle.dump(obj, file)


def save_metrics(metrics: list[dict[str, Any]], metrics_dir: Path) -> None:
    """Save metrics in CSV and JSON formats."""

    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_df = pd.DataFrame(metrics).sort_values(["model", "split"]).reset_index(drop=True)
    metrics_df.to_csv(metrics_dir / "structured_model_metrics.csv", index=False)

    with (metrics_dir / "structured_model_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)


def save_predictions(predictions: list[pd.DataFrame], predictions_dir: Path) -> None:
    """Save all model predictions in one tidy CSV."""

    predictions_dir.mkdir(parents=True, exist_ok=True)
    prediction_df = pd.concat(predictions, ignore_index=True)
    prediction_df.to_csv(predictions_dir / "structured_model_predictions.csv", index=False)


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
    print("\nStructured-only model metrics:")
    print(metrics_df[display_columns].to_string(index=False, float_format=lambda value: f"{value:.4f}"))


def train_and_evaluate(args: argparse.Namespace) -> None:
    """Run the full structured-only training and evaluation workflow."""

    ensure_project_dirs()
    logger = setup_logging(name="structured_models", log_file="structured_models.log")

    logger.info("Loading train, validation, and test splits")
    train_df = load_split(args.train_path)
    val_df = load_split(args.val_path)
    test_df = load_split(args.test_path)
    validate_patient_level_splits(train_df, val_df, test_df)
    print("Patient leakage check: PASSED - no subject_id overlap across splits.")

    feature_columns = get_feature_columns(train_df)
    numeric_columns, categorical_columns = infer_column_types(train_df, feature_columns)
    logger.info("Using %s structured features", f"{len(feature_columns):,}")
    logger.info("Numeric features: %s", f"{len(numeric_columns):,}")
    logger.info("Categorical features: %s", f"{len(categorical_columns):,}")

    X_train, y_train = split_features_and_target(train_df, feature_columns)
    X_val, y_val = split_features_and_target(val_df, feature_columns)
    X_test, y_test = split_features_and_target(test_df, feature_columns)

    print_class_balance("Train", y_train)
    print_class_balance("Validation", y_val)
    print_class_balance("Test", y_test)

    models = build_models(
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        y_train=y_train,
        random_state=args.random_state,
        xgb_n_estimators=args.xgb_n_estimators,
    )

    metrics: list[dict[str, Any]] = []
    predictions: list[pd.DataFrame] = []
    evaluation_splits = {
        "validation": (val_df, X_val, y_val),
        "test": (test_df, X_test, y_test),
    }

    for model_name, model in models.items():
        logger.info("Training %s", model_name)
        model.fit(X_train, y_train)
        save_pickle(model, args.models_dir / f"{model_name}_structured.pkl")

        for split_name, (split_df, X_split, y_split) in evaluation_splits.items():
            y_probability = predict_probabilities(model, X_split)
            split_metrics = evaluate_predictions(y_split, y_probability)
            split_metrics.update({"model": model_name, "split": split_name})
            metrics.append(split_metrics)
            predictions.append(build_prediction_frame(split_df, model_name, split_name, y_probability))

    save_metrics(metrics, args.metrics_dir)
    save_predictions(predictions, args.predictions_dir)
    print_metrics(metrics)

    logger.info("Saved models to %s", args.models_dir)
    logger.info("Saved predictions to %s", args.predictions_dir)
    logger.info("Saved metrics to %s", args.metrics_dir)


def main() -> None:
    """CLI entry point."""

    train_and_evaluate(parse_args())


if __name__ == "__main__":
    main()
