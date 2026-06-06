"""Train a leakage-aware late-fusion readmission meta-model on saved predictions."""

from __future__ import annotations

import argparse
import os
from functools import reduce
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.modeling_utils import evaluate_binary_predictions, save_json, save_pickle

JOIN_KEYS = ["split", "subject_id", "hadm_id"]
TARGET_COLUMN = "readmission_label"
PROBABILITY_COLUMN = "readmission_probability"
REQUIRED_COLUMNS = ["model", *JOIN_KEYS, TARGET_COLUMN, PROBABILITY_COLUMN]

DEFAULT_OUTPUT_DIR = Path("/kaggle/working/fusion_outputs")
DEFAULT_STRUCTURED_PATH = Path(
    os.getenv("STRUCTURED_PREDICTIONS", "/kaggle/input/fbi-predictions/structured_model_predictions.csv")
)
DEFAULT_TFIDF_PATH = Path(os.getenv("TFIDF_PREDICTIONS", "/kaggle/input/fbi-predictions/text_tfidf_predictions.csv"))
DEFAULT_BERT_PATH = Path(
    os.getenv("BERT_PREDICTIONS", "/kaggle/working/clinicalbert_outputs/predictions/clinicalbert_predictions.csv")
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments while tolerating Kaggle notebook extras."""

    parser = argparse.ArgumentParser(description="Train a late-fusion readmission meta-model from saved predictions.")
    parser.add_argument("--structured-predictions", type=Path, default=DEFAULT_STRUCTURED_PATH)
    parser.add_argument("--tfidf-predictions", type=Path, default=DEFAULT_TFIDF_PATH)
    parser.add_argument("--bert-predictions", type=Path, default=DEFAULT_BERT_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--structured-model", type=str, default="xgboost")
    parser.add_argument("--tfidf-model", type=str, default="tfidf_logistic_regression")
    parser.add_argument("--bert-model", type=str, default="clinicalbert")
    parser.add_argument("--meta-train-split", type=str, default="validation")
    parser.add_argument("--test-split", type=str, default="test")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_known_args()[0]


def resolve_file(file_path: Path, file_name: str) -> Path:
    """Resolve a prediction file, auto-detecting common Kaggle locations if needed."""

    if file_path.exists():
        return file_path

    search_roots = [Path("/kaggle/working"), Path("/kaggle/input"), Path(".")]
    for root in search_roots:
        if not root.exists():
            continue
        matches = sorted(root.rglob(file_name))
        if matches:
            print(f"Auto-detected {file_name}: {matches[0]}")
            return matches[0]

    raise FileNotFoundError(f"Could not find {file_name}. Pass it explicitly.")


def validate_prediction_columns(dataframe: pd.DataFrame, file_path: Path) -> None:
    """Ensure a prediction file contains the required columns."""

    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(dataframe.columns))
    if missing_columns:
        raise ValueError(f"{file_path} is missing required columns: {', '.join(missing_columns)}")


def load_model_predictions(
    file_path: Path,
    model_name: str,
    feature_name: str,
) -> pd.DataFrame:
    """Load one model's predictions and rename its probability column."""

    dataframe = pd.read_csv(file_path, usecols=lambda column: column in REQUIRED_COLUMNS, low_memory=False)
    validate_prediction_columns(dataframe, file_path)

    model_predictions = dataframe[dataframe["model"] == model_name].copy()
    if model_predictions.empty:
        available_models = sorted(dataframe["model"].dropna().unique().tolist())
        raise ValueError(
            f"No rows for model='{model_name}' in {file_path}. Available models: {available_models}"
        )

    if model_predictions[JOIN_KEYS].duplicated().any():
        duplicates = model_predictions.loc[model_predictions[JOIN_KEYS].duplicated(), JOIN_KEYS].head()
        raise ValueError(f"Duplicate predictions found for model='{model_name}':\n{duplicates}")

    model_predictions = model_predictions[JOIN_KEYS + [TARGET_COLUMN, PROBABILITY_COLUMN]].copy()
    model_predictions[feature_name] = model_predictions[PROBABILITY_COLUMN].astype(float)
    model_predictions[TARGET_COLUMN] = model_predictions[TARGET_COLUMN].astype(int)
    return model_predictions.drop(columns=[PROBABILITY_COLUMN])


def merge_prediction_frames(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
    """Merge two prediction frames and verify label consistency."""

    merged = left.merge(right, on=JOIN_KEYS, how="inner", suffixes=("", "_right"), validate="one_to_one")
    if len(merged) != len(left) or len(merged) != len(right):
        raise ValueError(
            "Prediction files do not cover the same admissions. "
            f"left={len(left):,}, right={len(right):,}, merged={len(merged):,}"
        )

    right_target = f"{TARGET_COLUMN}_right"
    if not (merged[TARGET_COLUMN] == merged[right_target]).all():
        raise ValueError("Readmission labels do not match across prediction files.")

    return merged.drop(columns=[right_target])


def combine_predictions(prediction_frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Combine base-model predictions into one fusion dataset."""

    fused = reduce(merge_prediction_frames, prediction_frames)
    return fused.sort_values(JOIN_KEYS).reset_index(drop=True)


def validate_fusion_dataset(
    dataframe: pd.DataFrame,
    feature_columns: list[str],
    meta_train_split: str,
    test_split: str,
) -> None:
    """Validate the fusion dataset before meta-model training."""

    required_splits = {meta_train_split, test_split}
    available_splits = set(dataframe["split"].dropna().unique().tolist())
    missing_splits = sorted(required_splits - available_splits)
    if missing_splits:
        raise ValueError(f"Missing required split(s): {missing_splits}. Available splits: {sorted(available_splits)}")

    for feature_column in feature_columns:
        if dataframe[feature_column].isna().any():
            raise ValueError(f"{feature_column} contains missing probabilities.")
        if not dataframe[feature_column].between(0, 1).all():
            raise ValueError(f"{feature_column} contains values outside [0, 1].")

    meta_train_ids = set(dataframe.loc[dataframe["split"] == meta_train_split, "subject_id"])
    test_ids = set(dataframe.loc[dataframe["split"] == test_split, "subject_id"])
    if meta_train_ids & test_ids:
        raise ValueError("Patient leakage detected between the meta-train split and held-out test split.")


def build_meta_model(random_state: int) -> Pipeline:
    """Build the late-fusion Logistic Regression model."""

    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1_000,
                    random_state=random_state,
                ),
            ),
        ]
    )


def get_split_role(split_name: str, meta_train_split: str, test_split: str) -> str:
    """Return the evaluation role for a split."""

    if split_name == meta_train_split:
        return "meta_train"
    if split_name == test_split:
        return "held_out_test"
    return "other"


def evaluate_probability_column(
    dataframe: pd.DataFrame,
    probability_column: str,
    split_name: str,
    model_name: str,
    meta_train_split: str,
    test_split: str,
    threshold: float,
) -> dict[str, Any]:
    """Evaluate one probability column on one split."""

    split_df = dataframe[dataframe["split"] == split_name].copy()
    metrics = evaluate_binary_predictions(
        split_df[TARGET_COLUMN],
        split_df[probability_column].to_numpy(),
        threshold=threshold,
    )
    metrics.update(
        {
            "model": model_name,
            "split": split_name,
            "split_role": get_split_role(split_name, meta_train_split, test_split),
        }
    )
    return metrics


def add_fusion_predictions(
    dataframe: pd.DataFrame,
    model: Pipeline,
    feature_columns: list[str],
    threshold: float,
    meta_train_split: str,
    test_split: str,
) -> pd.DataFrame:
    """Append late-fusion probabilities and predictions."""

    output = dataframe.copy()
    output["fusion_probability"] = model.predict_proba(output[feature_columns])[:, 1]
    output["fusion_prediction"] = (output["fusion_probability"] >= threshold).astype(int)
    output["split_role"] = output["split"].map(lambda value: get_split_role(value, meta_train_split, test_split))
    return output


def print_metrics(metrics: list[dict[str, Any]]) -> None:
    """Print a compact metrics table."""

    metrics_df = pd.DataFrame(metrics).sort_values(["split_role", "split", "model"]).reset_index(drop=True)
    display_columns = ["model", "split", "split_role", "auroc", "auprc", "accuracy", "f1"]
    print("\nLate-fusion comparison metrics:")
    print(metrics_df[display_columns].to_string(index=False, float_format=lambda value: f"{value:.4f}"))


def run_late_fusion(args: argparse.Namespace) -> None:
    """Run late fusion from saved base-model prediction files."""

    structured_path = resolve_file(args.structured_predictions, "structured_model_predictions.csv")
    tfidf_path = resolve_file(args.tfidf_predictions, "text_tfidf_predictions.csv")
    bert_path = resolve_file(args.bert_predictions, "clinicalbert_predictions.csv")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir = args.output_dir / "predictions"
    metrics_dir = args.output_dir / "metrics"
    models_dir = args.output_dir / "models"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    prediction_frames = [
        load_model_predictions(structured_path, args.structured_model, "structured_probability"),
        load_model_predictions(tfidf_path, args.tfidf_model, "tfidf_probability"),
        load_model_predictions(bert_path, args.bert_model, "bert_probability"),
    ]
    fused = combine_predictions(prediction_frames)
    feature_columns = ["structured_probability", "tfidf_probability", "bert_probability"]
    validate_fusion_dataset(fused, feature_columns, args.meta_train_split, args.test_split)

    meta_train_df = fused[fused["split"] == args.meta_train_split].copy()
    test_df = fused[fused["split"] == args.test_split].copy()

    print(f"Combined prediction dataset shape: {fused.shape}")
    print(f"Meta-train split: {args.meta_train_split} rows={len(meta_train_df):,}")
    print(f"Held-out test split: {args.test_split} rows={len(test_df):,}")
    print("Patient leakage check: PASSED - no subject_id overlap between meta-train and test.")

    meta_model = build_meta_model(random_state=args.random_state)
    meta_model.fit(meta_train_df[feature_columns], meta_train_df[TARGET_COLUMN])
    fused_with_predictions = add_fusion_predictions(
        fused,
        meta_model,
        feature_columns,
        threshold=args.threshold,
        meta_train_split=args.meta_train_split,
        test_split=args.test_split,
    )

    metrics: list[dict[str, Any]] = []
    base_model_mapping = {
        "structured_probability": "structured_only",
        "tfidf_probability": "tfidf_text_only",
        "bert_probability": "clinicalbert_text_only",
    }
    for split_name in [args.meta_train_split, args.test_split]:
        for probability_column, model_name in base_model_mapping.items():
            metrics.append(
                evaluate_probability_column(
                    fused_with_predictions,
                    probability_column,
                    split_name,
                    model_name,
                    args.meta_train_split,
                    args.test_split,
                    args.threshold,
                )
            )
        metrics.append(
            evaluate_probability_column(
                fused_with_predictions,
                "fusion_probability",
                split_name,
                "late_fusion_logistic_regression",
                args.meta_train_split,
                args.test_split,
                args.threshold,
            )
        )

    metrics_df = pd.DataFrame(metrics).sort_values(["split_role", "split", "model"]).reset_index(drop=True)
    fused.to_csv(predictions_dir / "fusion_input_dataset.csv", index=False)
    fused_with_predictions.to_csv(predictions_dir / "late_fusion_predictions.csv", index=False)
    metrics_df.to_csv(metrics_dir / "late_fusion_metrics.csv", index=False)
    save_json(metrics, metrics_dir / "late_fusion_metrics.json")
    save_json(
        {
            "structured_predictions": str(structured_path),
            "tfidf_predictions": str(tfidf_path),
            "bert_predictions": str(bert_path),
            "meta_train_split": args.meta_train_split,
            "test_split": args.test_split,
            "threshold": args.threshold,
            "note": (
                "Metrics on the meta-train split are optimistic because the fusion model is fitted there. "
                "Use the held_out_test rows for the leakage-safe final comparison."
            ),
        },
        metrics_dir / "late_fusion_run_summary.json",
    )
    save_pickle(meta_model, models_dir / "late_fusion_meta_model.pkl")

    print_metrics(metrics)
    print("\nUse the `held_out_test` rows as the final leakage-safe late-fusion result.")
    print(f"Saved fusion input dataset to: {predictions_dir / 'fusion_input_dataset.csv'}")
    print(f"Saved fusion predictions to: {predictions_dir / 'late_fusion_predictions.csv'}")
    print(f"Saved fusion metrics to: {metrics_dir / 'late_fusion_metrics.csv'}")
    print(f"Saved fusion meta-model to: {models_dir / 'late_fusion_meta_model.pkl'}")


def main() -> None:
    """CLI entry point."""

    run_late_fusion(parse_args())


if __name__ == "__main__":
    main()
