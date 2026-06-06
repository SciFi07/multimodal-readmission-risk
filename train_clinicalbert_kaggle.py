"""Train a text-only ClinicalBERT readmission model on Kaggle GPU."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.cuda.amp import GradScaler
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from src.modeling_utils import (
    build_prediction_frame,
    evaluate_binary_predictions,
    get_device,
    load_csv_split,
    print_class_balance,
    resolve_data_dir,
    save_json,
    set_seed,
    validate_binary_target,
    validate_non_empty_text,
    validate_patient_level_splits,
)

MODEL_NAME = "emilyalsentzer/Bio_ClinicalBERT"
TEXT_COLUMN = "cleaned_text"
TARGET_COLUMN = "readmission_label"
ID_COLUMNS = ["subject_id", "hadm_id"]
REQUIRED_COLUMNS = ID_COLUMNS + [TEXT_COLUMN, TARGET_COLUMN]
MODEL_LABEL = "clinicalbert"

DEFAULT_DATA_DIR = Path(os.getenv("KAGGLE_DATA_DIR", "/kaggle/input/fbi-project"))
DEFAULT_OUTPUT_DIR = Path("/kaggle/working/clinicalbert_outputs")


class ClinicalTextDataset(Dataset):
    """Torch dataset for tokenizing clinical discharge summaries on the fly."""

    def __init__(self, dataframe: pd.DataFrame) -> None:
        self.texts = dataframe[TEXT_COLUMN].fillna("").astype(str).tolist()
        self.labels = dataframe[TARGET_COLUMN].astype(np.float32).to_numpy()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {"text": self.texts[index], "label": self.labels[index]}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments while tolerating Kaggle notebook extras."""

    parser = argparse.ArgumentParser(description="Train a text-only ClinicalBERT readmission model.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model-name-or-path", type=str, default=MODEL_NAME)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--train-batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--early-stopping-patience", type=int, default=2)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--max-train-rows", type=int, default=None)
    parser.add_argument("--allow-cpu", action="store_true")
    return parser.parse_known_args()[0]


def load_text_split(file_path: Path, max_rows: int | None = None) -> pd.DataFrame:
    """Load a text split with only the columns needed for training."""

    dataframe = load_csv_split(
        file_path,
        required_columns=REQUIRED_COLUMNS,
        usecols=REQUIRED_COLUMNS,
        nrows=max_rows,
    )
    validate_binary_target(dataframe, TARGET_COLUMN, file_path)
    validate_non_empty_text(dataframe, TEXT_COLUMN, file_path)
    dataframe[TEXT_COLUMN] = dataframe[TEXT_COLUMN].fillna("").astype(str)
    dataframe[TARGET_COLUMN] = dataframe[TARGET_COLUMN].astype(int)
    return dataframe


def make_collate_fn(tokenizer: AutoTokenizer, max_length: int):
    """Create a dynamic-padding collate function."""

    def collate_fn(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        encoded = tokenizer(
            [item["text"] for item in batch],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded["labels"] = torch.tensor([item["label"] for item in batch], dtype=torch.float32)
        return encoded

    return collate_fn


def build_loader(
    dataframe: pd.DataFrame,
    tokenizer: AutoTokenizer,
    batch_size: int,
    max_length: int,
    num_workers: int,
    shuffle: bool,
) -> DataLoader:
    """Build a memory-aware dataloader for Kaggle training or evaluation."""

    return DataLoader(
        ClinicalTextDataset(dataframe),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        collate_fn=make_collate_fn(tokenizer, max_length),
    )


def move_batch_to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    """Move a tokenized batch to the requested device."""

    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def load_model(model_name_or_path: str, enable_gradient_checkpointing: bool) -> AutoModelForSequenceClassification:
    """Load the ClinicalBERT classification model."""

    model = AutoModelForSequenceClassification.from_pretrained(model_name_or_path, num_labels=1)
    if enable_gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model, "config"):
            model.config.use_cache = False
    return model


def calculate_pos_weight(labels: pd.Series, device: torch.device) -> torch.Tensor:
    """Return the class-imbalance weight for BCEWithLogitsLoss."""

    counts = labels.value_counts()
    negative_count = float(counts.get(0, 0))
    positive_count = float(counts.get(1, 0))
    if positive_count == 0:
        raise ValueError("Training split contains no positive labels.")
    return torch.tensor([negative_count / positive_count], dtype=torch.float32, device=device)


def compute_total_optimizer_steps(
    dataloader: DataLoader,
    gradient_accumulation_steps: int,
    epochs: int,
) -> int:
    """Compute optimizer steps after gradient accumulation."""

    steps_per_epoch = math.ceil(len(dataloader) / max(gradient_accumulation_steps, 1))
    return max(steps_per_epoch * max(epochs, 1), 1)


def get_autocast_context(device: torch.device):
    """Return an autocast context configured for the current device."""

    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda")


def train_one_epoch(
    model: AutoModelForSequenceClassification,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    loss_fn: nn.BCEWithLogitsLoss,
    scaler: GradScaler,
    device: torch.device,
    gradient_accumulation_steps: int,
    max_grad_norm: float,
) -> float:
    """Train the model for one epoch."""

    model.train()
    optimizer.zero_grad(set_to_none=True)

    total_loss = 0.0
    total_examples = 0

    for step, batch in enumerate(tqdm(dataloader, desc="Training ClinicalBERT", leave=False), start=1):
        batch = move_batch_to_device(batch, device)
        labels = batch.pop("labels")

        with get_autocast_context(device):
            logits = model(**batch).logits.squeeze(-1)
            raw_loss = loss_fn(logits, labels)
            loss = raw_loss / max(gradient_accumulation_steps, 1)

        scaler.scale(loss).backward()

        if step % gradient_accumulation_steps == 0 or step == len(dataloader):
            scaler.unscale_(optimizer)
            clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

        batch_size = labels.size(0)
        total_loss += raw_loss.detach().item() * batch_size
        total_examples += batch_size

    return total_loss / max(total_examples, 1)


@torch.inference_mode()
def predict_probabilities(
    model: AutoModelForSequenceClassification,
    dataloader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    """Generate positive-class probabilities for a dataloader."""

    model.eval()
    probabilities: list[np.ndarray] = []

    for batch in tqdm(dataloader, desc="Predicting ClinicalBERT", leave=False):
        batch = move_batch_to_device(batch, device)
        batch.pop("labels")

        with get_autocast_context(device):
            logits = model(**batch).logits.squeeze(-1)

        probabilities.append(torch.sigmoid(logits).detach().cpu().numpy().astype(np.float32))

    return np.concatenate(probabilities, axis=0)


def serialize_args(args: argparse.Namespace) -> dict[str, Any]:
    """Convert argparse values into JSON-serializable types."""

    serialized: dict[str, Any] = {}
    for key, value in vars(args).items():
        serialized[key] = str(value) if isinstance(value, Path) else value
    return serialized


def print_metrics(metrics: list[dict[str, Any]]) -> None:
    """Print a compact metrics table."""

    metrics_df = pd.DataFrame(metrics).sort_values(["model", "split"]).reset_index(drop=True)
    display_columns = ["model", "split", "auroc", "auprc", "accuracy", "f1", "best_epoch"]
    print("\nClinicalBERT metrics:")
    print(metrics_df[display_columns].to_string(index=False, float_format=lambda value: f"{value:.4f}"))


def train_and_evaluate(args: argparse.Namespace) -> None:
    """Run the full text-only ClinicalBERT training workflow."""

    set_seed(args.random_state)
    device = get_device(require_cuda=not args.allow_cpu)
    data_dir = resolve_data_dir(args.data_dir)

    output_dir = args.output_dir
    model_dir = output_dir / "best_model"
    predictions_dir = output_dir / "predictions"
    metrics_dir = output_dir / "metrics"
    model_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    print(f"Using device: {device}")
    print(f"Loading data from: {data_dir}")
    print(f"Saving artifacts to: {output_dir}")
    print(f"Model source: {args.model_name_or_path}")

    train_df = load_text_split(data_dir / "train.csv", max_rows=args.max_train_rows)
    val_df = load_text_split(data_dir / "val.csv")
    test_df = load_text_split(data_dir / "test.csv")
    validate_patient_level_splits(train_df, val_df, test_df)
    print("Patient leakage check: PASSED - no subject_id overlap across splits.")

    print_class_balance("Train", train_df[TARGET_COLUMN])
    print_class_balance("Validation", val_df[TARGET_COLUMN])
    print_class_balance("Test", test_df[TARGET_COLUMN])

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
    model = load_model(args.model_name_or_path, enable_gradient_checkpointing=True).to(device)

    train_loader = build_loader(
        train_df,
        tokenizer,
        batch_size=args.train_batch_size,
        max_length=args.max_length,
        num_workers=args.num_workers,
        shuffle=True,
    )
    val_loader = build_loader(
        val_df,
        tokenizer,
        batch_size=args.eval_batch_size,
        max_length=args.max_length,
        num_workers=args.num_workers,
        shuffle=False,
    )
    test_loader = build_loader(
        test_df,
        tokenizer,
        batch_size=args.eval_batch_size,
        max_length=args.max_length,
        num_workers=args.num_workers,
        shuffle=False,
    )

    loss_fn = nn.BCEWithLogitsLoss(pos_weight=calculate_pos_weight(train_df[TARGET_COLUMN], device))
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    total_optimizer_steps = compute_total_optimizer_steps(
        train_loader,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        epochs=args.epochs,
    )
    warmup_steps = int(total_optimizer_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_optimizer_steps,
    )
    scaler = GradScaler(enabled=device.type == "cuda")

    best_val_auroc = -np.inf
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            loss_fn=loss_fn,
            scaler=scaler,
            device=device,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            max_grad_norm=args.max_grad_norm,
        )

        val_probability = predict_probabilities(model, val_loader, device)
        val_metrics = evaluate_binary_predictions(val_df[TARGET_COLUMN], val_probability, threshold=args.threshold)

        improved = val_metrics["auroc"] > best_val_auroc + args.min_delta
        if improved:
            best_val_auroc = val_metrics["auroc"]
            best_epoch = epoch
            epochs_without_improvement = 0
            model.save_pretrained(model_dir)
            tokenizer.save_pretrained(model_dir)
            print(f"New best validation AUROC: {best_val_auroc:.4f} at epoch {best_epoch}")
        else:
            epochs_without_improvement += 1

        current_lr = float(optimizer.param_groups[0]["lr"])
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "val_auroc": val_metrics["auroc"],
                "val_auprc": val_metrics["auprc"],
                "val_accuracy": val_metrics["accuracy"],
                "val_f1": val_metrics["f1"],
                "learning_rate": current_lr,
                "best_val_auroc": float(best_val_auroc),
                "improved": improved,
                "epochs_without_improvement": epochs_without_improvement,
            }
        )

        print(
            f"Epoch {epoch}/{args.epochs} | loss={train_loss:.4f} | "
            f"val_auroc={val_metrics['auroc']:.4f} | "
            f"val_auprc={val_metrics['auprc']:.4f} | "
            f"val_accuracy={val_metrics['accuracy']:.4f} | "
            f"val_f1={val_metrics['f1']:.4f} | "
            f"lr={current_lr:.2e}"
        )

        if args.early_stopping_patience > 0 and epochs_without_improvement >= args.early_stopping_patience:
            print(
                "Early stopping triggered: "
                f"no validation AUROC improvement for {epochs_without_improvement} epoch(s)."
            )
            break

    if best_epoch == 0:
        raise RuntimeError("No best ClinicalBERT checkpoint was saved.")

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    best_model = load_model(str(model_dir), enable_gradient_checkpointing=False).to(device)
    val_probability = predict_probabilities(best_model, val_loader, device)
    test_probability = predict_probabilities(best_model, test_loader, device)

    metrics = [
        {
            "model": MODEL_LABEL,
            "split": "validation",
            "best_epoch": best_epoch,
            **evaluate_binary_predictions(val_df[TARGET_COLUMN], val_probability, threshold=args.threshold),
        },
        {
            "model": MODEL_LABEL,
            "split": "test",
            "best_epoch": best_epoch,
            **evaluate_binary_predictions(test_df[TARGET_COLUMN], test_probability, threshold=args.threshold),
        },
    ]

    predictions = pd.concat(
        [
            build_prediction_frame(
                val_df,
                MODEL_LABEL,
                "validation",
                val_probability,
                target_column=TARGET_COLUMN,
                id_columns=ID_COLUMNS,
                threshold=args.threshold,
            ),
            build_prediction_frame(
                test_df,
                MODEL_LABEL,
                "test",
                test_probability,
                target_column=TARGET_COLUMN,
                id_columns=ID_COLUMNS,
                threshold=args.threshold,
            ),
        ],
        ignore_index=True,
    )

    metrics_df = pd.DataFrame(metrics).sort_values(["model", "split"]).reset_index(drop=True)
    history_df = pd.DataFrame(history)

    predictions.to_csv(predictions_dir / "clinicalbert_predictions.csv", index=False)
    metrics_df.to_csv(metrics_dir / "clinicalbert_metrics.csv", index=False)
    history_df.to_csv(metrics_dir / "clinicalbert_training_history.csv", index=False)

    save_json(metrics, metrics_dir / "clinicalbert_metrics.json")
    save_json(history, metrics_dir / "clinicalbert_training_history.json")
    save_json(serialize_args(args), metrics_dir / "clinicalbert_run_config.json")
    save_json(
        {
            "model_source": args.model_name_or_path,
            "best_model_dir": str(model_dir),
            "prediction_file": str(predictions_dir / "clinicalbert_predictions.csv"),
            "metrics_file": str(metrics_dir / "clinicalbert_metrics.csv"),
            "history_file": str(metrics_dir / "clinicalbert_training_history.csv"),
            "best_epoch": best_epoch,
            "available_splits": ["validation", "test"],
        },
        metrics_dir / "clinicalbert_artifact_summary.json",
    )

    print_metrics(metrics)
    print(f"\nBest ClinicalBERT epoch: {best_epoch}")
    print(f"Saved best model to: {model_dir}")
    print(f"Saved predictions to: {predictions_dir / 'clinicalbert_predictions.csv'}")
    print(f"Saved metrics to: {metrics_dir / 'clinicalbert_metrics.csv'}")


def main() -> None:
    """CLI entry point."""

    train_and_evaluate(parse_args())


if __name__ == "__main__":
    main()
