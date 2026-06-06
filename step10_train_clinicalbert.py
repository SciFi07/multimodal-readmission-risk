"""Step 10: Fine-tune Bio_ClinicalBERT for 30-day readmission prediction.

This script trains a text-only ClinicalBERT model using `cleaned_text`
from `train.csv`, selects the best checkpoint by validation AUROC, and
evaluates the best model on validation and test splits.

Saved artifacts inside `--output-dir`:
    best_model/
    predictions.csv
    metrics.csv
    training_history.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from torch import nn
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

MODEL_NAME = "emilyalsentzer/Bio_ClinicalBERT"
TEXT_COLUMN = "cleaned_text"
TARGET_COLUMN = "readmission_label"
ID_COLUMNS = ["subject_id", "hadm_id"]
REQUIRED_COLUMNS = ID_COLUMNS + [TEXT_COLUMN, TARGET_COLUMN]
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = SCRIPT_DIR / "data"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "outputs" / "step10_clinicalbert"
MODEL_SOURCE_FILENAMES = [
    "config.json",
    "model.safetensors",
    "model.safetensors.index.json",
    "vocab.txt",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "spiece.model",
    "sentencepiece.bpe.model",
]


class ReadmissionTextDataset(Dataset):
    """Dataset that stores raw text and binary labels."""

    def __init__(self, dataframe: pd.DataFrame) -> None:
        self.texts = dataframe[TEXT_COLUMN].fillna("").astype(str).tolist()
        self.labels = dataframe[TARGET_COLUMN].astype(np.float32).to_numpy()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {"text": self.texts[index], "label": self.labels[index]}


class BatchCollator:
    """Tokenize a batch with dynamic padding."""

    def __init__(self, tokenizer: AutoTokenizer, max_length: int) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            [item["text"] for item in batch],
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded["labels"] = torch.tensor([item["label"] for item in batch], dtype=torch.float32)
        return encoded


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = argparse.ArgumentParser(description="Step 10: Train a text-only Bio_ClinicalBERT readmission model.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Folder containing train.csv, val.csv, and test.csv.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Folder to save Step 10 outputs.")
    parser.add_argument("--model-name", type=str, default=MODEL_NAME, help="Hugging Face model name or local model path.")
    parser.add_argument("--epochs", type=int, default=4)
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
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--max-train-rows", type=int, default=None, help="Optional debug cap for train rows.")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow CPU execution if CUDA is unavailable.")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    """Set random seeds and enable faster GPU math where safe."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True


def get_device(allow_cpu: bool) -> torch.device:
    """Return the device for training."""

    if torch.cuda.is_available():
        return torch.device("cuda")
    if allow_cpu:
        return torch.device("cpu")
    raise RuntimeError("CUDA is not available. Use a GPU machine, or pass --allow-cpu to override.")


def resolve_split_paths(data_dir: Path) -> tuple[Path, Path, Path]:
    """Return train/validation/test split paths."""

    train_path = data_dir / "train.csv"
    val_path = data_dir / "val.csv"
    test_path = data_dir / "test.csv"

    missing = [str(path) for path in (train_path, val_path, test_path) if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required split file(s): {', '.join(missing)}")

    return train_path, val_path, test_path


def validate_split(dataframe: pd.DataFrame, file_path: Path) -> None:
    """Validate required columns, labels, and text quality."""

    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(dataframe.columns))
    if missing_columns:
        raise ValueError(f"{file_path} is missing required columns: {', '.join(missing_columns)}")

    if dataframe[TARGET_COLUMN].isna().any():
        raise ValueError(f"{file_path} contains missing {TARGET_COLUMN} values.")

    labels = set(dataframe[TARGET_COLUMN].dropna().astype(int).unique().tolist())
    if not labels.issubset({0, 1}):
        raise ValueError(f"{file_path} contains non-binary labels: {sorted(labels)}")

    empty_text_count = dataframe[TEXT_COLUMN].fillna("").astype(str).str.strip().eq("").sum()
    if empty_text_count:
        raise ValueError(f"{file_path} contains {empty_text_count:,} empty {TEXT_COLUMN} rows.")


def load_split(file_path: Path, max_rows: int | None = None) -> pd.DataFrame:
    """Load a split using only the needed columns."""

    dataframe = pd.read_csv(
        file_path,
        usecols=REQUIRED_COLUMNS,
        nrows=max_rows,
        low_memory=False,
        memory_map=True,
    )
    validate_split(dataframe, file_path)
    dataframe[TEXT_COLUMN] = dataframe[TEXT_COLUMN].fillna("").astype(str)
    dataframe[TARGET_COLUMN] = dataframe[TARGET_COLUMN].astype(int)
    return dataframe


def validate_patient_level_splits(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Ensure there is no subject_id overlap across splits."""

    train_ids = set(train_df["subject_id"])
    val_ids = set(val_df["subject_id"])
    test_ids = set(test_df["subject_id"])

    if train_ids & val_ids:
        raise ValueError("Patient leakage detected between train and validation splits.")
    if train_ids & test_ids:
        raise ValueError("Patient leakage detected between train and test splits.")
    if val_ids & test_ids:
        raise ValueError("Patient leakage detected between validation and test splits.")


def print_class_balance(split_name: str, labels: pd.Series) -> None:
    """Print class counts for one split."""

    counts = labels.value_counts().sort_index()
    proportions = labels.value_counts(normalize=True).sort_index().mul(100)
    print(f"{split_name} class balance:")
    for label_value in counts.index.tolist():
        print(f"  label={label_value}: count={int(counts[label_value]):,} ({proportions[label_value]:.2f}%)")


def build_dataloader(
    dataframe: pd.DataFrame,
    tokenizer: AutoTokenizer,
    batch_size: int,
    max_length: int,
    num_workers: int,
    shuffle: bool,
) -> DataLoader:
    """Build a dataloader with dynamic padding."""

    effective_workers = max(num_workers, 0)
    return DataLoader(
        ReadmissionTextDataset(dataframe),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=effective_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=effective_workers > 0,
        collate_fn=BatchCollator(tokenizer=tokenizer, max_length=max_length),
    )


def get_hf_hub_cache_dir() -> Path:
    """Return the Hugging Face hub cache directory."""

    for env_var in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        env_value = os.getenv(env_var)
        if env_value:
            return Path(env_value)
    return Path.home() / ".cache" / "huggingface" / "hub"


def read_ref_file(file_path: Path) -> str | None:
    """Read a Hugging Face cache ref file if present."""

    if not file_path.exists():
        return None
    content = file_path.read_text(encoding="utf-8").strip()
    return content or None


def maybe_link_or_copy(source_path: Path, destination_path: Path) -> None:
    """Materialize a file in a local directory using symlink or copy."""

    if destination_path.exists() or destination_path.is_symlink():
        destination_path.unlink()

    try:
        destination_path.symlink_to(source_path)
    except OSError:
        shutil.copy2(source_path, destination_path)


def build_cached_safetensors_model_dir(model_name: str, output_dir: Path) -> Path | None:
    """Build a local model directory from cached Hugging Face snapshot files."""

    if Path(model_name).exists():
        return Path(model_name)

    repo_cache_dir = get_hf_hub_cache_dir() / f"models--{model_name.replace('/', '--')}"
    snapshots_dir = repo_cache_dir / "snapshots"
    if not snapshots_dir.exists():
        return None

    safe_snapshot_dirs = sorted(
        [path for path in snapshots_dir.iterdir() if path.is_dir() and (path / "model.safetensors").exists()]
    )
    if not safe_snapshot_dirs:
        return None

    safe_snapshot_dir = safe_snapshot_dirs[-1]
    main_revision = read_ref_file(repo_cache_dir / "refs" / "main")
    main_snapshot_dir = snapshots_dir / main_revision if main_revision else None

    candidate_dirs: list[Path] = [safe_snapshot_dir]
    if main_snapshot_dir and main_snapshot_dir.exists():
        candidate_dirs.append(main_snapshot_dir)

    resolved_source_dir = output_dir / "_resolved_bioclinicalbert_source"
    if resolved_source_dir.exists():
        shutil.rmtree(resolved_source_dir)
    resolved_source_dir.mkdir(parents=True, exist_ok=True)

    copied_any = False
    for file_name in MODEL_SOURCE_FILENAMES:
        source_path = next((directory / file_name for directory in candidate_dirs if (directory / file_name).exists()), None)
        if source_path is None:
            continue
        maybe_link_or_copy(source_path, resolved_source_dir / file_name)
        copied_any = True

    if not copied_any or not (resolved_source_dir / "model.safetensors").exists():
        return None

    return resolved_source_dir


def resolve_model_source(model_name: str, output_dir: Path) -> str:
    """Resolve a local model directory when possible to avoid unsafe `.bin` loading."""

    if Path(model_name).exists():
        return str(Path(model_name))

    cached_source_dir = build_cached_safetensors_model_dir(model_name, output_dir)
    if cached_source_dir is not None:
        print(f"Using cached safetensors model source: {cached_source_dir}")
        return str(cached_source_dir)

    return model_name


def load_model(model_name: str, enable_gradient_checkpointing: bool) -> AutoModelForSequenceClassification:
    """Load Bio_ClinicalBERT for binary classification."""

    local_files_only = Path(model_name).exists()
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=1,
            use_safetensors=True,
            local_files_only=local_files_only,
        )
    except Exception as exc:
        raise RuntimeError(
            "Failed to load the model with safetensors. "
            "This environment blocks legacy `.bin` checkpoint loading on torch<2.6, "
            "so a safetensors checkpoint is required."
        ) from exc

    if enable_gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model, "config"):
            model.config.use_cache = False
    return model


def maybe_wrap_multi_gpu(model: nn.Module, device: torch.device) -> tuple[nn.Module, int]:
    """Wrap the model with DataParallel if multiple GPUs are available."""

    gpu_count = torch.cuda.device_count() if device.type == "cuda" else 0
    if gpu_count > 1:
        print(f"Using {gpu_count} GPUs with DataParallel")
        model = torch.nn.DataParallel(model)
    else:
        print(f"Using {max(gpu_count, 1) if device.type == 'cuda' else 1} device for training")
    return model, gpu_count


def unwrap_model(model: nn.Module) -> nn.Module:
    """Return the underlying model for saving."""

    return model.module if isinstance(model, torch.nn.DataParallel) else model


def move_batch_to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    """Move a batch to the selected device."""

    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def get_autocast_context(device: torch.device):
    """Return an autocast context if mixed precision is available."""

    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def calculate_pos_weight(labels: pd.Series, device: torch.device) -> torch.Tensor:
    """Return the negative-to-positive label ratio for BCEWithLogitsLoss."""

    counts = labels.value_counts()
    negative_count = float(counts.get(0, 0))
    positive_count = float(counts.get(1, 0))
    if positive_count == 0:
        raise ValueError("Training split contains no positive labels.")
    return torch.tensor([negative_count / positive_count], dtype=torch.float32, device=device)


def compute_total_training_steps(
    train_loader: DataLoader,
    gradient_accumulation_steps: int,
    epochs: int,
) -> int:
    """Compute optimizer step count after gradient accumulation."""

    steps_per_epoch = math.ceil(len(train_loader) / max(gradient_accumulation_steps, 1))
    return max(steps_per_epoch * max(epochs, 1), 1)


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    loss_fn: nn.Module,
    scaler: Any,
    device: torch.device,
    gradient_accumulation_steps: int,
    max_grad_norm: float,
) -> float:
    """Run one training epoch."""

    model.train()
    optimizer.zero_grad(set_to_none=True)

    total_loss = 0.0
    total_examples = 0

    for step, batch in enumerate(tqdm(train_loader, desc="Training", leave=False), start=1):
        batch = move_batch_to_device(batch, device)
        labels = batch.pop("labels")

        with get_autocast_context(device):
            logits = model(**batch).logits.squeeze(-1)
            raw_loss = loss_fn(logits, labels)
            loss = raw_loss / max(gradient_accumulation_steps, 1)

        scaler.scale(loss).backward()

        if step % gradient_accumulation_steps == 0 or step == len(train_loader):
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
def predict_probabilities(model: nn.Module, data_loader: DataLoader, device: torch.device) -> np.ndarray:
    """Return positive-class probabilities for a dataloader."""

    model.eval()
    probabilities: list[np.ndarray] = []

    for batch in tqdm(data_loader, desc="Predicting", leave=False):
        batch = move_batch_to_device(batch, device)
        batch.pop("labels")

        with get_autocast_context(device):
            logits = model(**batch).logits.squeeze(-1)

        batch_probabilities = torch.sigmoid(logits).detach().cpu().numpy().astype(np.float32)
        probabilities.append(batch_probabilities)

    return np.concatenate(probabilities, axis=0)


def evaluate_predictions(y_true: pd.Series, y_probability: np.ndarray, threshold: float) -> dict[str, float]:
    """Compute AUROC, AUPRC, Accuracy, and F1."""

    y_true_array = y_true.astype(int).to_numpy()
    y_probability_array = np.asarray(y_probability, dtype=np.float32)
    y_prediction = (y_probability_array >= threshold).astype(int)
    return {
        "auroc": float(roc_auc_score(y_true_array, y_probability_array)),
        "auprc": float(average_precision_score(y_true_array, y_probability_array)),
        "accuracy": float(accuracy_score(y_true_array, y_prediction)),
        "f1": float(f1_score(y_true_array, y_prediction)),
    }


def build_predictions_dataframe(
    dataframe: pd.DataFrame,
    split_name: str,
    y_probability: np.ndarray,
    threshold: float,
) -> pd.DataFrame:
    """Create a traceable predictions table."""

    predictions = dataframe[ID_COLUMNS + [TARGET_COLUMN]].copy()
    predictions.insert(0, "model", "clinicalbert")
    predictions.insert(1, "split", split_name)
    predictions["readmission_probability"] = np.asarray(y_probability, dtype=np.float32)
    predictions["readmission_prediction"] = (predictions["readmission_probability"] >= threshold).astype(int)
    return predictions


def save_training_history(history: list[dict[str, Any]], output_path: Path) -> None:
    """Save epoch-by-epoch training history as JSON."""

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(history, file, indent=2)


def print_metrics_table(metrics_df: pd.DataFrame) -> None:
    """Print a compact metrics summary."""

    display_columns = ["model", "split", "auroc", "auprc", "accuracy", "f1", "best_epoch"]
    print("\nFinal metrics:")
    print(metrics_df[display_columns].to_string(index=False, float_format=lambda value: f"{value:.4f}"))


def train_and_evaluate(args: argparse.Namespace) -> None:
    """Train Bio_ClinicalBERT, save the best model, and evaluate it."""

    set_seed(args.random_state)
    device = get_device(allow_cpu=args.allow_cpu)
    train_path, val_path, test_path = resolve_split_paths(args.data_dir)

    output_dir = args.output_dir
    best_model_dir = output_dir / "best_model"
    output_dir.mkdir(parents=True, exist_ok=True)
    best_model_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device}")
    print(f"Data directory: {args.data_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Model: {args.model_name}")

    train_df = load_split(train_path, max_rows=args.max_train_rows)
    val_df = load_split(val_path)
    test_df = load_split(test_path)
    validate_patient_level_splits(train_df, val_df, test_df)
    print("Patient leakage check: PASSED")

    print_class_balance("Train", train_df[TARGET_COLUMN])
    print_class_balance("Validation", val_df[TARGET_COLUMN])
    print_class_balance("Test", test_df[TARGET_COLUMN])

    model_source = resolve_model_source(args.model_name, output_dir)
    tokenizer = AutoTokenizer.from_pretrained(
        model_source,
        use_fast=True,
        local_files_only=Path(model_source).exists(),
    )
    model = load_model(model_source, enable_gradient_checkpointing=True).to(device)
    model, gpu_count = maybe_wrap_multi_gpu(model, device)

    train_loader = build_dataloader(
        dataframe=train_df,
        tokenizer=tokenizer,
        batch_size=args.train_batch_size,
        max_length=args.max_length,
        num_workers=args.num_workers,
        shuffle=True,
    )
    val_loader = build_dataloader(
        dataframe=val_df,
        tokenizer=tokenizer,
        batch_size=args.eval_batch_size,
        max_length=args.max_length,
        num_workers=args.num_workers,
        shuffle=False,
    )
    test_loader = build_dataloader(
        dataframe=test_df,
        tokenizer=tokenizer,
        batch_size=args.eval_batch_size,
        max_length=args.max_length,
        num_workers=args.num_workers,
        shuffle=False,
    )

    loss_fn = nn.BCEWithLogitsLoss(pos_weight=calculate_pos_weight(train_df[TARGET_COLUMN], device))
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    total_steps = compute_total_training_steps(
        train_loader=train_loader,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        epochs=args.epochs,
    )
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    best_val_auroc = -np.inf
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            loss_fn=loss_fn,
            scaler=scaler,
            device=device,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            max_grad_norm=args.max_grad_norm,
        )

        val_probability = predict_probabilities(model=model, data_loader=val_loader, device=device)
        val_metrics = evaluate_predictions(val_df[TARGET_COLUMN], val_probability, threshold=args.threshold)
        improved = val_metrics["auroc"] > best_val_auroc + args.min_delta

        if improved:
            best_val_auroc = val_metrics["auroc"]
            best_epoch = epoch
            epochs_without_improvement = 0
            unwrap_model(model).save_pretrained(best_model_dir, safe_serialization=True)
            tokenizer.save_pretrained(best_model_dir)
            print(f"Saved new best model at epoch {epoch} with validation AUROC={best_val_auroc:.4f}")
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
            f"Epoch {epoch}/{args.epochs} | "
            f"train_loss={train_loss:.4f} | "
            f"val_auroc={val_metrics['auroc']:.4f} | "
            f"val_auprc={val_metrics['auprc']:.4f} | "
            f"val_accuracy={val_metrics['accuracy']:.4f} | "
            f"val_f1={val_metrics['f1']:.4f} | "
            f"lr={current_lr:.2e}"
        )

        if args.early_stopping_patience > 0 and epochs_without_improvement >= args.early_stopping_patience:
            print(
                "Early stopping triggered: "
                f"no validation AUROC improvement for {epochs_without_improvement} consecutive epoch(s)."
            )
            break

    if best_epoch == 0:
        raise RuntimeError("Training completed without saving a best model.")

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    best_model = load_model(str(best_model_dir), enable_gradient_checkpointing=False).to(device)
    if device.type == "cuda" and gpu_count > 1:
        best_model = torch.nn.DataParallel(best_model)

    val_probability = predict_probabilities(model=best_model, data_loader=val_loader, device=device)
    test_probability = predict_probabilities(model=best_model, data_loader=test_loader, device=device)

    metrics = [
        {
            "model": "clinicalbert",
            "split": "validation",
            "best_epoch": best_epoch,
            **evaluate_predictions(val_df[TARGET_COLUMN], val_probability, threshold=args.threshold),
        },
        {
            "model": "clinicalbert",
            "split": "test",
            "best_epoch": best_epoch,
            **evaluate_predictions(test_df[TARGET_COLUMN], test_probability, threshold=args.threshold),
        },
    ]
    metrics_df = pd.DataFrame(metrics).sort_values(["model", "split"]).reset_index(drop=True)

    predictions_df = pd.concat(
        [
            build_predictions_dataframe(val_df, "validation", val_probability, threshold=args.threshold),
            build_predictions_dataframe(test_df, "test", test_probability, threshold=args.threshold),
        ],
        ignore_index=True,
    )

    predictions_df.to_csv(output_dir / "predictions.csv", index=False)
    metrics_df.to_csv(output_dir / "metrics.csv", index=False)
    save_training_history(history, output_dir / "training_history.json")

    print_metrics_table(metrics_df)
    print(f"\nBest epoch: {best_epoch}")
    print(f"Saved best model to: {best_model_dir}")
    print(f"Saved predictions to: {output_dir / 'predictions.csv'}")
    print(f"Saved metrics to: {output_dir / 'metrics.csv'}")
    print(f"Saved training history to: {output_dir / 'training_history.json'}")


def main() -> None:
    """CLI entry point."""

    train_and_evaluate(parse_args())


if __name__ == "__main__":
    main()
