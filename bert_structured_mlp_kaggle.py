"""Step 11: boosted multimodal fusion for 30-day readmission prediction.

This script upgrades the baseline ClinicalBERT + structured-feature fusion model with:
1. Cached Bio_ClinicalBERT text embeddings across multiple pooling strategies.
2. A stronger structured branch with LayerNorm, GELU, dropout, and residual blocks.
3. Gated multimodal fusion with interaction features.
4. Validation-driven selection of pooling, loss, scheduler, dropout, and weight decay.
5. Three-seed ensembling for final validation/test predictions.
6. Resume-safe seed training with best-checkpoint persistence.

Saved outputs in `--output-dir`:
    best_model_seed42.pt
    best_model_seed52.pt
    best_model_seed62.pt
    best_model.pt
    final_model.pt
    metrics.csv
    predictions.csv
    training_history.json
    config.json
    preprocessor.pkl
    feature_importance_proxy.csv
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import pickle
import random
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, Dataset, TensorDataset
from tqdm.auto import tqdm
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

TEXT_COLUMN = "cleaned_text"
TARGET_COLUMN = "readmission_label"
ID_COLUMNS = ["subject_id", "hadm_id"]
EXCLUDED_FEATURE_COLUMNS = set(ID_COLUMNS + [TEXT_COLUMN, TARGET_COLUMN])
MODEL_LABEL = "step11_boosted_ensemble"

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "step11_boosted"
DEFAULT_STEP10_MODEL_DIR = PROJECT_ROOT / "outputs" / "step10_clinicalbert" / "best_model"
LEGACY_STEP10_MODEL_DIR = PROJECT_ROOT / "outputs" / "models" / "clinicalbert_best_model"

SUPPORTED_POOLINGS = ("cls", "mean", "cls_mean", "last4_mean", "last4_cls_mean")
LAST4_POOLINGS = {"last4_mean", "last4_cls_mean"}
SUPPORTED_LOSSES = ("bce", "focal", "bce_ranking")
SUPPORTED_SCHEDULERS = ("one_cycle", "cosine_with_warmup")


class TextDataset(Dataset):
    """Dataset of raw discharge-note text for encoder embedding extraction."""

    def __init__(self, texts: pd.Series) -> None:
        self.texts = texts.fillna("").astype(str).tolist()

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> str:
        return self.texts[index]


class ResidualBlock(nn.Module):
    """Pre-norm residual feed-forward block."""

    def __init__(self, dim: int, dropout: float, expansion: int = 2) -> None:
        super().__init__()
        hidden_dim = max(dim * expansion, 64)
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        residual = features
        features = self.norm(features)
        features = self.fc1(features)
        features = self.activation(features)
        features = self.dropout(features)
        features = self.fc2(features)
        features = self.dropout(features)
        return residual + features


class ModalityProjector(nn.Module):
    """Project one modality into a shared representation with residual refinement."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float) -> None:
        super().__init__()
        self.input_projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.residual = ResidualBlock(hidden_dim, dropout=dropout)
        self.output_projection = nn.Sequential(
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        features = self.input_projection(features)
        features = self.residual(features)
        return self.output_projection(features)


class GatedFusionModel(nn.Module):
    """Dedicated text/structured encoders with gated residual fusion."""

    def __init__(
        self,
        text_input_dim: int,
        structured_input_dim: int,
        text_hidden_dim: int,
        structured_hidden_dim: int,
        fusion_dim: int,
        head_hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.text_encoder = ModalityProjector(text_input_dim, text_hidden_dim, fusion_dim, dropout)
        self.structured_encoder = ModalityProjector(structured_input_dim, structured_hidden_dim, fusion_dim, dropout)

        self.gate_network = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, fusion_dim),
            nn.Sigmoid(),
        )

        fusion_input_dim = fusion_dim * 3
        self.head_stem = nn.Sequential(
            nn.Linear(fusion_input_dim, head_hidden_dim),
            nn.LayerNorm(head_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head_residual_1 = ResidualBlock(head_hidden_dim, dropout=dropout)
        self.head_residual_2 = ResidualBlock(head_hidden_dim, dropout=dropout)
        self.output_head = nn.Linear(head_hidden_dim, 1)

    def forward(self, text_features: torch.Tensor, structured_features: torch.Tensor) -> torch.Tensor:
        text_repr = self.text_encoder(text_features)
        structured_repr = self.structured_encoder(structured_features)

        gate = self.gate_network(torch.cat([text_repr, structured_repr], dim=1))
        fused = gate * text_repr + (1.0 - gate) * structured_repr
        diff = torch.abs(text_repr - structured_repr)
        interaction = text_repr * structured_repr

        head_features = torch.cat([fused, diff, interaction], dim=1)
        head_features = self.head_stem(head_features)
        head_features = self.head_residual_1(head_features)
        head_features = self.head_residual_2(head_features)
        return self.output_head(head_features).squeeze(-1)


class BinaryFocalLoss(nn.Module):
    """Binary focal loss built on BCEWithLogitsLoss."""

    def __init__(self, gamma: float = 2.0, pos_weight: torch.Tensor | None = None) -> None:
        super().__init__()
        self.gamma = gamma
        self.register_buffer("pos_weight", pos_weight if pos_weight is not None else None)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            reduction="none",
            pos_weight=self.pos_weight,
        )
        probabilities = torch.sigmoid(logits)
        p_t = probabilities * targets + (1.0 - probabilities) * (1.0 - targets)
        focal_factor = torch.pow(1.0 - p_t, self.gamma)
        return (focal_factor * bce_loss).mean()


class BCEWithRankingLoss(nn.Module):
    """Hybrid of BCEWithLogitsLoss and pairwise AUROC-style ranking loss."""

    def __init__(
        self,
        pos_weight: torch.Tensor,
        ranking_weight: float = 0.15,
        pair_sample_size: int = 512,
    ) -> None:
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        self.ranking_weight = ranking_weight
        self.pair_sample_size = max(pair_sample_size, 1)

    def pairwise_ranking_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        positive_logits = logits[targets > 0.5]
        negative_logits = logits[targets <= 0.5]

        if positive_logits.numel() == 0 or negative_logits.numel() == 0:
            return logits.new_tensor(0.0)

        if positive_logits.numel() > self.pair_sample_size:
            index = torch.randperm(positive_logits.numel(), device=logits.device)[: self.pair_sample_size]
            positive_logits = positive_logits[index]
        if negative_logits.numel() > self.pair_sample_size:
            index = torch.randperm(negative_logits.numel(), device=logits.device)[: self.pair_sample_size]
            negative_logits = negative_logits[index]

        margin = positive_logits.unsqueeze(1) - negative_logits.unsqueeze(0)
        return F.softplus(-margin).mean()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        ranking_loss = self.pairwise_ranking_loss(logits, targets)
        return (1.0 - self.ranking_weight) * bce_loss + self.ranking_weight * ranking_loss


class ExponentialMovingAverage:
    """Lightweight EMA helper for model parameters."""

    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.shadow = {
            name: parameter.detach().clone()
            for name, parameter in model.state_dict().items()
            if torch.is_floating_point(parameter)
        }
        self.backup: dict[str, torch.Tensor] = {}

    def update(self, model: nn.Module) -> None:
        for name, parameter in model.state_dict().items():
            if name not in self.shadow:
                continue
            self.shadow[name].mul_(self.decay).add_(parameter.detach(), alpha=1.0 - self.decay)

    def apply_shadow(self, model: nn.Module) -> None:
        self.backup = {}
        state_dict = model.state_dict()
        for name, shadow_value in self.shadow.items():
            self.backup[name] = state_dict[name].detach().clone()
            state_dict[name].copy_(shadow_value)

    def restore(self, model: nn.Module) -> None:
        if not self.backup:
            return
        state_dict = model.state_dict()
        for name, backup_value in self.backup.items():
            state_dict[name].copy_(backup_value)
        self.backup = {}

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "shadow": {name: tensor.detach().cpu() for name, tensor in self.shadow.items()},
        }

    def load_state_dict(self, state_dict: dict[str, Any], device: torch.device) -> None:
        self.decay = float(state_dict["decay"])
        self.shadow = {
            name: tensor.to(device)
            for name, tensor in state_dict["shadow"].items()
        }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = argparse.ArgumentParser(description="Step 11: boosted ClinicalBERT + structured multimodal fusion.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Folder containing train.csv, val.csv, and test.csv.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Folder to save boosted Step 11 outputs.")
    parser.add_argument(
        "--bert-model-path",
        type=str,
        default=str(DEFAULT_STEP10_MODEL_DIR),
        help="Path to the Step 10 best model directory or a Hugging Face model name.",
    )

    parser.add_argument(
        "--pooling-candidates",
        type=str,
        default="cls,mean,cls_mean,last4_mean,last4_cls_mean",
        help="Comma-separated text pooling candidates for validation search.",
    )
    parser.add_argument(
        "--loss-candidates",
        type=str,
        default="bce,focal,bce_ranking",
        help="Comma-separated loss candidates for validation search.",
    )
    parser.add_argument(
        "--scheduler-candidates",
        type=str,
        default="one_cycle,cosine_with_warmup",
        help="Comma-separated scheduler candidates for validation search.",
    )
    parser.add_argument(
        "--dropout-candidates",
        type=str,
        default="0.1,0.2,0.3",
        help="Comma-separated dropout candidates for validation search.",
    )
    parser.add_argument(
        "--weight-decay-candidates",
        type=str,
        default="0.0001,0.0005",
        help="Comma-separated weight decay candidates for validation search.",
    )
    parser.add_argument("--seeds", type=str, default="42,52,62", help="Comma-separated training seeds for the final ensemble.")
    parser.add_argument("--search-seed", type=int, default=None, help="Seed used during config search. Defaults to the first final seed.")

    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--embedding-batch-size", type=int, default=48)
    parser.add_argument("--mlp-batch-size", type=int, default=2048)
    parser.add_argument("--num-workers", type=int, default=4, help="Workers for text embedding extraction.")
    parser.add_argument("--search-epochs", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--search-patience", type=int, default=3)
    parser.add_argument("--early-stopping-patience", type=int, default=6)
    parser.add_argument("--min-delta", type=float, default=1e-4)

    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--warmup-ratio", type=float, default=0.10)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--text-hidden-dim", type=int, default=768)
    parser.add_argument("--structured-hidden-dim", type=int, default=192)
    parser.add_argument("--fusion-dim", type=int, default=256)
    parser.add_argument("--head-hidden-dim", type=int, default=512)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--ranking-loss-weight", type=float, default=0.15)
    parser.add_argument("--ranking-sample-size", type=int, default=512)
    parser.add_argument("--threshold-grid-size", type=int, default=2001)

    parser.set_defaults(normalize_text_embeddings=True)
    parser.add_argument(
        "--normalize-text-embeddings",
        dest="normalize_text_embeddings",
        action="store_true",
        help="L2-normalize pooled text embeddings before fusion.",
    )
    parser.add_argument(
        "--disable-text-embedding-normalization",
        dest="normalize_text_embeddings",
        action="store_false",
        help="Disable L2 normalization of pooled text embeddings.",
    )

    parser.set_defaults(use_ema=True)
    parser.add_argument("--use-ema", dest="use_ema", action="store_true", help="Enable EMA during fusion training.")
    parser.add_argument("--disable-ema", dest="use_ema", action="store_false", help="Disable EMA during fusion training.")
    parser.add_argument("--ema-decay", type=float, default=0.999)

    parser.set_defaults(resume=True)
    parser.add_argument("--resume", dest="resume", action="store_true", help="Resume unfinished per-seed training if possible.")
    parser.add_argument("--disable-resume", dest="resume", action="store_false", help="Always restart per-seed training from scratch.")
    parser.add_argument("--force-search", action="store_true", help="Ignore saved config.json and rerun config search.")
    parser.add_argument("--force-retrain-seeds", action="store_true", help="Ignore saved best_model_seedXX.pt checkpoints and retrain final seeds.")
    parser.add_argument("--max-train-rows", type=int, default=None, help="Optional debugging cap for train rows.")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow CPU execution if CUDA is unavailable.")
    parser.add_argument("--disable-multi-gpu", action="store_true", help="Disable DataParallel even if multiple GPUs are visible.")
    parser.add_argument("--deterministic", action="store_true", help="Prefer deterministic kernels over maximum throughput.")
    return parser.parse_args()


def parse_csv_list(raw_value: str, *, cast: type, valid_values: tuple[str, ...] | None = None) -> list[Any]:
    """Parse a comma-separated CLI string into a list."""

    values = [item.strip() for item in str(raw_value).split(",") if item.strip()]
    if not values:
        raise ValueError(f"Expected at least one value, got: {raw_value!r}")

    if valid_values is not None:
        invalid_values = [value for value in values if value not in valid_values]
        if invalid_values:
            raise ValueError(f"Invalid values {invalid_values}; expected one of {list(valid_values)}")

    return [cast(value) for value in values]


def set_seed(seed: int, deterministic: bool) -> None:
    """Seed Python, NumPy, and PyTorch RNGs."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = not deterministic
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = not deterministic
            torch.backends.cudnn.benchmark = not deterministic
            torch.backends.cudnn.deterministic = deterministic

    if deterministic and hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(True, warn_only=True)
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")


def get_device(allow_cpu: bool) -> torch.device:
    """Return the training device."""

    if torch.cuda.is_available():
        return torch.device("cuda")
    if allow_cpu:
        return torch.device("cpu")
    raise RuntimeError("CUDA is not available. Use a GPU machine or pass --allow-cpu.")


def resolve_split_paths(data_dir: Path) -> tuple[Path, Path, Path]:
    """Resolve train/validation/test split paths."""

    train_path = data_dir / "train.csv"
    val_path = data_dir / "val.csv"
    test_path = data_dir / "test.csv"

    missing_paths = [str(path) for path in (train_path, val_path, test_path) if not path.exists()]
    if missing_paths:
        raise FileNotFoundError(f"Missing split file(s): {', '.join(missing_paths)}")

    return train_path, val_path, test_path


def validate_split(dataframe: pd.DataFrame, file_path: Path) -> None:
    """Validate split schema, target values, and cleaned note text."""

    required_columns = set(ID_COLUMNS + [TEXT_COLUMN, TARGET_COLUMN])
    missing_columns = sorted(required_columns - set(dataframe.columns))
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
    """Load one split file."""

    dataframe = pd.read_csv(file_path, nrows=max_rows, low_memory=False, memory_map=True)
    validate_split(dataframe, file_path)
    dataframe[TEXT_COLUMN] = dataframe[TEXT_COLUMN].fillna("").astype(str)
    dataframe[TARGET_COLUMN] = dataframe[TARGET_COLUMN].astype(int)
    return dataframe


def validate_patient_level_splits(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Ensure subject-level separation across train/validation/test splits."""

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
    """Print class balance for one split."""

    counts = labels.value_counts().sort_index()
    proportions = labels.value_counts(normalize=True).sort_index().mul(100.0)
    print(f"{split_name} class balance:")
    for label_value in counts.index.tolist():
        print(f"  label={label_value}: count={int(counts[label_value]):,} ({proportions[label_value]:.2f}%)")


def resolve_bert_source(bert_model_path: str) -> str:
    """Resolve the Step 10 best model directory or a user-provided alternative."""

    candidate = Path(bert_model_path)
    if candidate.exists():
        return str(candidate)

    if bert_model_path == str(DEFAULT_STEP10_MODEL_DIR) and LEGACY_STEP10_MODEL_DIR.exists():
        print(f"Step 10 model not found at {candidate}. Falling back to legacy path: {LEGACY_STEP10_MODEL_DIR}")
        return str(LEGACY_STEP10_MODEL_DIR)

    if "/" in bert_model_path and not candidate.exists():
        return bert_model_path

    raise FileNotFoundError(
        "Could not resolve the Step 10 best model directory. "
        f"Tried: {candidate} and fallback: {LEGACY_STEP10_MODEL_DIR}"
    )


def should_use_local_files_only(model_source: str) -> bool:
    """Return True when the model/tokenizer source is a local directory."""

    return Path(model_source).exists()


def load_tokenizer(model_source: str) -> AutoTokenizer:
    """Load the tokenizer from a local or remote model source."""

    return AutoTokenizer.from_pretrained(
        model_source,
        use_fast=True,
        local_files_only=should_use_local_files_only(model_source),
    )


def extract_encoder_from_sequence_classifier(model_source: str) -> nn.Module:
    """Load the Step 10 classifier and reuse only its BERT encoder."""

    classifier = AutoModelForSequenceClassification.from_pretrained(
        model_source,
        use_safetensors=True,
        local_files_only=should_use_local_files_only(model_source),
    )
    encoder = classifier.bert
    del classifier
    return encoder


def load_bert_encoder(model_source: str) -> nn.Module:
    """Load a BERT encoder from the Step 10 best checkpoint or model ID."""

    if should_use_local_files_only(model_source):
        return extract_encoder_from_sequence_classifier(model_source)

    return AutoModel.from_pretrained(
        model_source,
        use_safetensors=True,
        local_files_only=should_use_local_files_only(model_source),
    )


def maybe_wrap_multi_gpu(model: nn.Module, device: torch.device, disable_multi_gpu: bool) -> tuple[nn.Module, int]:
    """Wrap a model with DataParallel when multiple GPUs are available."""

    gpu_count = torch.cuda.device_count() if device.type == "cuda" else 0
    if device.type == "cuda" and gpu_count > 1 and not disable_multi_gpu:
        return torch.nn.DataParallel(model), gpu_count
    return model, max(gpu_count, 1 if device.type == "cuda" else 0)


def unwrap_model(model: nn.Module) -> nn.Module:
    """Return the underlying model if wrapped by DataParallel."""

    return model.module if isinstance(model, torch.nn.DataParallel) else model


def get_autocast_context(device: torch.device):
    """Use mixed precision on CUDA when available."""

    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def build_grad_scaler(device: torch.device):
    """Build a GradScaler across supported PyTorch versions."""

    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        if device.type == "cuda":
            return torch.amp.GradScaler("cuda", enabled=True)
    return torch.cuda.amp.GradScaler(enabled=device.type == "cuda")


def make_text_collate_fn(tokenizer: AutoTokenizer, max_length: int):
    """Create a collate function for note tokenization."""

    def collate_fn(texts: list[str]) -> dict[str, torch.Tensor]:
        return tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )

    return collate_fn


def masked_mean_pooling(hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Compute attention-mask-aware mean pooling."""

    mask = attention_mask.unsqueeze(-1).type_as(hidden_state)
    summed = (hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1.0)
    return summed / counts


def get_text_embedding_dim(pooling: str, hidden_size: int = 768) -> int:
    """Return the dimensionality of a pooled text embedding."""

    if pooling in {"cls", "mean", "last4_mean"}:
        return hidden_size
    if pooling in {"cls_mean", "last4_cls_mean"}:
        return hidden_size * 2
    raise ValueError(f"Unsupported text pooling strategy: {pooling}")


def pool_text_embedding(
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
    pooling: str,
    hidden_states: tuple[torch.Tensor, ...] | None = None,
) -> torch.Tensor:
    """Pool token-level encoder outputs into one embedding vector per note."""

    if pooling == "cls":
        return last_hidden_state[:, 0, :]

    if pooling == "mean":
        return masked_mean_pooling(last_hidden_state, attention_mask)

    if pooling == "cls_mean":
        cls_embedding = last_hidden_state[:, 0, :]
        mean_embedding = masked_mean_pooling(last_hidden_state, attention_mask)
        return torch.cat([cls_embedding, mean_embedding], dim=1)

    if hidden_states is None:
        raise ValueError(f"Pooling strategy '{pooling}' requires hidden states, but they were not returned.")

    last_four_average = torch.stack(hidden_states[-4:], dim=0).mean(dim=0)
    if pooling == "last4_mean":
        return masked_mean_pooling(last_four_average, attention_mask)

    if pooling == "last4_cls_mean":
        cls_embedding = last_four_average[:, 0, :]
        mean_embedding = masked_mean_pooling(last_four_average, attention_mask)
        return torch.cat([cls_embedding, mean_embedding], dim=1)

    raise ValueError(f"Unsupported text pooling strategy: {pooling}")


def get_embedding_cache_path(cache_dir: Path, split_name: str, pooling: str) -> Path:
    """Return the disk cache path for one split/pooling embedding matrix."""

    return cache_dir / f"{split_name}__{pooling}.npy"


def has_valid_embedding_cache(file_path: Path, expected_rows: int, expected_dim: int) -> bool:
    """Check whether a cached embedding matrix looks usable."""

    if not file_path.exists():
        return False
    try:
        array = np.load(file_path, mmap_mode="r")
        return array.shape == (expected_rows, expected_dim)
    except Exception:
        return False


@torch.inference_mode()
def extract_and_cache_text_embeddings(
    texts: pd.Series,
    tokenizer: AutoTokenizer,
    encoder: nn.Module,
    device: torch.device,
    batch_size: int,
    max_length: int,
    num_workers: int,
    split_name: str,
    poolings: list[str],
    normalize_embeddings: bool,
    cache_dir: Path,
) -> dict[str, Path]:
    """Extract and disk-cache pooled embeddings for one split and multiple pooling strategies."""

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_paths: dict[str, Path] = {}
    missing_poolings: list[str] = []

    for pooling in poolings:
        cache_path = get_embedding_cache_path(cache_dir, split_name, pooling)
        cache_paths[pooling] = cache_path
        if not has_valid_embedding_cache(cache_path, len(texts), get_text_embedding_dim(pooling)):
            missing_poolings.append(pooling)

    if not missing_poolings:
        print(f"Using cached text embeddings for split='{split_name}' and poolings={poolings}")
        return cache_paths

    dataloader = DataLoader(
        TextDataset(texts),
        batch_size=batch_size,
        shuffle=False,
        num_workers=max(num_workers, 0),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        collate_fn=make_text_collate_fn(tokenizer, max_length),
    )

    need_hidden_states = any(pooling in LAST4_POOLINGS for pooling in missing_poolings)
    memmaps = {
        pooling: np.lib.format.open_memmap(
            cache_paths[pooling],
            mode="w+",
            dtype=np.float32,
            shape=(len(texts), get_text_embedding_dim(pooling)),
        )
        for pooling in missing_poolings
    }

    offset = 0
    for batch in tqdm(dataloader, desc=f"Extracting text embeddings ({split_name})", leave=False):
        batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
        with get_autocast_context(device):
            outputs = encoder(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                output_hidden_states=need_hidden_states,
                return_dict=True,
            )

        current_batch_size = batch["input_ids"].size(0)
        for pooling in missing_poolings:
            pooled = pool_text_embedding(
                last_hidden_state=outputs.last_hidden_state,
                attention_mask=batch["attention_mask"],
                pooling=pooling,
                hidden_states=outputs.hidden_states if pooling in LAST4_POOLINGS else None,
            )
            pooled = pooled.float()
            if normalize_embeddings:
                pooled = F.normalize(pooled, p=2, dim=1)
            memmaps[pooling][offset : offset + current_batch_size] = pooled.detach().cpu().numpy().astype(np.float32)

        offset += current_batch_size

    for pooling, memmap in memmaps.items():
        memmap.flush()
        del memmap
        print(f"Saved cached text embeddings: {cache_paths[pooling]}")

    return cache_paths


def load_cached_embeddings(cache_path: Path) -> np.ndarray:
    """Load cached text embeddings from disk."""

    embedding_array = np.load(cache_path, mmap_mode="r")
    dense_array = np.asarray(embedding_array, dtype=np.float32)
    if not dense_array.flags["C_CONTIGUOUS"] or not dense_array.flags["WRITEABLE"]:
        dense_array = np.array(dense_array, dtype=np.float32, copy=True)
    return dense_array


def get_structured_feature_columns(dataframe: pd.DataFrame) -> list[str]:
    """Return all structured features excluding IDs, text, and label."""

    feature_columns = [column for column in dataframe.columns if column not in EXCLUDED_FEATURE_COLUMNS]
    if not feature_columns:
        raise ValueError("No structured feature columns found.")
    return feature_columns


def infer_structured_column_types(
    dataframe: pd.DataFrame,
    feature_columns: list[str],
) -> tuple[list[str], list[str]]:
    """Infer numeric and categorical feature columns from the train split."""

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


def build_structured_preprocessor(
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> ColumnTransformer:
    """Build train-only structured preprocessing."""

    transformers: list[tuple[str, Pipeline, list[str]]] = []

    if numeric_columns:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_columns,
            )
        )

    if categorical_columns:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("one_hot", make_one_hot_encoder()),
                    ]
                ),
                categorical_columns,
            )
        )

    return ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=False)


def preprocess_structured_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, ColumnTransformer, list[str], list[str], list[str]]:
    """Fit train-only structured preprocessing and transform all splits."""

    feature_columns = get_structured_feature_columns(train_df)
    numeric_columns, categorical_columns = infer_structured_column_types(train_df, feature_columns)
    preprocessor = build_structured_preprocessor(numeric_columns, categorical_columns)

    train_features = preprocessor.fit_transform(train_df[feature_columns]).astype(np.float32)
    val_features = preprocessor.transform(val_df[feature_columns]).astype(np.float32)
    test_features = preprocessor.transform(test_df[feature_columns]).astype(np.float32)

    return (
        train_features,
        val_features,
        test_features,
        preprocessor,
        feature_columns,
        numeric_columns,
        categorical_columns,
    )


def build_fusion_dataloader(
    text_features: np.ndarray,
    structured_features: np.ndarray,
    labels: pd.Series,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    """Build an in-memory dataloader for the fusion model."""

    dataset = TensorDataset(
        torch.from_numpy(np.asarray(text_features, dtype=np.float32)),
        torch.from_numpy(np.asarray(structured_features, dtype=np.float32)),
        torch.from_numpy(labels.astype(np.float32).to_numpy()),
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def calculate_pos_weight(labels: pd.Series, device: torch.device) -> torch.Tensor:
    """Compute negative/positive label ratio for positive-class weighting."""

    counts = labels.value_counts()
    negative_count = float(counts.get(0, 0))
    positive_count = float(counts.get(1, 0))
    if positive_count == 0:
        raise ValueError("Training split contains no positive labels.")
    return torch.tensor([negative_count / positive_count], dtype=torch.float32, device=device)


def build_loss_function(
    loss_name: str,
    pos_weight: torch.Tensor,
    args: argparse.Namespace,
) -> nn.Module:
    """Build the requested training loss."""

    if loss_name == "bce":
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    if loss_name == "focal":
        return BinaryFocalLoss(gamma=args.focal_gamma, pos_weight=pos_weight)
    if loss_name == "bce_ranking":
        return BCEWithRankingLoss(
            pos_weight=pos_weight,
            ranking_weight=args.ranking_loss_weight,
            pair_sample_size=args.ranking_sample_size,
        )
    raise ValueError(f"Unsupported loss_name: {loss_name}")


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_name: str,
    total_steps: int,
    steps_per_epoch: int,
    max_lr: float,
    warmup_ratio: float,
    min_lr: float,
) -> tuple[torch.optim.lr_scheduler.LRScheduler | None, str]:
    """Build a batch-stepped scheduler."""

    if total_steps <= 1:
        return None, "none"

    if scheduler_name == "one_cycle":
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=max_lr,
            total_steps=total_steps,
            pct_start=max(min(warmup_ratio, 0.5), 0.01),
            anneal_strategy="cos",
            div_factor=25.0,
            final_div_factor=max(max_lr / max(min_lr, 1e-9), 100.0),
        )
        return scheduler, "batch"

    if scheduler_name == "cosine_with_warmup":
        warmup_steps = int(total_steps * warmup_ratio)

        def lr_lambda(step: int) -> float:
            if warmup_steps > 0 and step < warmup_steps:
                return float(step + 1) / float(max(warmup_steps, 1))
            progress_numerator = step - warmup_steps
            progress_denominator = max(total_steps - warmup_steps, 1)
            progress = min(max(progress_numerator / progress_denominator, 0.0), 1.0)
            cosine_multiplier = 0.5 * (1.0 + math.cos(math.pi * progress))
            return max(cosine_multiplier, min_lr / max(max_lr, 1e-12))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
        return scheduler, "batch"

    raise ValueError(f"Unsupported scheduler_name: {scheduler_name}")


def get_current_lr(optimizer: torch.optim.Optimizer) -> float:
    """Return the current learning rate from the first parameter group."""

    return float(optimizer.param_groups[0]["lr"])


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    schedule_mode: str,
    scaler: Any,
    device: torch.device,
    max_grad_norm: float,
    ema: ExponentialMovingAverage | None = None,
) -> float:
    """Train the fusion model for one epoch."""

    model.train()
    total_loss = 0.0
    total_examples = 0

    for text_features, structured_features, labels in tqdm(dataloader, desc="Training fusion model", leave=False):
        text_features = text_features.to(device, non_blocking=True)
        structured_features = structured_features.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with get_autocast_context(device):
            logits = model(text_features, structured_features)
            loss = loss_fn(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        clip_grad_norm_(model.parameters(), max_grad_norm)
        scaler.step(optimizer)
        scaler.update()

        if scheduler is not None and schedule_mode == "batch":
            scheduler.step()

        if ema is not None:
            ema.update(unwrap_model(model))

        batch_size = labels.size(0)
        total_loss += loss.detach().item() * batch_size
        total_examples += batch_size

    return total_loss / max(total_examples, 1)


@contextmanager
def maybe_use_ema_weights(model: nn.Module, ema: ExponentialMovingAverage | None):
    """Temporarily swap model weights with EMA weights for evaluation/checkpointing."""

    base_model = unwrap_model(model)
    if ema is None:
        yield
        return

    ema.apply_shadow(base_model)
    try:
        yield
    finally:
        ema.restore(base_model)


@torch.inference_mode()
def predict_probabilities(model: nn.Module, dataloader: DataLoader, device: torch.device) -> np.ndarray:
    """Predict positive-class probabilities for one split."""

    model.eval()
    probabilities: list[np.ndarray] = []

    for text_features, structured_features, _ in tqdm(dataloader, desc="Predicting fusion model", leave=False):
        text_features = text_features.to(device, non_blocking=True)
        structured_features = structured_features.to(device, non_blocking=True)
        with get_autocast_context(device):
            logits = model(text_features, structured_features)
        probabilities.append(torch.sigmoid(logits).detach().float().cpu().numpy().astype(np.float32))

    return np.concatenate(probabilities, axis=0)


def evaluate_predictions(y_true: pd.Series, y_probability: np.ndarray, threshold: float) -> dict[str, float]:
    """Evaluate probabilities at a given decision threshold."""

    y_true_array = y_true.astype(int).to_numpy()
    y_probability_array = np.asarray(y_probability, dtype=np.float32)
    y_prediction = (y_probability_array >= threshold).astype(int)

    return {
        "auroc": float(roc_auc_score(y_true_array, y_probability_array)),
        "auprc": float(average_precision_score(y_true_array, y_probability_array)),
        "accuracy": float(accuracy_score(y_true_array, y_prediction)),
        "f1": float(f1_score(y_true_array, y_prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true_array, y_prediction)),
    }


def build_threshold_grid(probabilities: np.ndarray, grid_size: int) -> np.ndarray:
    """Build a threshold grid from validation probabilities."""

    probabilities = np.asarray(probabilities, dtype=np.float32)
    if probabilities.size == 0:
        return np.asarray([0.5], dtype=np.float32)

    unique_probabilities = np.unique(probabilities)
    if unique_probabilities.size <= grid_size:
        threshold_grid = unique_probabilities
    else:
        quantiles = np.linspace(0.0, 1.0, num=grid_size, endpoint=True)
        threshold_grid = np.unique(np.quantile(unique_probabilities, quantiles))

    threshold_grid = np.clip(threshold_grid.astype(np.float32), 0.0, 1.0)
    threshold_grid = np.unique(np.concatenate([threshold_grid, np.asarray([0.5], dtype=np.float32)]))
    return threshold_grid


def search_best_thresholds(
    y_true: pd.Series,
    y_probability: np.ndarray,
    fallback_threshold: float,
    grid_size: int,
) -> dict[str, float]:
    """Find validation thresholds maximizing F1 and balanced accuracy."""

    y_true_array = y_true.astype(int).to_numpy()
    y_probability_array = np.asarray(y_probability, dtype=np.float32)
    thresholds = build_threshold_grid(y_probability_array, grid_size=grid_size)

    best_f1_threshold = float(fallback_threshold)
    best_balanced_threshold = float(fallback_threshold)
    best_f1 = -np.inf
    best_balanced_accuracy = -np.inf

    for threshold in thresholds.tolist():
        predictions = (y_probability_array >= threshold).astype(int)
        current_f1 = float(f1_score(y_true_array, predictions))
        current_balanced_accuracy = float(balanced_accuracy_score(y_true_array, predictions))

        if current_f1 > best_f1:
            best_f1 = current_f1
            best_f1_threshold = float(threshold)
        if current_balanced_accuracy > best_balanced_accuracy:
            best_balanced_accuracy = current_balanced_accuracy
            best_balanced_threshold = float(threshold)

    return {
        "f1_threshold": best_f1_threshold,
        "f1_score": float(best_f1),
        "balanced_accuracy_threshold": best_balanced_threshold,
        "balanced_accuracy_score": float(best_balanced_accuracy),
    }


def build_prediction_frame(
    dataframe: pd.DataFrame,
    split_name: str,
    ensemble_probability: np.ndarray,
    per_seed_probabilities: dict[int, np.ndarray],
    thresholds: dict[str, float],
) -> pd.DataFrame:
    """Create a traceable predictions dataframe with ensemble and per-seed probabilities."""

    prediction_frame = dataframe[ID_COLUMNS + [TARGET_COLUMN]].copy()
    prediction_frame.insert(0, "model", MODEL_LABEL)
    prediction_frame.insert(1, "split", split_name)

    for seed in sorted(per_seed_probabilities):
        prediction_frame[f"probability_seed{seed}"] = np.asarray(per_seed_probabilities[seed], dtype=np.float32)

    prediction_frame["readmission_probability"] = np.asarray(ensemble_probability, dtype=np.float32)
    prediction_frame["threshold_f1"] = float(thresholds["f1_threshold"])
    prediction_frame["prediction_f1"] = (prediction_frame["readmission_probability"] >= thresholds["f1_threshold"]).astype(int)
    prediction_frame["threshold_balanced_accuracy"] = float(thresholds["balanced_accuracy_threshold"])
    prediction_frame["prediction_balanced_accuracy"] = (
        prediction_frame["readmission_probability"] >= thresholds["balanced_accuracy_threshold"]
    ).astype(int)
    return prediction_frame


def build_metric_rows(
    model_name: str,
    split_name: str,
    y_true: pd.Series,
    y_probability: np.ndarray,
    thresholds: dict[str, float],
    best_epoch: int | None,
    selected_config: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build metrics rows for F1-optimized and balanced-accuracy-optimized thresholds."""

    metric_rows = []
    threshold_map = {
        "f1": float(thresholds["f1_threshold"]),
        "balanced_accuracy": float(thresholds["balanced_accuracy_threshold"]),
    }

    for threshold_strategy, threshold_value in threshold_map.items():
        metrics = evaluate_predictions(y_true, y_probability, threshold=threshold_value)
        metric_rows.append(
            {
                "model": model_name,
                "split": split_name,
                "threshold_strategy": threshold_strategy,
                "threshold": threshold_value,
                "best_epoch": None if best_epoch is None else int(best_epoch),
                "text_pooling": selected_config["text_pooling"],
                "loss_name": selected_config["loss_name"],
                "scheduler_name": selected_config["scheduler_name"],
                "dropout": float(selected_config["dropout"]),
                "weight_decay": float(selected_config["weight_decay"]),
                **metrics,
            }
        )

    return metric_rows


def get_feature_names_from_preprocessor(preprocessor: ColumnTransformer) -> list[str]:
    """Return transformed structured feature names."""

    if hasattr(preprocessor, "get_feature_names_out"):
        return list(preprocessor.get_feature_names_out())

    feature_names: list[str] = []
    for name, _, columns in preprocessor.transformers_:
        if name == "remainder":
            continue
        feature_names.extend(list(columns))
    return feature_names


def compute_feature_importance_proxy(
    checkpoints: list[dict[str, Any]],
    transformed_feature_names: list[str],
) -> pd.DataFrame:
    """Approximate structured feature importance from the first structured projection layer."""

    proxy_vectors: list[np.ndarray] = []
    for checkpoint in checkpoints:
        weight_tensor = checkpoint["model_state_dict"].get("structured_encoder.input_projection.0.weight")
        if weight_tensor is None:
            continue
        proxy_vectors.append(weight_tensor.abs().mean(dim=0).cpu().numpy().astype(np.float32))

    if not proxy_vectors:
        return pd.DataFrame(columns=["rank", "feature", "proxy_score_mean", "proxy_score_std"])

    proxy_matrix = np.vstack(proxy_vectors)
    mean_scores = proxy_matrix.mean(axis=0)
    std_scores = proxy_matrix.std(axis=0)
    importance_df = pd.DataFrame(
        {
            "feature": transformed_feature_names,
            "proxy_score_mean": mean_scores,
            "proxy_score_std": std_scores,
        }
    )
    importance_df = importance_df.sort_values("proxy_score_mean", ascending=False).reset_index(drop=True)
    importance_df.insert(0, "rank", np.arange(1, len(importance_df) + 1))
    return importance_df


def save_json(data: Any, file_path: Path) -> None:
    """Save JSON with stable formatting."""

    with file_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def save_preprocessor_bundle(
    preprocessor: ColumnTransformer,
    feature_columns: list[str],
    numeric_columns: list[str],
    categorical_columns: list[str],
    selected_config: dict[str, Any],
    file_path: Path,
) -> None:
    """Save structured preprocessing and selected fusion metadata."""

    bundle = {
        "preprocessor": preprocessor,
        "feature_columns": feature_columns,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "selected_config": selected_config,
    }
    with file_path.open("wb") as file:
        pickle.dump(bundle, file)


def save_checkpoint(checkpoint: dict[str, Any], file_path: Path) -> None:
    """Save a torch checkpoint."""

    torch.save(checkpoint, file_path)


def load_checkpoint(file_path: Path, device: torch.device | str = "cpu") -> dict[str, Any]:
    """Load a torch checkpoint across PyTorch versions."""

    try:
        return torch.load(file_path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(file_path, map_location=device)


def get_run_signature(run_config: dict[str, Any]) -> str:
    """Create a stable signature for resume safety."""

    return json.dumps(run_config, sort_keys=True)


def make_model(run_config: dict[str, Any], text_input_dim: int, structured_input_dim: int) -> GatedFusionModel:
    """Create the fusion model from a config dictionary."""

    return GatedFusionModel(
        text_input_dim=text_input_dim,
        structured_input_dim=structured_input_dim,
        text_hidden_dim=int(run_config["text_hidden_dim"]),
        structured_hidden_dim=int(run_config["structured_hidden_dim"]),
        fusion_dim=int(run_config["fusion_dim"]),
        head_hidden_dim=int(run_config["head_hidden_dim"]),
        dropout=float(run_config["dropout"]),
    )


def build_checkpoint_payload(
    model: nn.Module,
    run_config: dict[str, Any],
    best_epoch: int,
    best_train_loss: float,
    best_val_metrics: dict[str, float],
    thresholds: dict[str, float],
    feature_columns: list[str],
    bert_source: str,
    seed: int,
) -> dict[str, Any]:
    """Create a CPU checkpoint payload."""

    base_model = unwrap_model(model)
    return {
        "seed": int(seed),
        "run_config": copy.deepcopy(run_config),
        "model_state_dict": {name: tensor.detach().cpu() for name, tensor in base_model.state_dict().items()},
        "best_epoch": int(best_epoch),
        "best_train_loss": float(best_train_loss),
        "best_val_metrics": {key: float(value) for key, value in best_val_metrics.items()},
        "thresholds": {key: float(value) for key, value in thresholds.items()},
        "feature_columns": feature_columns,
        "bert_source": bert_source,
    }


def clone_best_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Clone a model state dict onto CPU for in-memory best-state tracking."""

    return {name: tensor.detach().cpu().clone() for name, tensor in unwrap_model(model).state_dict().items()}


def select_better_result(
    current_best: dict[str, Any] | None,
    candidate_result: dict[str, Any],
) -> dict[str, Any]:
    """Select the better search result using AUROC, then AUPRC, then lower dropout."""

    if current_best is None:
        return candidate_result

    best_metrics = current_best["best_val_metrics"]
    candidate_metrics = candidate_result["best_val_metrics"]

    current_key = (
        candidate_metrics["auroc"],
        candidate_metrics["auprc"],
        -float(candidate_result["run_config"]["dropout"]),
    )
    best_key = (
        best_metrics["auroc"],
        best_metrics["auprc"],
        -float(current_best["run_config"]["dropout"]),
    )
    if current_key > best_key:
        return candidate_result
    return current_best


def run_validation_experiment(
    run_name: str,
    run_config: dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
    train_text_features: np.ndarray,
    val_text_features: np.ndarray,
    train_structured_features: np.ndarray,
    val_structured_features: np.ndarray,
    train_labels: pd.Series,
    val_labels: pd.Series,
) -> dict[str, Any]:
    """Train one validation-only fusion run used during config search."""

    set_seed(int(run_config["seed"]), deterministic=args.deterministic)

    train_loader = build_fusion_dataloader(
        text_features=train_text_features,
        structured_features=train_structured_features,
        labels=train_labels,
        batch_size=args.mlp_batch_size,
        shuffle=True,
    )
    val_loader = build_fusion_dataloader(
        text_features=val_text_features,
        structured_features=val_structured_features,
        labels=val_labels,
        batch_size=args.mlp_batch_size,
        shuffle=False,
    )

    model = make_model(
        run_config=run_config,
        text_input_dim=train_text_features.shape[1],
        structured_input_dim=train_structured_features.shape[1],
    ).to(device)
    model, _ = maybe_wrap_multi_gpu(model, device, args.disable_multi_gpu)

    pos_weight = calculate_pos_weight(train_labels, device)
    loss_fn = build_loss_function(run_config["loss_name"], pos_weight, args)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(run_config["learning_rate"]),
        weight_decay=float(run_config["weight_decay"]),
    )
    total_steps = max(len(train_loader) * max(int(run_config["epochs"]), 1), 1)
    scheduler, schedule_mode = build_scheduler(
        optimizer=optimizer,
        scheduler_name=run_config["scheduler_name"],
        total_steps=total_steps,
        steps_per_epoch=len(train_loader),
        max_lr=float(run_config["learning_rate"]),
        warmup_ratio=float(run_config["warmup_ratio"]),
        min_lr=float(run_config["min_lr"]),
    )
    scaler = build_grad_scaler(device)
    ema = ExponentialMovingAverage(unwrap_model(model), decay=args.ema_decay) if args.use_ema else None

    best_val_auroc = -np.inf
    best_epoch = 0
    best_state_dict: dict[str, torch.Tensor] | None = None
    best_thresholds: dict[str, float] | None = None
    best_val_metrics: dict[str, float] | None = None
    best_train_loss = np.nan
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, int(run_config["epochs"]) + 1):
        current_lr = get_current_lr(optimizer)
        train_loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            scheduler=scheduler,
            schedule_mode=schedule_mode,
            scaler=scaler,
            device=device,
            max_grad_norm=args.max_grad_norm,
            ema=ema,
        )

        with maybe_use_ema_weights(model, ema):
            val_probability = predict_probabilities(model, val_loader, device)
            thresholds = search_best_thresholds(
                val_labels,
                val_probability,
                fallback_threshold=0.5,
                grid_size=args.threshold_grid_size,
            )
            val_metrics = evaluate_predictions(
                val_labels,
                val_probability,
                threshold=float(thresholds["f1_threshold"]),
            )
            improved = val_metrics["auroc"] > best_val_auroc + args.min_delta
            if improved:
                best_val_auroc = val_metrics["auroc"]
                best_epoch = epoch
                best_train_loss = float(train_loss)
                best_thresholds = copy.deepcopy(thresholds)
                best_val_metrics = copy.deepcopy(val_metrics)
                best_state_dict = clone_best_state_dict(model)
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "learning_rate": float(current_lr),
                "val_auroc": float(val_metrics["auroc"]),
                "val_auprc": float(val_metrics["auprc"]),
                "val_accuracy": float(val_metrics["accuracy"]),
                "val_f1": float(val_metrics["f1"]),
                "val_balanced_accuracy": float(val_metrics["balanced_accuracy"]),
                "threshold_f1": float(thresholds["f1_threshold"]),
                "threshold_balanced_accuracy": float(thresholds["balanced_accuracy_threshold"]),
                "best_val_auroc": float(best_val_auroc),
                "improved": bool(improved),
            }
        )

        print(
            f"[search:{run_name}] epoch {epoch}/{run_config['epochs']} | "
            f"train_loss={train_loss:.4f} | val_auroc={val_metrics['auroc']:.4f} | "
            f"val_auprc={val_metrics['auprc']:.4f} | val_f1={val_metrics['f1']:.4f} | lr={current_lr:.2e}"
        )

        if epochs_without_improvement >= int(run_config["patience"]):
            print(f"[search:{run_name}] early stopping after {epoch} epochs")
            break

    if best_state_dict is None or best_thresholds is None or best_val_metrics is None:
        raise RuntimeError(f"Validation experiment '{run_name}' ended without a best checkpoint.")

    return {
        "run_name": run_name,
        "run_config": copy.deepcopy(run_config),
        "best_epoch": int(best_epoch),
        "best_train_loss": float(best_train_loss),
        "best_val_metrics": best_val_metrics,
        "thresholds": best_thresholds,
        "history": history,
        "best_state_dict": best_state_dict,
    }


def train_final_seed(
    seed: int,
    run_config: dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
    bert_source: str,
    feature_columns: list[str],
    train_text_features: np.ndarray,
    val_text_features: np.ndarray,
    test_text_features: np.ndarray,
    train_structured_features: np.ndarray,
    val_structured_features: np.ndarray,
    test_structured_features: np.ndarray,
    train_labels: pd.Series,
    val_labels: pd.Series,
    test_labels: pd.Series,
    output_dir: Path,
) -> dict[str, Any]:
    """Train one final seed with resume support and save the best checkpoint."""

    best_model_path = output_dir / f"best_model_seed{seed}.pt"
    final_model_path = output_dir / f"final_model_seed{seed}.pt"
    resume_state_path = output_dir / f"resume_state_seed{seed}.pt"

    set_seed(seed, deterministic=args.deterministic)

    if best_model_path.exists() and not args.force_retrain_seeds:
        print(f"Reusing existing best checkpoint for seed {seed}: {best_model_path}")
        best_checkpoint = load_checkpoint(best_model_path, device="cpu")
        return evaluate_saved_seed_checkpoint(
            checkpoint=best_checkpoint,
            seed=seed,
            run_config=run_config,
            device=device,
            args=args,
            train_text_features=train_text_features,
            val_text_features=val_text_features,
            test_text_features=test_text_features,
            train_structured_features=train_structured_features,
            val_structured_features=val_structured_features,
            test_structured_features=test_structured_features,
            train_labels=train_labels,
            val_labels=val_labels,
            test_labels=test_labels,
            best_model_path=best_model_path,
            final_model_path=final_model_path if final_model_path.exists() else None,
        )

    train_loader = build_fusion_dataloader(
        text_features=train_text_features,
        structured_features=train_structured_features,
        labels=train_labels,
        batch_size=args.mlp_batch_size,
        shuffle=True,
    )
    val_loader = build_fusion_dataloader(
        text_features=val_text_features,
        structured_features=val_structured_features,
        labels=val_labels,
        batch_size=args.mlp_batch_size,
        shuffle=False,
    )
    test_loader = build_fusion_dataloader(
        text_features=test_text_features,
        structured_features=test_structured_features,
        labels=test_labels,
        batch_size=args.mlp_batch_size,
        shuffle=False,
    )

    model = make_model(
        run_config=run_config,
        text_input_dim=train_text_features.shape[1],
        structured_input_dim=train_structured_features.shape[1],
    ).to(device)
    model, gpu_count = maybe_wrap_multi_gpu(model, device, args.disable_multi_gpu)

    pos_weight = calculate_pos_weight(train_labels, device)
    loss_fn = build_loss_function(run_config["loss_name"], pos_weight, args)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(run_config["learning_rate"]),
        weight_decay=float(run_config["weight_decay"]),
    )
    total_steps = max(len(train_loader) * max(int(run_config["epochs"]), 1), 1)
    scheduler, schedule_mode = build_scheduler(
        optimizer=optimizer,
        scheduler_name=run_config["scheduler_name"],
        total_steps=total_steps,
        steps_per_epoch=len(train_loader),
        max_lr=float(run_config["learning_rate"]),
        warmup_ratio=float(run_config["warmup_ratio"]),
        min_lr=float(run_config["min_lr"]),
    )
    scaler = build_grad_scaler(device)
    ema = ExponentialMovingAverage(unwrap_model(model), decay=args.ema_decay) if args.use_ema else None

    run_signature = get_run_signature(run_config)
    start_epoch = 1
    best_val_auroc = -np.inf
    best_epoch = 0
    best_train_loss = np.nan
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []

    if args.resume and resume_state_path.exists():
        resume_state = load_checkpoint(resume_state_path, device=device)
        if resume_state.get("run_signature") == run_signature:
            print(f"Resuming seed {seed} from {resume_state_path}")
            unwrap_model(model).load_state_dict(resume_state["model_state_dict"])
            optimizer.load_state_dict(resume_state["optimizer_state_dict"])
            if scheduler is not None and resume_state.get("scheduler_state_dict") is not None:
                scheduler.load_state_dict(resume_state["scheduler_state_dict"])
            if resume_state.get("scaler_state_dict") is not None:
                scaler.load_state_dict(resume_state["scaler_state_dict"])
            if ema is not None and resume_state.get("ema_state_dict") is not None:
                ema.load_state_dict(resume_state["ema_state_dict"], device=device)
            start_epoch = int(resume_state["epoch"]) + 1
            best_val_auroc = float(resume_state["best_val_auroc"])
            best_epoch = int(resume_state["best_epoch"])
            best_train_loss = float(resume_state["best_train_loss"])
            epochs_without_improvement = int(resume_state["epochs_without_improvement"])
            history = list(resume_state["history"])
        else:
            print(f"Ignoring resume state for seed {seed} because the run config changed.")

    for epoch in range(start_epoch, int(run_config["epochs"]) + 1):
        current_lr = get_current_lr(optimizer)
        train_loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            scheduler=scheduler,
            schedule_mode=schedule_mode,
            scaler=scaler,
            device=device,
            max_grad_norm=args.max_grad_norm,
            ema=ema,
        )

        with maybe_use_ema_weights(model, ema):
            val_probability = predict_probabilities(model, val_loader, device)
            thresholds = search_best_thresholds(
                val_labels,
                val_probability,
                fallback_threshold=0.5,
                grid_size=args.threshold_grid_size,
            )
            val_metrics = evaluate_predictions(
                val_labels,
                val_probability,
                threshold=float(thresholds["f1_threshold"]),
            )
            improved = val_metrics["auroc"] > best_val_auroc + args.min_delta
            if improved:
                best_val_auroc = val_metrics["auroc"]
                best_epoch = epoch
                best_train_loss = float(train_loss)
                checkpoint = build_checkpoint_payload(
                    model=model,
                    run_config=run_config,
                    best_epoch=epoch,
                    best_train_loss=train_loss,
                    best_val_metrics=val_metrics,
                    thresholds=thresholds,
                    feature_columns=feature_columns,
                    bert_source=bert_source,
                    seed=seed,
                )
                save_checkpoint(checkpoint, best_model_path)
                epochs_without_improvement = 0
                print(f"Saved new best model for seed {seed} at epoch {epoch} with val AUROC={best_val_auroc:.4f}")
            else:
                epochs_without_improvement += 1

        next_lr = get_current_lr(optimizer)
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "val_auroc": float(val_metrics["auroc"]),
                "val_auprc": float(val_metrics["auprc"]),
                "val_accuracy": float(val_metrics["accuracy"]),
                "val_f1": float(val_metrics["f1"]),
                "val_balanced_accuracy": float(val_metrics["balanced_accuracy"]),
                "threshold_f1": float(thresholds["f1_threshold"]),
                "threshold_balanced_accuracy": float(thresholds["balanced_accuracy_threshold"]),
                "learning_rate": float(current_lr),
                "next_learning_rate": float(next_lr),
                "best_val_auroc": float(best_val_auroc),
                "improved": bool(improved),
                "epochs_without_improvement": int(epochs_without_improvement),
            }
        )

        resume_payload = {
            "epoch": int(epoch),
            "run_signature": run_signature,
            "model_state_dict": clone_best_state_dict(model),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": None if scheduler is None else scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "ema_state_dict": None if ema is None else ema.state_dict(),
            "best_val_auroc": float(best_val_auroc),
            "best_epoch": int(best_epoch),
            "best_train_loss": float(best_train_loss if not math.isnan(best_train_loss) else train_loss),
            "epochs_without_improvement": int(epochs_without_improvement),
            "history": history,
        }
        save_checkpoint(resume_payload, resume_state_path)

        print(
            f"[seed {seed}] epoch {epoch}/{run_config['epochs']} | "
            f"train_loss={train_loss:.4f} | val_auroc={val_metrics['auroc']:.4f} | "
            f"val_auprc={val_metrics['auprc']:.4f} | val_f1={val_metrics['f1']:.4f} | "
            f"val_bal_acc={val_metrics['balanced_accuracy']:.4f} | lr={current_lr:.2e}->{next_lr:.2e}"
        )

        if epochs_without_improvement >= int(run_config["patience"]):
            print(f"Early stopping seed {seed}: no AUROC improvement for {epochs_without_improvement} epoch(s).")
            break

    with maybe_use_ema_weights(model, ema):
        final_val_probability = predict_probabilities(model, val_loader, device)
        final_thresholds = search_best_thresholds(
            val_labels,
            final_val_probability,
            fallback_threshold=0.5,
            grid_size=args.threshold_grid_size,
        )
        final_val_metrics = evaluate_predictions(
            val_labels,
            final_val_probability,
            threshold=float(final_thresholds["f1_threshold"]),
        )
        final_checkpoint = build_checkpoint_payload(
            model=model,
            run_config=run_config,
            best_epoch=max(best_epoch, 1),
            best_train_loss=float(best_train_loss if not math.isnan(best_train_loss) else history[-1]["train_loss"]),
            best_val_metrics=final_val_metrics,
            thresholds=final_thresholds,
            feature_columns=feature_columns,
            bert_source=bert_source,
            seed=seed,
        )
        save_checkpoint(final_checkpoint, final_model_path)

    best_checkpoint = load_checkpoint(best_model_path, device="cpu")
    result = evaluate_saved_seed_checkpoint(
        checkpoint=best_checkpoint,
        seed=seed,
        run_config=run_config,
        device=device,
        args=args,
        train_text_features=train_text_features,
        val_text_features=val_text_features,
        test_text_features=test_text_features,
        train_structured_features=train_structured_features,
        val_structured_features=val_structured_features,
        test_structured_features=test_structured_features,
        train_labels=train_labels,
        val_labels=val_labels,
        test_labels=test_labels,
        best_model_path=best_model_path,
        final_model_path=final_model_path,
    )
    result["history"] = history
    return result


def evaluate_saved_seed_checkpoint(
    checkpoint: dict[str, Any],
    seed: int,
    run_config: dict[str, Any],
    device: torch.device,
    args: argparse.Namespace,
    train_text_features: np.ndarray,
    val_text_features: np.ndarray,
    test_text_features: np.ndarray,
    train_structured_features: np.ndarray,
    val_structured_features: np.ndarray,
    test_structured_features: np.ndarray,
    train_labels: pd.Series,
    val_labels: pd.Series,
    test_labels: pd.Series,
    best_model_path: Path,
    final_model_path: Path | None,
) -> dict[str, Any]:
    """Load a saved best seed checkpoint and compute validation/test probabilities."""

    val_loader = build_fusion_dataloader(
        text_features=val_text_features,
        structured_features=val_structured_features,
        labels=val_labels,
        batch_size=args.mlp_batch_size,
        shuffle=False,
    )
    test_loader = build_fusion_dataloader(
        text_features=test_text_features,
        structured_features=test_structured_features,
        labels=test_labels,
        batch_size=args.mlp_batch_size,
        shuffle=False,
    )

    model = make_model(
        run_config=checkpoint["run_config"],
        text_input_dim=train_text_features.shape[1],
        structured_input_dim=train_structured_features.shape[1],
    ).to(device)
    model, gpu_count = maybe_wrap_multi_gpu(model, device, args.disable_multi_gpu)
    unwrap_model(model).load_state_dict(checkpoint["model_state_dict"])

    val_probability = predict_probabilities(model, val_loader, device)
    test_probability = predict_probabilities(model, test_loader, device)
    thresholds = search_best_thresholds(
        val_labels,
        val_probability,
        fallback_threshold=0.5,
        grid_size=args.threshold_grid_size,
    )
    val_metrics_rows = build_metric_rows(
        model_name=f"seed_{seed}",
        split_name="validation",
        y_true=val_labels,
        y_probability=val_probability,
        thresholds=thresholds,
        best_epoch=int(checkpoint["best_epoch"]),
        selected_config=run_config,
    )
    test_metrics_rows = build_metric_rows(
        model_name=f"seed_{seed}",
        split_name="test",
        y_true=test_labels,
        y_probability=test_probability,
        thresholds=thresholds,
        best_epoch=int(checkpoint["best_epoch"]),
        selected_config=run_config,
    )

    return {
        "seed": int(seed),
        "best_model_path": str(best_model_path),
        "final_model_path": None if final_model_path is None else str(final_model_path),
        "best_epoch": int(checkpoint["best_epoch"]),
        "thresholds": thresholds,
        "val_probability": val_probability,
        "test_probability": test_probability,
        "metrics_rows": val_metrics_rows + test_metrics_rows,
        "checkpoint": checkpoint,
        "gpu_count": int(gpu_count),
    }


def run_config_search(
    args: argparse.Namespace,
    device: torch.device,
    train_labels: pd.Series,
    val_labels: pd.Series,
    train_structured_features: np.ndarray,
    val_structured_features: np.ndarray,
    embedding_cache_paths: dict[str, dict[str, Path]],
    search_seed: int,
    search_results_path: Path,
) -> dict[str, Any]:
    """Run staged validation-driven search over pooling, loss, scheduler, and regularization."""

    pooling_candidates = parse_csv_list(args.pooling_candidates, cast=str, valid_values=SUPPORTED_POOLINGS)
    loss_candidates = parse_csv_list(args.loss_candidates, cast=str, valid_values=SUPPORTED_LOSSES)
    scheduler_candidates = parse_csv_list(args.scheduler_candidates, cast=str, valid_values=SUPPORTED_SCHEDULERS)
    dropout_candidates = parse_csv_list(args.dropout_candidates, cast=float)
    weight_decay_candidates = parse_csv_list(args.weight_decay_candidates, cast=float)

    base_run_config = {
        "seed": int(search_seed),
        "epochs": int(args.search_epochs),
        "patience": int(args.search_patience),
        "learning_rate": float(args.learning_rate),
        "warmup_ratio": float(args.warmup_ratio),
        "min_lr": float(args.min_lr),
        "text_hidden_dim": int(args.text_hidden_dim),
        "structured_hidden_dim": int(args.structured_hidden_dim),
        "fusion_dim": int(args.fusion_dim),
        "head_hidden_dim": int(args.head_hidden_dim),
        "dropout": 0.2,
        "weight_decay": 1e-4,
        "loss_name": "bce_ranking",
        "scheduler_name": scheduler_candidates[0],
        "text_pooling": pooling_candidates[0],
    }

    search_history: dict[str, Any] = {
        "pooling_stage": [],
        "loss_stage": [],
        "scheduler_stage": [],
        "regularization_stage": [],
    }

    print("\nSearching text pooling candidates...")
    best_pooling_result: dict[str, Any] | None = None
    for pooling in pooling_candidates:
        run_config = {**base_run_config, "text_pooling": pooling}
        result = run_validation_experiment(
            run_name=f"pooling={pooling}",
            run_config=run_config,
            args=args,
            device=device,
            train_text_features=load_cached_embeddings(embedding_cache_paths["train"][pooling]),
            val_text_features=load_cached_embeddings(embedding_cache_paths["validation"][pooling]),
            train_structured_features=train_structured_features,
            val_structured_features=val_structured_features,
            train_labels=train_labels,
            val_labels=val_labels,
        )
        search_history["pooling_stage"].append(
            {
                "candidate": pooling,
                "best_epoch": result["best_epoch"],
                "best_val_metrics": result["best_val_metrics"],
            }
        )
        best_pooling_result = select_better_result(best_pooling_result, result)
        save_json(search_history, search_results_path)

    assert best_pooling_result is not None
    selected_pooling = str(best_pooling_result["run_config"]["text_pooling"])
    print(f"Selected text pooling: {selected_pooling}")

    print("\nSearching loss candidates...")
    best_loss_result: dict[str, Any] | None = None
    for loss_name in loss_candidates:
        run_config = {
            **base_run_config,
            "text_pooling": selected_pooling,
            "loss_name": loss_name,
        }
        result = run_validation_experiment(
            run_name=f"loss={loss_name}",
            run_config=run_config,
            args=args,
            device=device,
            train_text_features=load_cached_embeddings(embedding_cache_paths["train"][selected_pooling]),
            val_text_features=load_cached_embeddings(embedding_cache_paths["validation"][selected_pooling]),
            train_structured_features=train_structured_features,
            val_structured_features=val_structured_features,
            train_labels=train_labels,
            val_labels=val_labels,
        )
        search_history["loss_stage"].append(
            {
                "candidate": loss_name,
                "best_epoch": result["best_epoch"],
                "best_val_metrics": result["best_val_metrics"],
            }
        )
        best_loss_result = select_better_result(best_loss_result, result)
        save_json(search_history, search_results_path)

    assert best_loss_result is not None
    selected_loss = str(best_loss_result["run_config"]["loss_name"])
    print(f"Selected loss: {selected_loss}")

    print("\nSearching scheduler candidates...")
    best_scheduler_result: dict[str, Any] | None = None
    for scheduler_name in scheduler_candidates:
        run_config = {
            **base_run_config,
            "text_pooling": selected_pooling,
            "loss_name": selected_loss,
            "scheduler_name": scheduler_name,
        }
        result = run_validation_experiment(
            run_name=f"scheduler={scheduler_name}",
            run_config=run_config,
            args=args,
            device=device,
            train_text_features=load_cached_embeddings(embedding_cache_paths["train"][selected_pooling]),
            val_text_features=load_cached_embeddings(embedding_cache_paths["validation"][selected_pooling]),
            train_structured_features=train_structured_features,
            val_structured_features=val_structured_features,
            train_labels=train_labels,
            val_labels=val_labels,
        )
        search_history["scheduler_stage"].append(
            {
                "candidate": scheduler_name,
                "best_epoch": result["best_epoch"],
                "best_val_metrics": result["best_val_metrics"],
            }
        )
        best_scheduler_result = select_better_result(best_scheduler_result, result)
        save_json(search_history, search_results_path)

    assert best_scheduler_result is not None
    selected_scheduler = str(best_scheduler_result["run_config"]["scheduler_name"])
    print(f"Selected scheduler: {selected_scheduler}")

    print("\nSearching dropout / weight decay candidates...")
    best_regularization_result: dict[str, Any] | None = None
    for dropout_value, weight_decay_value in itertools.product(dropout_candidates, weight_decay_candidates):
        run_config = {
            **base_run_config,
            "text_pooling": selected_pooling,
            "loss_name": selected_loss,
            "scheduler_name": selected_scheduler,
            "dropout": float(dropout_value),
            "weight_decay": float(weight_decay_value),
        }
        result = run_validation_experiment(
            run_name=f"dropout={dropout_value}_wd={weight_decay_value}",
            run_config=run_config,
            args=args,
            device=device,
            train_text_features=load_cached_embeddings(embedding_cache_paths["train"][selected_pooling]),
            val_text_features=load_cached_embeddings(embedding_cache_paths["validation"][selected_pooling]),
            train_structured_features=train_structured_features,
            val_structured_features=val_structured_features,
            train_labels=train_labels,
            val_labels=val_labels,
        )
        search_history["regularization_stage"].append(
            {
                "candidate": {
                    "dropout": float(dropout_value),
                    "weight_decay": float(weight_decay_value),
                },
                "best_epoch": result["best_epoch"],
                "best_val_metrics": result["best_val_metrics"],
            }
        )
        best_regularization_result = select_better_result(best_regularization_result, result)
        save_json(search_history, search_results_path)

    assert best_regularization_result is not None
    selected_config = {
        **best_regularization_result["run_config"],
        "epochs": int(args.epochs),
        "patience": int(args.early_stopping_patience),
        "seed": int(search_seed),
    }

    search_summary = {
        "selected_config": selected_config,
        "selected_pooling": selected_pooling,
        "selected_loss": selected_loss,
        "selected_scheduler": selected_scheduler,
        "search_history": search_history,
        "best_search_metrics": best_regularization_result["best_val_metrics"],
    }
    save_json(search_summary, search_results_path)
    return search_summary


def print_metrics(metrics_df: pd.DataFrame) -> None:
    """Print a compact metrics table."""

    display_columns = [
        "model",
        "split",
        "threshold_strategy",
        "auroc",
        "auprc",
        "accuracy",
        "f1",
        "balanced_accuracy",
        "best_epoch",
        "threshold",
    ]
    print("\nBoosted fusion metrics:")
    print(metrics_df[display_columns].to_string(index=False, float_format=lambda value: f"{value:.4f}"))


def run_boosted_step11(args: argparse.Namespace) -> None:
    """Run the full boosted Step 11 multimodal pipeline."""

    seeds = parse_csv_list(args.seeds, cast=int)
    search_seed = int(args.search_seed if args.search_seed is not None else seeds[0])

    set_seed(search_seed, deterministic=args.deterministic)
    device = get_device(allow_cpu=args.allow_cpu)
    train_path, val_path, test_path = resolve_split_paths(args.data_dir)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_path = args.output_dir / "config.json"
    metrics_path = args.output_dir / "metrics.csv"
    predictions_path = args.output_dir / "predictions.csv"
    training_history_path = args.output_dir / "training_history.json"
    preprocessor_path = args.output_dir / "preprocessor.pkl"
    feature_importance_path = args.output_dir / "feature_importance_proxy.csv"
    search_results_path = args.output_dir / "search_results.json"
    best_model_alias_path = args.output_dir / "best_model.pt"
    final_model_alias_path = args.output_dir / "final_model.pt"
    embedding_cache_dir = args.output_dir / "embedding_cache"

    bert_source = resolve_bert_source(args.bert_model_path)

    print(f"Device: {device}")
    print(f"Data directory: {args.data_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"BERT source: {bert_source}")
    print(f"Requested final seeds: {seeds}")
    print(f"Search seed: {search_seed}")

    train_df = load_split(train_path, max_rows=args.max_train_rows)
    val_df = load_split(val_path)
    test_df = load_split(test_path)
    validate_patient_level_splits(train_df, val_df, test_df)
    print("Patient leakage check: PASSED")

    print_class_balance("Train", train_df[TARGET_COLUMN])
    print_class_balance("Validation", val_df[TARGET_COLUMN])
    print_class_balance("Test", test_df[TARGET_COLUMN])

    tokenizer = load_tokenizer(bert_source)
    encoder = load_bert_encoder(bert_source).to(device)
    encoder.eval()
    encoder, encoder_gpu_count = maybe_wrap_multi_gpu(encoder, device, args.disable_multi_gpu)
    if device.type == "cuda":
        if encoder_gpu_count > 1 and not args.disable_multi_gpu:
            print(f"Using {encoder_gpu_count} GPUs for Bio_ClinicalBERT embedding extraction")
        else:
            print(f"Using {max(encoder_gpu_count, 1)} GPU for Bio_ClinicalBERT embedding extraction")

    pooling_candidates = parse_csv_list(args.pooling_candidates, cast=str, valid_values=SUPPORTED_POOLINGS)
    embedding_cache_paths = {
        "train": extract_and_cache_text_embeddings(
            texts=train_df[TEXT_COLUMN],
            tokenizer=tokenizer,
            encoder=encoder,
            device=device,
            batch_size=args.embedding_batch_size,
            max_length=args.max_length,
            num_workers=args.num_workers,
            split_name="train",
            poolings=pooling_candidates,
            normalize_embeddings=args.normalize_text_embeddings,
            cache_dir=embedding_cache_dir,
        ),
        "validation": extract_and_cache_text_embeddings(
            texts=val_df[TEXT_COLUMN],
            tokenizer=tokenizer,
            encoder=encoder,
            device=device,
            batch_size=args.embedding_batch_size,
            max_length=args.max_length,
            num_workers=args.num_workers,
            split_name="validation",
            poolings=pooling_candidates,
            normalize_embeddings=args.normalize_text_embeddings,
            cache_dir=embedding_cache_dir,
        ),
        "test": extract_and_cache_text_embeddings(
            texts=test_df[TEXT_COLUMN],
            tokenizer=tokenizer,
            encoder=encoder,
            device=device,
            batch_size=args.embedding_batch_size,
            max_length=args.max_length,
            num_workers=args.num_workers,
            split_name="test",
            poolings=pooling_candidates,
            normalize_embeddings=args.normalize_text_embeddings,
            cache_dir=embedding_cache_dir,
        ),
    }

    del encoder
    del tokenizer
    if device.type == "cuda":
        torch.cuda.empty_cache()

    structured_train_df = train_df.drop(columns=[TEXT_COLUMN]).copy()
    structured_val_df = val_df.drop(columns=[TEXT_COLUMN]).copy()
    structured_test_df = test_df.drop(columns=[TEXT_COLUMN]).copy()
    (
        train_structured_features,
        val_structured_features,
        test_structured_features,
        preprocessor,
        feature_columns,
        numeric_columns,
        categorical_columns,
    ) = preprocess_structured_features(structured_train_df, structured_val_df, structured_test_df)

    if config_path.exists() and not args.force_search:
        config_data = json.loads(config_path.read_text(encoding="utf-8"))
        selected_config = config_data["selected_config"]
        search_history = config_data["search_history"]
        print(f"Using saved selected config from {config_path}")
    else:
        search_output = run_config_search(
            args=args,
            device=device,
            train_labels=structured_train_df[TARGET_COLUMN],
            val_labels=structured_val_df[TARGET_COLUMN],
            train_structured_features=train_structured_features,
            val_structured_features=val_structured_features,
            embedding_cache_paths=embedding_cache_paths,
            search_seed=search_seed,
            search_results_path=search_results_path,
        )
        selected_config = search_output["selected_config"]
        search_history = search_output["search_history"]
        config_payload = {
            "selected_config": selected_config,
            "search_history": search_history,
            "search_seed": search_seed,
            "final_seeds": seeds,
            "pooling_candidates": pooling_candidates,
            "loss_candidates": parse_csv_list(args.loss_candidates, cast=str, valid_values=SUPPORTED_LOSSES),
            "scheduler_candidates": parse_csv_list(args.scheduler_candidates, cast=str, valid_values=SUPPORTED_SCHEDULERS),
            "dropout_candidates": parse_csv_list(args.dropout_candidates, cast=float),
            "weight_decay_candidates": parse_csv_list(args.weight_decay_candidates, cast=float),
            "normalize_text_embeddings": bool(args.normalize_text_embeddings),
            "bert_source": bert_source,
        }
        save_json(config_payload, config_path)

    selected_pooling = str(selected_config["text_pooling"])
    print(f"\nSelected final config:")
    print(json.dumps(selected_config, indent=2))

    train_text_features = load_cached_embeddings(embedding_cache_paths["train"][selected_pooling])
    val_text_features = load_cached_embeddings(embedding_cache_paths["validation"][selected_pooling])
    test_text_features = load_cached_embeddings(embedding_cache_paths["test"][selected_pooling])

    final_seed_results: list[dict[str, Any]] = []
    final_histories: dict[str, Any] = {
        "search_history": search_history,
        "selected_config": selected_config,
        "seeds": {},
    }

    for seed in seeds:
        seed_run_config = {**selected_config, "seed": int(seed)}
        seed_result = train_final_seed(
            seed=int(seed),
            run_config=seed_run_config,
            args=args,
            device=device,
            bert_source=bert_source,
            feature_columns=feature_columns,
            train_text_features=train_text_features,
            val_text_features=val_text_features,
            test_text_features=test_text_features,
            train_structured_features=train_structured_features,
            val_structured_features=val_structured_features,
            test_structured_features=test_structured_features,
            train_labels=structured_train_df[TARGET_COLUMN],
            val_labels=structured_val_df[TARGET_COLUMN],
            test_labels=structured_test_df[TARGET_COLUMN],
            output_dir=args.output_dir,
        )
        final_seed_results.append(seed_result)
        final_histories["seeds"][str(seed)] = seed_result.get("history", [])
        save_json(final_histories, training_history_path)

    val_probabilities_by_seed = {result["seed"]: result["val_probability"] for result in final_seed_results}
    test_probabilities_by_seed = {result["seed"]: result["test_probability"] for result in final_seed_results}
    ensemble_val_probability = np.mean(np.vstack(list(val_probabilities_by_seed.values())), axis=0).astype(np.float32)
    ensemble_test_probability = np.mean(np.vstack(list(test_probabilities_by_seed.values())), axis=0).astype(np.float32)

    ensemble_thresholds = search_best_thresholds(
        structured_val_df[TARGET_COLUMN],
        ensemble_val_probability,
        fallback_threshold=0.5,
        grid_size=args.threshold_grid_size,
    )

    metrics_rows: list[dict[str, Any]] = []
    for seed_result in final_seed_results:
        metrics_rows.extend(seed_result["metrics_rows"])

    metrics_rows.extend(
        build_metric_rows(
            model_name=MODEL_LABEL,
            split_name="validation",
            y_true=structured_val_df[TARGET_COLUMN],
            y_probability=ensemble_val_probability,
            thresholds=ensemble_thresholds,
            best_epoch=None,
            selected_config=selected_config,
        )
    )
    metrics_rows.extend(
        build_metric_rows(
            model_name=MODEL_LABEL,
            split_name="test",
            y_true=structured_test_df[TARGET_COLUMN],
            y_probability=ensemble_test_probability,
            thresholds=ensemble_thresholds,
            best_epoch=None,
            selected_config=selected_config,
        )
    )

    metrics_df = pd.DataFrame(metrics_rows).sort_values(
        ["model", "split", "threshold_strategy"]
    ).reset_index(drop=True)
    metrics_df.to_csv(metrics_path, index=False)

    predictions_df = pd.concat(
        [
            build_prediction_frame(
                dataframe=val_df,
                split_name="validation",
                ensemble_probability=ensemble_val_probability,
                per_seed_probabilities=val_probabilities_by_seed,
                thresholds=ensemble_thresholds,
            ),
            build_prediction_frame(
                dataframe=test_df,
                split_name="test",
                ensemble_probability=ensemble_test_probability,
                per_seed_probabilities=test_probabilities_by_seed,
                thresholds=ensemble_thresholds,
            ),
        ],
        ignore_index=True,
    )
    predictions_df.to_csv(predictions_path, index=False)

    best_seed_result = max(
        final_seed_results,
        key=lambda result: next(
            row["auroc"]
            for row in result["metrics_rows"]
            if row["split"] == "validation" and row["threshold_strategy"] == "f1"
        ),
    )
    best_seed_checkpoint = load_checkpoint(Path(best_seed_result["best_model_path"]), device="cpu")
    save_checkpoint(best_seed_checkpoint, best_model_alias_path)

    final_model_payload = {
        "model": MODEL_LABEL,
        "selected_config": selected_config,
        "ensemble_thresholds": ensemble_thresholds,
        "seeds": seeds,
        "best_seed": int(best_seed_result["seed"]),
        "best_model_paths": {result["seed"]: result["best_model_path"] for result in final_seed_results},
        "final_model_paths": {result["seed"]: result["final_model_path"] for result in final_seed_results},
    }
    save_checkpoint(final_model_payload, final_model_alias_path)

    save_preprocessor_bundle(
        preprocessor=preprocessor,
        feature_columns=feature_columns,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        selected_config=selected_config,
        file_path=preprocessor_path,
    )

    transformed_feature_names = get_feature_names_from_preprocessor(preprocessor)
    feature_importance_df = compute_feature_importance_proxy(
        checkpoints=[result["checkpoint"] for result in final_seed_results],
        transformed_feature_names=transformed_feature_names,
    )
    feature_importance_df.to_csv(feature_importance_path, index=False)

    config_payload = {
        "selected_config": selected_config,
        "ensemble_thresholds": ensemble_thresholds,
        "search_history": search_history,
        "search_seed": search_seed,
        "final_seeds": seeds,
        "best_seed": int(best_seed_result["seed"]),
        "bert_source": bert_source,
        "normalize_text_embeddings": bool(args.normalize_text_embeddings),
    }
    save_json(config_payload, config_path)
    save_json(final_histories, training_history_path)

    print_metrics(metrics_df)
    print(f"\nSelected pooling: {selected_pooling}")
    print(f"Best single seed: {best_seed_result['seed']}")
    print(f"Saved metrics to: {metrics_path}")
    print(f"Saved predictions to: {predictions_path}")
    print(f"Saved config to: {config_path}")
    print(f"Saved training history to: {training_history_path}")
    print(f"Saved preprocessor to: {preprocessor_path}")
    print(f"Saved feature importance proxy to: {feature_importance_path}")


def main() -> None:
    """CLI entry point."""

    run_boosted_step11(parse_args())


if __name__ == "__main__":
    main()
