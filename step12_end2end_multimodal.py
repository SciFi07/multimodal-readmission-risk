"""Step 12: end-to-end ClinicalBERT + structured multimodal readmission model.

This script keeps the Step 11 data contract unchanged:
    * data/train.csv, data/val.csv, data/test.csv
    * patient-level split validation
    * cleaned_text as the only text input
    * existing structured columns only, fit with train-only preprocessing

The model improves the Step 11 embedding-cache baseline by fine-tuning the
local Step 10 ClinicalBERT jointly with a stronger structured branch and two
fusion paths: tabular-to-token cross-attention plus a gated fallback.

Saved outputs in --output-dir:
    best_model.pt
    metrics.csv
    predictions.csv
    training_history.json
    config.json
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import random
from contextlib import nullcontext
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
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer

TEXT_COLUMN = "cleaned_text"
TARGET_COLUMN = "readmission_label"
ID_COLUMNS = ["subject_id", "hadm_id"]
EXCLUDED_FEATURE_COLUMNS = set(ID_COLUMNS + [TEXT_COLUMN, TARGET_COLUMN])

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "step12_end2end"
DEFAULT_BERT_MODEL_DIR = PROJECT_ROOT / "outputs" / "step10_clinicalbert" / "best_model"
LEGACY_BERT_MODEL_DIR = PROJECT_ROOT / "outputs" / "models" / "clinicalbert_best_model"

MODEL_LABEL = "step12_end2end_clinicalbert_structured"
SUPPORTED_FUSIONS = ("cross_attention", "gated")
SUPPORTED_LOSSES = ("bce", "focal")


class MultimodalReadmissionDataset(Dataset):
    """Dataset storing raw text, preprocessed structured tensors, and labels."""

    def __init__(self, dataframe: pd.DataFrame, structured_features: np.ndarray) -> None:
        if len(dataframe) != len(structured_features):
            raise ValueError("Dataframe and structured feature matrix have different row counts.")
        self.texts = dataframe[TEXT_COLUMN].fillna("").astype(str).tolist()
        self.labels = dataframe[TARGET_COLUMN].astype(np.float32).to_numpy()
        self.structured_features = np.asarray(structured_features, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {
            "text": self.texts[index],
            "structured_features": self.structured_features[index],
            "label": self.labels[index],
        }


class MultimodalBatchCollator:
    """Tokenize note text with dynamic padding and stack tabular tensors."""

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
        encoded["structured_features"] = torch.tensor(
            np.stack([item["structured_features"] for item in batch]),
            dtype=torch.float32,
        )
        encoded["labels"] = torch.tensor([item["label"] for item in batch], dtype=torch.float32)
        return encoded


class ResidualBlock(nn.Module):
    """Pre-norm feed-forward residual block."""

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


class StructuredBranch(nn.Module):
    """28 structured inputs -> residual-refined 128-d embedding."""

    def __init__(self, input_dim: int, embedding_dim: int, dropout: float) -> None:
        super().__init__()
        self.input_projection = nn.Sequential(
            nn.Linear(input_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.residual = ResidualBlock(embedding_dim, dropout=dropout)

    def forward(self, structured_features: torch.Tensor) -> torch.Tensor:
        features = self.input_projection(structured_features)
        return self.residual(features)


class PredictionHead(nn.Module):
    """MLP head over concatenated fused multimodal representations."""

    def __init__(self, input_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.residual = ResidualBlock(hidden_dim, dropout=dropout)
        self.output = nn.Linear(hidden_dim, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        features = self.stem(features)
        features = self.residual(features)
        return self.output(features).squeeze(-1)


class EndToEndClinicalBertFusion(nn.Module):
    """ClinicalBERT token encoder plus structured branch and multimodal fusion."""

    def __init__(
        self,
        bert_model_path: str,
        structured_input_dim: int,
        fusion_mode: str,
        structured_embedding_dim: int,
        fusion_dim: int,
        head_hidden_dim: int,
        dropout: float,
        cross_attention_heads: int,
        gradient_checkpointing: bool,
    ) -> None:
        super().__init__()
        if fusion_mode not in SUPPORTED_FUSIONS:
            raise ValueError(f"Unsupported fusion_mode={fusion_mode!r}; expected one of {SUPPORTED_FUSIONS}")

        self.fusion_mode = fusion_mode
        self.bert = AutoModel.from_pretrained(
            bert_model_path,
            use_safetensors=True,
            local_files_only=Path(bert_model_path).exists(),
        )
        if gradient_checkpointing and hasattr(self.bert, "gradient_checkpointing_enable"):
            self.bert.gradient_checkpointing_enable()
            if hasattr(self.bert, "enable_input_require_grads"):
                self.bert.enable_input_require_grads()

        hidden_size = int(self.bert.config.hidden_size)
        if fusion_dim % cross_attention_heads != 0:
            raise ValueError("fusion_dim must be divisible by cross_attention_heads.")

        self.structured_branch = StructuredBranch(
            input_dim=structured_input_dim,
            embedding_dim=structured_embedding_dim,
            dropout=dropout,
        )
        if structured_embedding_dim != fusion_dim:
            self.structured_to_fusion = nn.Sequential(
                nn.Linear(structured_embedding_dim, fusion_dim),
                nn.LayerNorm(fusion_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
        else:
            self.structured_to_fusion = nn.Identity()

        self.text_pool_projection = nn.Sequential(
            nn.Linear(hidden_size, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.text_token_projection = nn.Sequential(
            nn.Linear(hidden_size, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=fusion_dim,
            num_heads=cross_attention_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.cross_norm = nn.LayerNorm(fusion_dim)
        self.cross_residual = ResidualBlock(fusion_dim, dropout=dropout)

        self.gate_network = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, fusion_dim),
            nn.Sigmoid(),
        )
        self.head = PredictionHead(input_dim=fusion_dim * 4, hidden_dim=head_hidden_dim, dropout=dropout)

    @staticmethod
    def masked_mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)
        summed = (last_hidden_state * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1.0)
        return summed / counts

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None,
        structured_features: torch.Tensor,
    ) -> torch.Tensor:
        bert_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "return_dict": True,
        }
        if token_type_ids is not None:
            bert_kwargs["token_type_ids"] = token_type_ids
        outputs = self.bert(**bert_kwargs)

        token_hidden = outputs.last_hidden_state
        pooled_text = self.masked_mean_pool(token_hidden, attention_mask)
        text_repr = self.text_pool_projection(pooled_text)
        structured_repr = self.structured_to_fusion(self.structured_branch(structured_features))

        gate = self.gate_network(torch.cat([structured_repr, text_repr], dim=1))
        gated_fused = gate * text_repr + (1.0 - gate) * structured_repr

        if self.fusion_mode == "cross_attention":
            token_repr = self.text_token_projection(token_hidden)
            key_padding_mask = attention_mask.eq(0)
            attended_text, _ = self.cross_attention(
                query=structured_repr.unsqueeze(1),
                key=token_repr,
                value=token_repr,
                key_padding_mask=key_padding_mask,
                need_weights=False,
            )
            cross_fused = self.cross_norm(structured_repr + attended_text.squeeze(1))
            cross_fused = self.cross_residual(cross_fused)
            head_features = torch.cat(
                [
                    cross_fused,
                    gated_fused,
                    torch.abs(cross_fused - gated_fused),
                    cross_fused * gated_fused,
                ],
                dim=1,
            )
        else:
            head_features = torch.cat(
                [
                    gated_fused,
                    structured_repr,
                    text_repr,
                    torch.abs(text_repr - structured_repr),
                ],
                dim=1,
            )

        return self.head(head_features)


class BinaryFocalLoss(nn.Module):
    """Binary focal loss over logits, with optional positive-class weighting."""

    def __init__(self, gamma: float, pos_weight: torch.Tensor | None) -> None:
        super().__init__()
        self.gamma = gamma
        self.register_buffer("pos_weight", pos_weight)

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 12: End-to-end ClinicalBERT + structured fusion.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--bert-model-path", type=str, default=str(DEFAULT_BERT_MODEL_DIR))

    parser.add_argument("--fusion-candidates", type=str, default="cross_attention,gated")
    parser.add_argument("--loss-candidates", type=str, default="bce,focal")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--min-epochs", type=int, default=5)
    parser.add_argument("--early-stopping-patience", type=int, default=2)
    parser.add_argument("--min-delta", type=float, default=1e-4)

    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--train-batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--auto-batch-size", action="store_true", default=True)
    parser.add_argument("--no-auto-batch-size", dest="auto_batch_size", action="store_false")
    parser.add_argument("--batch-size-candidates", type=str, default="32,24,16,12,8,4")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=4)

    parser.add_argument("--bert-lr", type=float, default=2e-5)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--bert-layer-lr-decay", type=float, default=1.0)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.10)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)

    parser.add_argument("--structured-embedding-dim", type=int, default=128)
    parser.add_argument("--fusion-dim", type=int, default=128)
    parser.add_argument("--head-hidden-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--cross-attention-heads", type=int, default=4)
    parser.add_argument("--focal-gamma", type=float, default=2.0)

    parser.add_argument("--freeze-embeddings", action="store_true", default=True)
    parser.add_argument("--no-freeze-embeddings", dest="freeze_embeddings", action="store_false")
    parser.add_argument("--freeze-lower-layers", type=int, default=4)
    parser.add_argument("--gradient-checkpointing", action="store_true", default=True)
    parser.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing", action="store_false")

    parser.add_argument("--threshold-grid-size", type=int, default=2001)
    parser.add_argument("--expected-structured-dim", type=int, default=28)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-rows", type=int, default=None)
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--disable-multi-gpu", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    return parser.parse_args()


def parse_csv_list(raw_value: str, valid_values: tuple[str, ...] | None = None) -> list[str]:
    values = [item.strip() for item in str(raw_value).split(",") if item.strip()]
    if not values:
        raise ValueError(f"Expected at least one comma-separated value, got {raw_value!r}.")
    if valid_values is not None:
        invalid_values = [value for value in values if value not in valid_values]
        if invalid_values:
            raise ValueError(f"Invalid values {invalid_values}; expected one of {list(valid_values)}")
    return values


def set_seed(seed: int, deterministic: bool) -> None:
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
    if torch.cuda.is_available():
        return torch.device("cuda")
    if allow_cpu:
        return torch.device("cpu")
    raise RuntimeError("CUDA is not available. Use a GPU machine or pass --allow-cpu.")


def resolve_bert_model_path(raw_path: str) -> str:
    candidate = Path(raw_path)
    if candidate.exists():
        return str(candidate)
    if raw_path == str(DEFAULT_BERT_MODEL_DIR) and LEGACY_BERT_MODEL_DIR.exists():
        print(f"Step 10 model not found at {candidate}. Falling back to {LEGACY_BERT_MODEL_DIR}.")
        return str(LEGACY_BERT_MODEL_DIR)
    if "/" in raw_path:
        return raw_path
    raise FileNotFoundError(f"Could not resolve ClinicalBERT model path: {raw_path}")


def resolve_split_paths(data_dir: Path) -> tuple[Path, Path, Path]:
    paths = (data_dir / "train.csv", data_dir / "val.csv", data_dir / "test.csv")
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing split file(s): {', '.join(missing)}")
    return paths


def validate_split(dataframe: pd.DataFrame, file_path: Path) -> None:
    required_columns = set(ID_COLUMNS + [TEXT_COLUMN, TARGET_COLUMN])
    missing = sorted(required_columns - set(dataframe.columns))
    if missing:
        raise ValueError(f"{file_path} is missing required columns: {', '.join(missing)}")
    if dataframe[TARGET_COLUMN].isna().any():
        raise ValueError(f"{file_path} contains missing labels.")
    labels = set(dataframe[TARGET_COLUMN].dropna().astype(int).unique().tolist())
    if not labels.issubset({0, 1}):
        raise ValueError(f"{file_path} contains non-binary labels: {sorted(labels)}")
    empty_text_count = dataframe[TEXT_COLUMN].fillna("").astype(str).str.strip().eq("").sum()
    if empty_text_count:
        raise ValueError(f"{file_path} contains {empty_text_count:,} empty cleaned_text rows.")


def load_split(file_path: Path, max_rows: int | None = None) -> pd.DataFrame:
    dataframe = pd.read_csv(file_path, nrows=max_rows, low_memory=False, memory_map=True)
    validate_split(dataframe, file_path)
    dataframe[TEXT_COLUMN] = dataframe[TEXT_COLUMN].fillna("").astype(str)
    dataframe[TARGET_COLUMN] = dataframe[TARGET_COLUMN].astype(int)
    return dataframe


def validate_patient_level_splits(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    train_ids = set(train_df["subject_id"])
    val_ids = set(val_df["subject_id"])
    test_ids = set(test_df["subject_id"])
    if train_ids & val_ids:
        raise ValueError("Patient leakage detected between train and validation splits.")
    if train_ids & test_ids:
        raise ValueError("Patient leakage detected between train and test splits.")
    if val_ids & test_ids:
        raise ValueError("Patient leakage detected between validation and test splits.")


def get_structured_feature_columns(dataframe: pd.DataFrame) -> list[str]:
    feature_columns = [column for column in dataframe.columns if column not in EXCLUDED_FEATURE_COLUMNS]
    if not feature_columns:
        raise ValueError("No structured feature columns found.")
    return feature_columns


def infer_structured_column_types(
    dataframe: pd.DataFrame,
    feature_columns: list[str],
) -> tuple[list[str], list[str]]:
    feature_frame = dataframe[feature_columns]
    numeric_columns = feature_frame.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_columns = [column for column in feature_columns if column not in numeric_columns]
    return numeric_columns, categorical_columns


def make_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_structured_preprocessor(
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> ColumnTransformer:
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


def get_feature_names_from_preprocessor(preprocessor: ColumnTransformer) -> list[str]:
    if hasattr(preprocessor, "get_feature_names_out"):
        return list(preprocessor.get_feature_names_out())
    feature_names: list[str] = []
    for name, _, columns in preprocessor.transformers_:
        if name != "remainder":
            feature_names.extend(list(columns))
    return feature_names


def preprocess_structured_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    expected_dim: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, ColumnTransformer, list[str], list[str], list[str], list[str]]:
    feature_columns = get_structured_feature_columns(train_df)
    for split_name, dataframe in (("validation", val_df), ("test", test_df)):
        missing = sorted(set(feature_columns) - set(dataframe.columns))
        extra_structured = sorted(
            set(get_structured_feature_columns(dataframe)) - set(feature_columns)
        )
        if missing or extra_structured:
            raise ValueError(
                f"Structured schema mismatch in {split_name}: missing={missing}, extra={extra_structured}"
            )

    numeric_columns, categorical_columns = infer_structured_column_types(train_df, feature_columns)
    preprocessor = build_structured_preprocessor(numeric_columns, categorical_columns)
    train_features = preprocessor.fit_transform(train_df[feature_columns]).astype(np.float32)
    val_features = preprocessor.transform(val_df[feature_columns]).astype(np.float32)
    test_features = preprocessor.transform(test_df[feature_columns]).astype(np.float32)
    structured_feature_names = get_feature_names_from_preprocessor(preprocessor)

    if train_features.shape[1] != expected_dim:
        raise ValueError(
            f"Expected {expected_dim} structured inputs after train-only preprocessing, "
            f"got {train_features.shape[1]}."
        )
    return (
        train_features,
        val_features,
        test_features,
        preprocessor,
        feature_columns,
        numeric_columns,
        categorical_columns,
        structured_feature_names,
    )


def build_dataloader(
    dataframe: pd.DataFrame,
    structured_features: np.ndarray,
    tokenizer: AutoTokenizer,
    batch_size: int,
    max_length: int,
    num_workers: int,
    shuffle: bool,
) -> DataLoader:
    effective_workers = max(num_workers, 0)
    return DataLoader(
        MultimodalReadmissionDataset(dataframe, structured_features),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=effective_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=effective_workers > 0,
        collate_fn=MultimodalBatchCollator(tokenizer=tokenizer, max_length=max_length),
    )


def calculate_pos_weight(labels: pd.Series, device: torch.device) -> torch.Tensor:
    counts = labels.value_counts()
    negative_count = float(counts.get(0, 0))
    positive_count = float(counts.get(1, 0))
    if positive_count == 0:
        raise ValueError("Training split contains no positive labels.")
    return torch.tensor([negative_count / positive_count], dtype=torch.float32, device=device)


def build_loss_function(loss_name: str, pos_weight: torch.Tensor, focal_gamma: float) -> nn.Module:
    if loss_name == "bce":
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    if loss_name == "focal":
        return BinaryFocalLoss(gamma=focal_gamma, pos_weight=pos_weight)
    raise ValueError(f"Unsupported loss_name={loss_name!r}.")


def get_autocast_context(device: torch.device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def build_grad_scaler(device: torch.device):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        if device.type == "cuda":
            return torch.amp.GradScaler("cuda", enabled=True)
    return torch.cuda.amp.GradScaler(enabled=device.type == "cuda")


def maybe_wrap_multi_gpu(
    model: nn.Module,
    device: torch.device,
    disable_multi_gpu: bool,
) -> tuple[nn.Module, int]:
    gpu_count = torch.cuda.device_count() if device.type == "cuda" else 0
    if gpu_count > 1 and not disable_multi_gpu:
        print(f"Using DataParallel across {gpu_count} GPUs.")
        return torch.nn.DataParallel(model), gpu_count
    return model, max(gpu_count, 1 if device.type == "cuda" else 0)


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, torch.nn.DataParallel) else model


def freeze_bert_layers(
    model: EndToEndClinicalBertFusion,
    freeze_embeddings: bool,
    freeze_lower_layers: int,
) -> dict[str, int]:
    frozen_parameters = 0
    trainable_parameters = 0

    bert = model.bert
    if freeze_embeddings and hasattr(bert, "embeddings"):
        for parameter in bert.embeddings.parameters():
            parameter.requires_grad = False

    encoder_layers = getattr(getattr(bert, "encoder", None), "layer", [])
    for layer_index, layer in enumerate(encoder_layers):
        if layer_index < freeze_lower_layers:
            for parameter in layer.parameters():
                parameter.requires_grad = False

    if hasattr(bert, "pooler") and bert.pooler is not None:
        for parameter in bert.pooler.parameters():
            parameter.requires_grad = False

    for parameter in model.parameters():
        if parameter.requires_grad:
            trainable_parameters += parameter.numel()
        else:
            frozen_parameters += parameter.numel()

    return {
        "frozen_parameters": int(frozen_parameters),
        "trainable_parameters": int(trainable_parameters),
    }


def is_no_decay_parameter(name: str) -> bool:
    lower_name = name.lower()
    return (
        name.endswith(".bias")
        or "layernorm.weight" in lower_name
        or "layer_norm.weight" in lower_name
        or ".norm.weight" in lower_name
    )


def get_bert_layer_id(parameter_name: str, num_layers: int) -> int:
    if parameter_name.startswith("bert.embeddings."):
        return 0
    marker = "bert.encoder.layer."
    if parameter_name.startswith(marker):
        remainder = parameter_name[len(marker) :]
        layer_index = int(remainder.split(".", 1)[0])
        return layer_index + 1
    return num_layers + 1


def build_optimizer(
    model: nn.Module,
    bert_lr: float,
    head_lr: float,
    bert_layer_lr_decay: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    base_model = unwrap_model(model)
    num_bert_layers = int(getattr(base_model.bert.config, "num_hidden_layers", 12))
    max_layer_id = num_bert_layers + 1
    grouped_parameters: dict[tuple[float, float], dict[str, Any]] = {}

    for name, parameter in base_model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("bert."):
            if bert_layer_lr_decay < 1.0:
                layer_id = get_bert_layer_id(name, num_bert_layers)
                learning_rate = bert_lr * (bert_layer_lr_decay ** max(max_layer_id - layer_id, 0))
            else:
                learning_rate = bert_lr
        else:
            learning_rate = head_lr

        current_weight_decay = 0.0 if is_no_decay_parameter(name) else weight_decay
        key = (float(learning_rate), float(current_weight_decay))
        if key not in grouped_parameters:
            grouped_parameters[key] = {
                "params": [],
                "lr": float(learning_rate),
                "weight_decay": float(current_weight_decay),
            }
        grouped_parameters[key]["params"].append(parameter)

    return torch.optim.AdamW(list(grouped_parameters.values()), eps=1e-8)


def build_cosine_scheduler_with_warmup(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float,
    min_lr_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR | None:
    if total_steps <= 1:
        return None
    warmup_steps = int(total_steps * warmup_ratio)
    min_lr_ratio = min(max(min_lr_ratio, 0.0), 1.0)

    def lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(max(warmup_steps, 1))
        progress = float(current_step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        progress = min(max(progress, 0.0), 1.0)
        cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_factor

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def get_current_lrs(optimizer: torch.optim.Optimizer) -> dict[str, float]:
    if not optimizer.param_groups:
        return {"min": 0.0, "max": 0.0}
    lrs = [float(group["lr"]) for group in optimizer.param_groups]
    return {"min": min(lrs), "max": max(lrs)}


def move_batch_to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def forward_batch(model: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    return model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        token_type_ids=batch.get("token_type_ids"),
        structured_features=batch["structured_features"],
    )


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR | None,
    loss_fn: nn.Module,
    scaler: Any,
    device: torch.device,
    gradient_accumulation_steps: int,
    max_grad_norm: float,
) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    total_examples = 0
    accumulation_steps = max(int(gradient_accumulation_steps), 1)

    for step, batch in enumerate(tqdm(dataloader, desc="Training", leave=False), start=1):
        batch = move_batch_to_device(batch, device)
        labels = batch["labels"]
        with get_autocast_context(device):
            logits = forward_batch(model, batch)
            raw_loss = loss_fn(logits, labels)
            loss = raw_loss / accumulation_steps

        scaler.scale(loss).backward()

        should_step = step % accumulation_steps == 0 or step == len(dataloader)
        if should_step:
            scaler.unscale_(optimizer)
            clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if scheduler is not None:
                scheduler.step()

        batch_size = labels.size(0)
        total_loss += raw_loss.detach().float().item() * batch_size
        total_examples += batch_size

    return total_loss / max(total_examples, 1)


@torch.inference_mode()
def predict_probabilities(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    loss_fn: nn.Module | None = None,
) -> tuple[np.ndarray, float | None]:
    model.eval()
    probabilities: list[np.ndarray] = []
    total_loss = 0.0
    total_examples = 0

    for batch in tqdm(dataloader, desc="Predicting", leave=False):
        batch = move_batch_to_device(batch, device)
        labels = batch["labels"]
        with get_autocast_context(device):
            logits = forward_batch(model, batch)
            if loss_fn is not None:
                loss = loss_fn(logits, labels)
        probabilities.append(torch.sigmoid(logits).detach().float().cpu().numpy().astype(np.float32))
        if loss_fn is not None:
            batch_size = labels.size(0)
            total_loss += loss.detach().float().item() * batch_size
            total_examples += batch_size

    mean_loss = None if loss_fn is None else total_loss / max(total_examples, 1)
    return np.concatenate(probabilities, axis=0), mean_loss


def evaluate_predictions(y_true: pd.Series, y_probability: np.ndarray, threshold: float) -> dict[str, float]:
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
    probabilities = np.asarray(probabilities, dtype=np.float32)
    unique_probabilities = np.unique(probabilities)
    if unique_probabilities.size <= grid_size:
        threshold_grid = unique_probabilities
    else:
        quantiles = np.linspace(0.0, 1.0, num=grid_size, endpoint=True)
        threshold_grid = np.unique(np.quantile(unique_probabilities, quantiles))
    threshold_grid = np.clip(threshold_grid.astype(np.float32), 0.0, 1.0)
    return np.unique(np.concatenate([threshold_grid, np.asarray([0.5], dtype=np.float32)]))


def search_best_thresholds(
    y_true: pd.Series,
    probabilities: np.ndarray,
    grid_size: int,
) -> dict[str, float]:
    y_true_array = y_true.astype(int).to_numpy()
    probability_array = np.asarray(probabilities, dtype=np.float32)
    thresholds = build_threshold_grid(probability_array, grid_size=grid_size)

    best_f1_threshold = 0.5
    best_balanced_threshold = 0.5
    best_f1 = -np.inf
    best_balanced_accuracy = -np.inf
    for threshold in thresholds.tolist():
        predictions = (probability_array >= threshold).astype(int)
        current_f1 = float(f1_score(y_true_array, predictions))
        current_balanced_accuracy = float(balanced_accuracy_score(y_true_array, predictions))
        if current_f1 > best_f1:
            best_f1 = current_f1
            best_f1_threshold = float(threshold)
        if current_balanced_accuracy > best_balanced_accuracy:
            best_balanced_accuracy = current_balanced_accuracy
            best_balanced_threshold = float(threshold)

    return {
        "f1_threshold": float(best_f1_threshold),
        "f1_score": float(best_f1),
        "balanced_accuracy_threshold": float(best_balanced_threshold),
        "balanced_accuracy_score": float(best_balanced_accuracy),
    }


def clone_state_dict_to_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in unwrap_model(model).state_dict().items()
    }


def build_model(
    bert_model_path: str,
    structured_input_dim: int,
    candidate_config: dict[str, Any],
    args: argparse.Namespace,
) -> EndToEndClinicalBertFusion:
    return EndToEndClinicalBertFusion(
        bert_model_path=bert_model_path,
        structured_input_dim=structured_input_dim,
        fusion_mode=str(candidate_config["fusion_mode"]),
        structured_embedding_dim=args.structured_embedding_dim,
        fusion_dim=args.fusion_dim,
        head_hidden_dim=args.head_hidden_dim,
        dropout=args.dropout,
        cross_attention_heads=args.cross_attention_heads,
        gradient_checkpointing=args.gradient_checkpointing,
    )


def is_cuda_oom(error: BaseException) -> bool:
    message = str(error).lower()
    return "out of memory" in message and "cuda" in message


def resolve_train_batch_size(
    args: argparse.Namespace,
    tokenizer: AutoTokenizer,
    train_df: pd.DataFrame,
    train_structured_features: np.ndarray,
    bert_model_path: str,
    device: torch.device,
    structured_input_dim: int,
) -> int:
    if not args.auto_batch_size or device.type != "cuda":
        return int(args.train_batch_size)

    candidates = [int(value) for value in parse_csv_list(args.batch_size_candidates)]
    candidates = sorted({value for value in candidates if value > 0}, reverse=True)
    smoke_config = {"fusion_mode": "cross_attention", "loss_name": "bce"}
    pos_weight = calculate_pos_weight(train_df[TARGET_COLUMN], device)

    print(f"Finding largest train batch size from candidates: {candidates}")
    for candidate_batch_size in candidates:
        try:
            torch.cuda.empty_cache()
            set_seed(args.seed, deterministic=args.deterministic)
            sample_df = train_df.iloc[:candidate_batch_size].copy()
            sample_features = train_structured_features[:candidate_batch_size]
            sample_loader = build_dataloader(
                dataframe=sample_df,
                structured_features=sample_features,
                tokenizer=tokenizer,
                batch_size=candidate_batch_size,
                max_length=args.max_length,
                num_workers=0,
                shuffle=False,
            )
            model = build_model(
                bert_model_path=bert_model_path,
                structured_input_dim=structured_input_dim,
                candidate_config=smoke_config,
                args=args,
            ).to(device)
            freeze_bert_layers(model, args.freeze_embeddings, args.freeze_lower_layers)
            model, _ = maybe_wrap_multi_gpu(model, device, args.disable_multi_gpu)
            optimizer = build_optimizer(
                model=model,
                bert_lr=args.bert_lr,
                head_lr=args.head_lr,
                bert_layer_lr_decay=args.bert_layer_lr_decay,
                weight_decay=args.weight_decay,
            )
            scaler = build_grad_scaler(device)
            loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
            batch = move_batch_to_device(next(iter(sample_loader)), device)
            optimizer.zero_grad(set_to_none=True)
            with get_autocast_context(device):
                logits = forward_batch(model, batch)
                loss = loss_fn(logits, batch["labels"])
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            clip_grad_norm_(model.parameters(), args.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            del model, optimizer, scaler, loss_fn, batch, logits, loss, sample_loader
            gc.collect()
            torch.cuda.empty_cache()
            print(f"Selected train batch size: {candidate_batch_size}")
            return candidate_batch_size
        except RuntimeError as error:
            if not is_cuda_oom(error):
                raise
            gc.collect()
            torch.cuda.empty_cache()
            print(f"Batch size {candidate_batch_size} did not fit; trying smaller.")

    fallback_batch_size = min(int(args.train_batch_size), max(candidates[-1], 1)) if candidates else int(args.train_batch_size)
    print(f"Falling back to train batch size: {fallback_batch_size}")
    return fallback_batch_size


def train_candidate(
    candidate_config: dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
    bert_model_path: str,
    tokenizer: AutoTokenizer,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    train_structured_features: np.ndarray,
    val_structured_features: np.ndarray,
    structured_input_dim: int,
    train_batch_size: int,
) -> dict[str, Any]:
    set_seed(args.seed, deterministic=args.deterministic)
    run_name = f"fusion={candidate_config['fusion_mode']}|loss={candidate_config['loss_name']}"

    train_loader = build_dataloader(
        dataframe=train_df,
        structured_features=train_structured_features,
        tokenizer=tokenizer,
        batch_size=train_batch_size,
        max_length=args.max_length,
        num_workers=args.num_workers,
        shuffle=True,
    )
    val_loader = build_dataloader(
        dataframe=val_df,
        structured_features=val_structured_features,
        tokenizer=tokenizer,
        batch_size=args.eval_batch_size,
        max_length=args.max_length,
        num_workers=args.num_workers,
        shuffle=False,
    )

    model = build_model(
        bert_model_path=bert_model_path,
        structured_input_dim=structured_input_dim,
        candidate_config=candidate_config,
        args=args,
    ).to(device)
    parameter_counts = freeze_bert_layers(model, args.freeze_embeddings, args.freeze_lower_layers)
    model, gpu_count = maybe_wrap_multi_gpu(model, device, args.disable_multi_gpu)

    pos_weight = calculate_pos_weight(train_df[TARGET_COLUMN], device)
    loss_fn = build_loss_function(str(candidate_config["loss_name"]), pos_weight, args.focal_gamma)
    optimizer = build_optimizer(
        model=model,
        bert_lr=args.bert_lr,
        head_lr=args.head_lr,
        bert_layer_lr_decay=args.bert_layer_lr_decay,
        weight_decay=args.weight_decay,
    )
    steps_per_epoch = math.ceil(len(train_loader) / max(args.gradient_accumulation_steps, 1))
    total_steps = max(steps_per_epoch * args.epochs, 1)
    scheduler = build_cosine_scheduler_with_warmup(
        optimizer=optimizer,
        total_steps=total_steps,
        warmup_ratio=args.warmup_ratio,
        min_lr_ratio=args.min_lr_ratio,
    )
    scaler = build_grad_scaler(device)

    print(
        f"\nTraining {run_name} | batch={train_batch_size} | "
        f"trainable={parameter_counts['trainable_parameters']:,} | frozen={parameter_counts['frozen_parameters']:,}"
    )

    best_val_auroc = -np.inf
    best_epoch = 0
    best_train_loss = np.nan
    best_val_loss: float | None = None
    best_state_dict: dict[str, torch.Tensor] | None = None
    best_thresholds: dict[str, float] | None = None
    best_val_metrics: dict[str, float] | None = None
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, args.epochs + 1):
        current_lrs = get_current_lrs(optimizer)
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
        val_probability, val_loss = predict_probabilities(model, val_loader, device, loss_fn=loss_fn)
        thresholds = search_best_thresholds(
            val_df[TARGET_COLUMN],
            val_probability,
            grid_size=args.threshold_grid_size,
        )
        val_metrics = evaluate_predictions(
            val_df[TARGET_COLUMN],
            val_probability,
            threshold=float(thresholds["f1_threshold"]),
        )

        improved = val_metrics["auroc"] > best_val_auroc + args.min_delta
        if improved:
            best_val_auroc = float(val_metrics["auroc"])
            best_epoch = epoch
            best_train_loss = float(train_loss)
            best_val_loss = None if val_loss is None else float(val_loss)
            best_state_dict = clone_state_dict_to_cpu(model)
            best_thresholds = copy.deepcopy(thresholds)
            best_val_metrics = copy.deepcopy(val_metrics)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        next_lrs = get_current_lrs(optimizer)
        epoch_record = {
            "run_name": run_name,
            "epoch": int(epoch),
            "train_loss": float(train_loss),
            "val_loss": None if val_loss is None else float(val_loss),
            "val_auroc": float(val_metrics["auroc"]),
            "val_auprc": float(val_metrics["auprc"]),
            "val_accuracy": float(val_metrics["accuracy"]),
            "val_f1": float(val_metrics["f1"]),
            "val_balanced_accuracy": float(val_metrics["balanced_accuracy"]),
            "threshold_f1": float(thresholds["f1_threshold"]),
            "threshold_balanced_accuracy": float(thresholds["balanced_accuracy_threshold"]),
            "lr_min": float(current_lrs["min"]),
            "lr_max": float(current_lrs["max"]),
            "next_lr_min": float(next_lrs["min"]),
            "next_lr_max": float(next_lrs["max"]),
            "best_val_auroc": float(best_val_auroc),
            "improved": bool(improved),
            "epochs_without_improvement": int(epochs_without_improvement),
        }
        history.append(epoch_record)
        print(
            f"[{run_name}] epoch {epoch}/{args.epochs} | "
            f"train_loss={train_loss:.4f} | val_auroc={val_metrics['auroc']:.4f} | "
            f"val_auprc={val_metrics['auprc']:.4f} | val_f1={val_metrics['f1']:.4f} | "
            f"lr={current_lrs['min']:.2e}-{current_lrs['max']:.2e}"
        )

        if epoch >= args.min_epochs and epochs_without_improvement >= args.early_stopping_patience:
            print(f"Early stopping {run_name} after {epoch} epochs.")
            break

    if best_state_dict is None or best_thresholds is None or best_val_metrics is None:
        raise RuntimeError(f"{run_name} did not produce a best checkpoint.")

    result = {
        "run_name": run_name,
        "candidate_config": copy.deepcopy(candidate_config),
        "best_epoch": int(best_epoch),
        "best_train_loss": float(best_train_loss),
        "best_val_loss": best_val_loss,
        "best_val_metrics": best_val_metrics,
        "thresholds": best_thresholds,
        "history": history,
        "model_state_dict": best_state_dict,
        "parameter_counts": parameter_counts,
        "gpu_count": int(gpu_count),
    }

    del model, optimizer, scheduler, scaler, loss_fn, train_loader, val_loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def select_better_candidate(
    current_best: dict[str, Any] | None,
    candidate: dict[str, Any],
) -> dict[str, Any]:
    if current_best is None:
        return candidate
    current_key = (
        float(current_best["best_val_metrics"]["auroc"]),
        float(current_best["best_val_metrics"]["auprc"]),
        -float(current_best["best_val_loss"] if current_best["best_val_loss"] is not None else np.inf),
    )
    candidate_key = (
        float(candidate["best_val_metrics"]["auroc"]),
        float(candidate["best_val_metrics"]["auprc"]),
        -float(candidate["best_val_loss"] if candidate["best_val_loss"] is not None else np.inf),
    )
    return candidate if candidate_key > current_key else current_best


def build_checkpoint_payload(
    best_result: dict[str, Any],
    args: argparse.Namespace,
    bert_model_path: str,
    preprocessor: ColumnTransformer,
    raw_feature_columns: list[str],
    numeric_columns: list[str],
    categorical_columns: list[str],
    structured_feature_names: list[str],
    split_summary: dict[str, Any],
) -> dict[str, Any]:
    return {
        "model_label": MODEL_LABEL,
        "model_state_dict": best_result["model_state_dict"],
        "candidate_config": best_result["candidate_config"],
        "best_epoch": int(best_result["best_epoch"]),
        "best_train_loss": float(best_result["best_train_loss"]),
        "best_val_loss": best_result["best_val_loss"],
        "best_val_metrics": best_result["best_val_metrics"],
        "thresholds": best_result["thresholds"],
        "bert_model_path": bert_model_path,
        "max_length": int(args.max_length),
        "raw_feature_columns": raw_feature_columns,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "structured_feature_names": structured_feature_names,
        "structured_input_dim": len(structured_feature_names),
        "preprocessor": preprocessor,
        "model_hyperparameters": {
            "structured_embedding_dim": int(args.structured_embedding_dim),
            "fusion_dim": int(args.fusion_dim),
            "head_hidden_dim": int(args.head_hidden_dim),
            "dropout": float(args.dropout),
            "cross_attention_heads": int(args.cross_attention_heads),
            "freeze_embeddings": bool(args.freeze_embeddings),
            "freeze_lower_layers": int(args.freeze_lower_layers),
            "gradient_checkpointing": bool(args.gradient_checkpointing),
        },
        "optimization": {
            "bert_lr": float(args.bert_lr),
            "head_lr": float(args.head_lr),
            "bert_layer_lr_decay": float(args.bert_layer_lr_decay),
            "weight_decay": float(args.weight_decay),
            "warmup_ratio": float(args.warmup_ratio),
            "min_lr_ratio": float(args.min_lr_ratio),
            "max_grad_norm": float(args.max_grad_norm),
            "focal_gamma": float(args.focal_gamma),
        },
        "split_summary": split_summary,
    }


def load_best_model_for_inference(
    checkpoint: dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
) -> nn.Module:
    model = EndToEndClinicalBertFusion(
        bert_model_path=checkpoint["bert_model_path"],
        structured_input_dim=int(checkpoint["structured_input_dim"]),
        fusion_mode=str(checkpoint["candidate_config"]["fusion_mode"]),
        structured_embedding_dim=int(checkpoint["model_hyperparameters"]["structured_embedding_dim"]),
        fusion_dim=int(checkpoint["model_hyperparameters"]["fusion_dim"]),
        head_hidden_dim=int(checkpoint["model_hyperparameters"]["head_hidden_dim"]),
        dropout=float(checkpoint["model_hyperparameters"]["dropout"]),
        cross_attention_heads=int(checkpoint["model_hyperparameters"]["cross_attention_heads"]),
        gradient_checkpointing=False,
    ).to(device)
    freeze_bert_layers(
        model,
        freeze_embeddings=bool(checkpoint["model_hyperparameters"]["freeze_embeddings"]),
        freeze_lower_layers=int(checkpoint["model_hyperparameters"]["freeze_lower_layers"]),
    )
    model, _ = maybe_wrap_multi_gpu(model, device, args.disable_multi_gpu)
    unwrap_model(model).load_state_dict(checkpoint["model_state_dict"])
    return model


def build_metric_rows(
    split_name: str,
    y_true: pd.Series,
    probabilities: np.ndarray,
    thresholds: dict[str, float],
    best_result: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    threshold_map = {
        "f1": float(thresholds["f1_threshold"]),
        "balanced_accuracy": float(thresholds["balanced_accuracy_threshold"]),
    }
    for threshold_strategy, threshold in threshold_map.items():
        rows.append(
            {
                "model": MODEL_LABEL,
                "split": split_name,
                "threshold_strategy": threshold_strategy,
                "threshold": float(threshold),
                "best_epoch": int(best_result["best_epoch"]),
                "fusion_mode": best_result["candidate_config"]["fusion_mode"],
                "loss_name": best_result["candidate_config"]["loss_name"],
                **evaluate_predictions(y_true, probabilities, threshold=threshold),
            }
        )
    return rows


def build_prediction_frame(
    dataframe: pd.DataFrame,
    split_name: str,
    probabilities: np.ndarray,
    thresholds: dict[str, float],
    best_result: dict[str, Any],
) -> pd.DataFrame:
    prediction_frame = dataframe[ID_COLUMNS + [TARGET_COLUMN]].copy()
    prediction_frame.insert(0, "model", MODEL_LABEL)
    prediction_frame.insert(1, "split", split_name)
    prediction_frame["fusion_mode"] = best_result["candidate_config"]["fusion_mode"]
    prediction_frame["loss_name"] = best_result["candidate_config"]["loss_name"]
    prediction_frame["readmission_probability"] = np.asarray(probabilities, dtype=np.float32)
    prediction_frame["threshold_f1"] = float(thresholds["f1_threshold"])
    prediction_frame["prediction_f1"] = (
        prediction_frame["readmission_probability"] >= thresholds["f1_threshold"]
    ).astype(int)
    prediction_frame["threshold_balanced_accuracy"] = float(thresholds["balanced_accuracy_threshold"])
    prediction_frame["prediction_balanced_accuracy"] = (
        prediction_frame["readmission_probability"] >= thresholds["balanced_accuracy_threshold"]
    ).astype(int)
    return prediction_frame


def summarize_split(dataframe: pd.DataFrame) -> dict[str, Any]:
    label_counts = dataframe[TARGET_COLUMN].value_counts().sort_index()
    return {
        "rows": int(len(dataframe)),
        "patients": int(dataframe["subject_id"].nunique()),
        "label_counts": {str(int(label)): int(count) for label, count in label_counts.items()},
        "positive_rate": float(dataframe[TARGET_COLUMN].mean()),
    }


def to_jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    return value


def save_json(data: Any, file_path: Path) -> None:
    with file_path.open("w", encoding="utf-8") as file:
        json.dump(to_jsonable(data), file, indent=2)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed, deterministic=args.deterministic)

    fusion_candidates = parse_csv_list(args.fusion_candidates, valid_values=SUPPORTED_FUSIONS)
    loss_candidates = parse_csv_list(args.loss_candidates, valid_values=SUPPORTED_LOSSES)
    bert_model_path = resolve_bert_model_path(args.bert_model_path)
    device = get_device(args.allow_cpu)

    train_path, val_path, test_path = resolve_split_paths(args.data_dir)
    train_df = load_split(train_path, max_rows=args.max_train_rows)
    val_df = load_split(val_path)
    test_df = load_split(test_path)
    validate_patient_level_splits(train_df, val_df, test_df)

    (
        train_structured_features,
        val_structured_features,
        test_structured_features,
        preprocessor,
        raw_feature_columns,
        numeric_columns,
        categorical_columns,
        structured_feature_names,
    ) = preprocess_structured_features(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        expected_dim=args.expected_structured_dim,
    )
    structured_input_dim = int(train_structured_features.shape[1])

    tokenizer = AutoTokenizer.from_pretrained(
        bert_model_path,
        use_fast=True,
        local_files_only=Path(bert_model_path).exists(),
    )

    print("Split summary:")
    for split_name, dataframe in (("train", train_df), ("validation", val_df), ("test", test_df)):
        summary = summarize_split(dataframe)
        print(
            f"  {split_name}: rows={summary['rows']:,}, patients={summary['patients']:,}, "
            f"positive_rate={summary['positive_rate']:.4f}"
        )
    print(f"Structured tensor dim: {structured_input_dim} ({len(raw_feature_columns)} raw columns)")
    print(f"ClinicalBERT source: {bert_model_path}")

    train_batch_size = resolve_train_batch_size(
        args=args,
        tokenizer=tokenizer,
        train_df=train_df,
        train_structured_features=train_structured_features,
        bert_model_path=bert_model_path,
        device=device,
        structured_input_dim=structured_input_dim,
    )

    all_run_histories: list[dict[str, Any]] = []
    candidate_summaries: list[dict[str, Any]] = []
    best_result: dict[str, Any] | None = None
    for fusion_mode in fusion_candidates:
        for loss_name in loss_candidates:
            candidate_config = {"fusion_mode": fusion_mode, "loss_name": loss_name}
            candidate_result = train_candidate(
                candidate_config=candidate_config,
                args=args,
                device=device,
                bert_model_path=bert_model_path,
                tokenizer=tokenizer,
                train_df=train_df,
                val_df=val_df,
                train_structured_features=train_structured_features,
                val_structured_features=val_structured_features,
                structured_input_dim=structured_input_dim,
                train_batch_size=train_batch_size,
            )
            all_run_histories.append(
                {
                    "run_name": candidate_result["run_name"],
                    "candidate_config": candidate_result["candidate_config"],
                    "best_epoch": candidate_result["best_epoch"],
                    "best_train_loss": candidate_result["best_train_loss"],
                    "best_val_loss": candidate_result["best_val_loss"],
                    "best_val_metrics": candidate_result["best_val_metrics"],
                    "thresholds": candidate_result["thresholds"],
                    "parameter_counts": candidate_result["parameter_counts"],
                    "history": candidate_result["history"],
                }
            )
            candidate_summaries.append(
                {
                    "run_name": candidate_result["run_name"],
                    "candidate_config": candidate_result["candidate_config"],
                    "best_epoch": candidate_result["best_epoch"],
                    "best_val_metrics": candidate_result["best_val_metrics"],
                    "thresholds": candidate_result["thresholds"],
                }
            )

            selected = select_better_candidate(best_result, candidate_result)
            if selected is candidate_result:
                if best_result is not None and best_result is not candidate_result:
                    best_result.pop("model_state_dict", None)
                best_result = candidate_result
                print(
                    f"New best run: {best_result['run_name']} "
                    f"(val AUROC={best_result['best_val_metrics']['auroc']:.4f})"
                )
            elif candidate_result is not best_result:
                candidate_result.pop("model_state_dict", None)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if best_result is None:
        raise RuntimeError("No candidate run completed.")

    split_summary = {
        "train": summarize_split(train_df),
        "validation": summarize_split(val_df),
        "test": summarize_split(test_df),
    }
    checkpoint = build_checkpoint_payload(
        best_result=best_result,
        args=args,
        bert_model_path=bert_model_path,
        preprocessor=preprocessor,
        raw_feature_columns=raw_feature_columns,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        structured_feature_names=structured_feature_names,
        split_summary=split_summary,
    )
    best_model_path = args.output_dir / "best_model.pt"
    torch.save(checkpoint, best_model_path)

    inference_model = load_best_model_for_inference(checkpoint, args=args, device=device)
    val_loader = build_dataloader(
        dataframe=val_df,
        structured_features=val_structured_features,
        tokenizer=tokenizer,
        batch_size=args.eval_batch_size,
        max_length=args.max_length,
        num_workers=args.num_workers,
        shuffle=False,
    )
    test_loader = build_dataloader(
        dataframe=test_df,
        structured_features=test_structured_features,
        tokenizer=tokenizer,
        batch_size=args.eval_batch_size,
        max_length=args.max_length,
        num_workers=args.num_workers,
        shuffle=False,
    )
    val_probabilities, _ = predict_probabilities(inference_model, val_loader, device, loss_fn=None)
    thresholds = search_best_thresholds(
        val_df[TARGET_COLUMN],
        val_probabilities,
        grid_size=args.threshold_grid_size,
    )
    test_probabilities, _ = predict_probabilities(inference_model, test_loader, device, loss_fn=None)

    metric_rows = []
    metric_rows.extend(
        build_metric_rows(
            split_name="validation",
            y_true=val_df[TARGET_COLUMN],
            probabilities=val_probabilities,
            thresholds=thresholds,
            best_result=best_result,
        )
    )
    metric_rows.extend(
        build_metric_rows(
            split_name="test",
            y_true=test_df[TARGET_COLUMN],
            probabilities=test_probabilities,
            thresholds=thresholds,
            best_result=best_result,
        )
    )
    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(args.output_dir / "metrics.csv", index=False)

    predictions_df = pd.concat(
        [
            build_prediction_frame(val_df, "validation", val_probabilities, thresholds, best_result),
            build_prediction_frame(test_df, "test", test_probabilities, thresholds, best_result),
        ],
        ignore_index=True,
    )
    predictions_df.to_csv(args.output_dir / "predictions.csv", index=False)

    training_history = {
        "model": MODEL_LABEL,
        "candidate_summaries": candidate_summaries,
        "selected_run": {
            "run_name": best_result["run_name"],
            "candidate_config": best_result["candidate_config"],
            "best_epoch": int(best_result["best_epoch"]),
            "best_val_metrics": best_result["best_val_metrics"],
            "thresholds": thresholds,
        },
        "runs": all_run_histories,
    }
    save_json(training_history, args.output_dir / "training_history.json")

    config = {
        "model": MODEL_LABEL,
        "args": vars(args),
        "bert_model_path": bert_model_path,
        "selected_run": training_history["selected_run"],
        "fusion_candidates": fusion_candidates,
        "loss_candidates": loss_candidates,
        "train_batch_size": int(train_batch_size),
        "eval_batch_size": int(args.eval_batch_size),
        "raw_feature_columns": raw_feature_columns,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "structured_feature_names": structured_feature_names,
        "structured_input_dim": structured_input_dim,
        "split_summary": split_summary,
        "outputs": {
            "best_model": str(best_model_path),
            "metrics": str(args.output_dir / "metrics.csv"),
            "predictions": str(args.output_dir / "predictions.csv"),
            "training_history": str(args.output_dir / "training_history.json"),
            "config": str(args.output_dir / "config.json"),
        },
    }
    save_json(config, args.output_dir / "config.json")

    validation_f1_row = metrics_df[
        (metrics_df["split"] == "validation") & (metrics_df["threshold_strategy"] == "f1")
    ].iloc[0]
    test_f1_row = metrics_df[
        (metrics_df["split"] == "test") & (metrics_df["threshold_strategy"] == "f1")
    ].iloc[0]
    print("\nStep 12 complete.")
    print(
        f"Best run={best_result['run_name']} | best_epoch={best_result['best_epoch']} | "
        f"validation AUROC={validation_f1_row['auroc']:.4f} | test AUROC={test_f1_row['auroc']:.4f}"
    )
    print(f"Saved artifacts to {args.output_dir}")


if __name__ == "__main__":
    main()
