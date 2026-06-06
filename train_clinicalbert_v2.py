"""
train_clinicalbert_v2.py

Improved ClinicalBERT training for 30-day readmission.

Everything stays within the existing dataset (train.csv / val.csv / test.csv,
same cleaned_text column). Changes vs step10 (~0.672 test AUROC):

    1. HEAD+TAIL truncation.  Most notes are ~940 tokens; the current 512
       head-only cut throws away the discharge plan at the tail, which is
       where much of the readmission signal lives.  We keep 128 head + 382
       tail tokens (+ 2 special tokens).
    2. MULTI-POOLING head.  Concatenate [CLS], mean-pool, max-pool over the
       last hidden states before classification.  Gives the classifier
       access to more than just one token's embedding.
    3. 2-layer MLP classification head with dropout + LayerNorm.
    4. LAYER-WISE LR DECAY.  Top transformer layers learn faster than
       bottom ones (0.95 decay per layer) — a proven recipe for BERT
       fine-tuning stability.
    5. MULTI-SAMPLE DROPOUT — apply dropout N times at inference of the
       head and average logits.  Free regularization.
    6. Early stopping on VAL AUROC (not loss); longer max epochs (6).
    7. Saves test+val predictions to
       outputs/step10_v2_clinicalbert/predictions.csv
       in the exact schema the stacking scripts auto-discover.

Run (GPU):
    python train_clinicalbert_v2.py

Key flags:
    --max-length 512         # keep 512 for speed; token budget splits head/tail
    --head-tokens 128
    --tail-tokens 382
    --epochs 6
    --batch-size 16
    --grad-accum 2           # effective batch 32
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup


# ----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
OUT_DIR = PROJECT_ROOT / "outputs" / "step10_v2_clinicalbert"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_BASE_MODEL = "emilyalsentzer/Bio_ClinicalBERT"
# Local safetensors copy (avoids torch>=2.6 CVE check on the HF .bin file).
LOCAL_BERT_PATH = str(PROJECT_ROOT / "outputs" / "step10_clinicalbert"
                      / "_resolved_bioclinicalbert_source")


# ----------------------------------------------------------------------------
# Logging
# ----------------------------------------------------------------------------
class Log:
    def __init__(self, p: Path):
        self.p = p
        self.p.write_text("")

    def __call__(self, msg: str = ""):
        print(msg, flush=True)
        with self.p.open("a") as f:
            f.write(str(msg) + "\n")


# ----------------------------------------------------------------------------
# Head+Tail tokenization
# ----------------------------------------------------------------------------
def head_tail_tokenize(
    texts: List[str], tokenizer, head: int, tail: int, max_length: int,
) -> Dict[str, torch.Tensor]:
    """Tokenize each text keeping first `head` + last `tail` tokens, padded to
    `max_length`. `max_length` must be >= head + tail + 2 (specials)."""
    assert max_length >= head + tail + 2, "max_length too small for head+tail"

    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    pad_id = tokenizer.pad_token_id

    input_ids, attn_masks = [], []
    for t in texts:
        # Tokenize without special tokens so we can control truncation
        ids = tokenizer.encode(str(t), add_special_tokens=False, truncation=False)
        if len(ids) <= head + tail:
            core = ids
        else:
            core = ids[:head] + ids[-tail:]
        core = [cls_id] + core + [sep_id]
        if len(core) > max_length:
            core = core[:max_length - 1] + [sep_id]
        mask = [1] * len(core)
        pad_len = max_length - len(core)
        core = core + [pad_id] * pad_len
        mask = mask + [0] * pad_len
        input_ids.append(core)
        attn_masks.append(mask)

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attn_masks, dtype=torch.long),
    }


class NotesDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, *, head, tail, max_length):
        self.texts = df["cleaned_text"].astype(str).tolist()
        self.labels = df["readmission_label"].astype(int).values
        self.hadm = df["hadm_id"].astype("int64").values
        self.subj = df["subject_id"].astype("int64").values
        self.tokenizer = tokenizer
        self.head = head
        self.tail = tail
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = head_tail_tokenize(
            [self.texts[idx]], self.tokenizer,
            self.head, self.tail, self.max_length,
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label": torch.tensor(self.labels[idx], dtype=torch.float32),
            "hadm_id": int(self.hadm[idx]),
            "subject_id": int(self.subj[idx]),
        }


# ----------------------------------------------------------------------------
# Model: BERT backbone + CLS/mean/max pooling + MLP head + multi-sample dropout
# ----------------------------------------------------------------------------
class ClinicalBERTV2(nn.Module):
    def __init__(self, base_name: str, weights_path: Optional[str] = None,
                 hidden: int = 256, dropout: float = 0.3,
                 n_dropout_samples: int = 5):
        super().__init__()
        load_from = weights_path if weights_path else base_name
        self.bert = AutoModel.from_pretrained(load_from)
        h = self.bert.config.hidden_size  # 768
        pooled_dim = h * 3  # CLS + mean + max

        self.head = nn.Sequential(
            nn.LayerNorm(pooled_dim),
            nn.Linear(pooled_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
        )
        self.out = nn.Linear(hidden, 1)
        self.dropout = nn.Dropout(dropout)
        self.n_dropout_samples = n_dropout_samples

    def _pool(self, last_hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        cls = last_hidden[:, 0, :]
        m = mask.unsqueeze(-1).float()
        summed = (last_hidden * m).sum(dim=1)
        counts = m.sum(dim=1).clamp(min=1.0)
        mean = summed / counts
        hidden_masked = last_hidden.masked_fill(m == 0, -1e9)
        mx = hidden_masked.max(dim=1).values
        return torch.cat([cls, mean, mx], dim=-1)

    def forward(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self._pool(out.last_hidden_state, attention_mask)
        rep = self.head(pooled)

        # Multi-sample dropout
        if self.training:
            logits_accum = 0.0
            for _ in range(self.n_dropout_samples):
                logits_accum = logits_accum + self.out(self.dropout(rep))
            return (logits_accum / self.n_dropout_samples).squeeze(-1)
        else:
            return self.out(rep).squeeze(-1)


# ----------------------------------------------------------------------------
# Layer-wise LR decay parameter groups
# ----------------------------------------------------------------------------
def build_param_groups(model: ClinicalBERTV2, base_lr: float, head_lr: float,
                       layer_decay: float = 0.95, weight_decay: float = 0.01):
    """Lower LR for earlier transformer layers; head uses head_lr."""
    bert = model.bert
    num_layers = bert.config.num_hidden_layers  # 12 for BERT-base

    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")

    groups = []
    seen = set()

    def _add(name: str, param: nn.Parameter, lr: float):
        if name in seen:
            return
        seen.add(name)
        wd = 0.0 if any(nd in name for nd in no_decay) else weight_decay
        groups.append({"params": [param], "lr": lr, "weight_decay": wd})

    # Embeddings: lowest LR (layer 0)
    for n, p in bert.embeddings.named_parameters():
        _add(f"bert.embeddings.{n}", p, base_lr * (layer_decay ** (num_layers + 1)))

    # Transformer layers: ascending LR
    for i, layer in enumerate(bert.encoder.layer):
        layer_lr = base_lr * (layer_decay ** (num_layers - i))
        for n, p in layer.named_parameters():
            _add(f"bert.encoder.layer.{i}.{n}", p, layer_lr)

    # Pooler (if present)
    if hasattr(bert, "pooler") and bert.pooler is not None:
        for n, p in bert.pooler.named_parameters():
            _add(f"bert.pooler.{n}", p, base_lr)

    # Head params
    for n, p in model.head.named_parameters():
        _add(f"head.{n}", p, head_lr)
    for n, p in model.out.named_parameters():
        _add(f"out.{n}", p, head_lr)

    return groups


# ----------------------------------------------------------------------------
# Metrics helpers
# ----------------------------------------------------------------------------
def compute_metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    yp = (p >= threshold).astype(int)
    return {
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
        "accuracy": float(accuracy_score(y, yp)),
        "f1": float(f1_score(y, yp, zero_division=0)),
        "precision": float(precision_score(y, yp, zero_division=0)),
        "recall": float(recall_score(y, yp, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, yp)),
        "threshold": float(threshold),
    }


def find_best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    ts = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 99)))
    bt, bf = 0.5, -1.0
    for t in ts:
        f = f1_score(y, (p >= t).astype(int), zero_division=0)
        if f > bf:
            bf, bt = f, float(t)
    return bt


# ----------------------------------------------------------------------------
# Train / eval loop
# ----------------------------------------------------------------------------
@torch.no_grad()
def run_inference(model, loader, device) -> Tuple[np.ndarray, np.ndarray,
                                                   np.ndarray, np.ndarray]:
    model.eval()
    ps, ys, hs, ss = [], [], [], []
    for batch in loader:
        ids = batch["input_ids"].to(device, non_blocking=True)
        mk = batch["attention_mask"].to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(ids, mk)
        ps.append(torch.sigmoid(logits.float()).cpu().numpy())
        ys.append(batch["label"].numpy())
        hs.append(np.array(batch["hadm_id"]))
        ss.append(np.array(batch["subject_id"]))
    return (np.concatenate(ps), np.concatenate(ys),
            np.concatenate(hs), np.concatenate(ss))


def train_one_epoch(model, loader, optimizer, scheduler, loss_fn, scaler,
                    device, grad_accum, max_grad_norm, log):
    model.train()
    running = 0.0
    n_batches = 0
    t0 = time.time()
    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(loader):
        ids = batch["input_ids"].to(device, non_blocking=True)
        mk = batch["attention_mask"].to(device, non_blocking=True)
        yb = batch["label"].to(device, non_blocking=True)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(ids, mk)
            loss = loss_fn(logits, yb) / grad_accum

        loss.backward()
        running += loss.item() * grad_accum
        n_batches += 1

        if (step + 1) % grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        if (step + 1) % 200 == 0:
            log(f"    step {step + 1:>6d}/{len(loader):<6d}  "
                f"loss={running / n_batches:.4f}  "
                f"lr={optimizer.param_groups[-1]['lr']:.2e}  "
                f"elapsed={time.time() - t0:.1f}s")

    # flush remainder
    if (step + 1) % grad_accum != 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

    return running / max(n_batches, 1)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", default=DEFAULT_BASE_MODEL,
                   help="HF tokenizer name (also used for weights if "
                        "--bert-weights-path not given).")
    p.add_argument("--bert-weights-path", default=LOCAL_BERT_PATH,
                   help="Local path to BERT weights (safetensors). Defaults to "
                        "the step10 _resolved cache to avoid torch.load CVE.")
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p.add_argument("--out-dir", default=str(OUT_DIR))
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--head-tokens", type=int, default=128)
    p.add_argument("--tail-tokens", type=int, default=382)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--base-lr", type=float, default=3e-5)
    p.add_argument("--head-lr", type=float, default=1e-4)
    p.add_argument("--layer-decay", type=float, default=0.95)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--mlp-hidden", type=int, default=256)
    p.add_argument("--n-dropout-samples", type=int, default=5)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--debug-rows", type=int, default=0,
                   help="If >0, only load this many rows from each split (smoke test).")
    return p.parse_args()


def set_seed(s: int):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = Log(out_dir / "training_log.txt")

    log("=" * 70)
    log("ClinicalBERT v2 — head+tail truncation, multi-pool, MLP head, LLRD")
    log("=" * 70)
    log(json.dumps(vars(args), indent=2))

    if not torch.cuda.is_available():
        log("FATAL: CUDA not available."); sys.exit(1)
    device = torch.device("cuda")
    log(f"device: {torch.cuda.get_device_name(0)}  "
        f"free mem: {torch.cuda.mem_get_info()[0] / 1e9:.1f} GB")

    set_seed(args.seed)

    # ---- Data
    data_dir = Path(args.data_dir)
    needed = ["hadm_id", "subject_id", "cleaned_text", "readmission_label"]
    log(f"\nLoading data from {data_dir} ...")
    train_df = pd.read_csv(data_dir / "train.csv", usecols=needed)
    val_df = pd.read_csv(data_dir / "val.csv", usecols=needed)
    test_df = pd.read_csv(data_dir / "test.csv", usecols=needed)
    if args.debug_rows > 0:
        train_df = train_df.head(args.debug_rows)
        val_df = val_df.head(max(500, args.debug_rows // 4))
        test_df = test_df.head(max(500, args.debug_rows // 4))
    log(f"train={len(train_df):,}  val={len(val_df):,}  test={len(test_df):,}")
    pos_rate = train_df["readmission_label"].mean()
    log(f"train positive rate: {pos_rate:.4f}")

    # ---- Tokenizer & datasets
    log(f"\nLoading tokenizer '{args.base_model}' ...")
    tok = AutoTokenizer.from_pretrained(args.base_model)

    ds_train = NotesDataset(train_df, tok, head=args.head_tokens,
                            tail=args.tail_tokens, max_length=args.max_length)
    ds_val = NotesDataset(val_df, tok, head=args.head_tokens,
                          tail=args.tail_tokens, max_length=args.max_length)
    ds_test = NotesDataset(test_df, tok, head=args.head_tokens,
                           tail=args.tail_tokens, max_length=args.max_length)

    dl_train = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.num_workers, pin_memory=True,
                          drop_last=False)
    dl_val = DataLoader(ds_val, batch_size=args.eval_batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)
    dl_test = DataLoader(ds_test, batch_size=args.eval_batch_size, shuffle=False,
                         num_workers=args.num_workers, pin_memory=True)

    # ---- Model
    log(f"\nInitializing model ({args.base_model}) ...")
    weights_src = args.bert_weights_path if (args.bert_weights_path
                  and Path(args.bert_weights_path).exists()) else None
    log(f"BERT weights source: {weights_src or args.base_model}")
    model = ClinicalBERTV2(
        args.base_model,
        weights_path=weights_src,
        hidden=args.mlp_hidden,
        dropout=args.dropout,
        n_dropout_samples=args.n_dropout_samples,
    ).to(device)

    if hasattr(model.bert, "gradient_checkpointing_enable"):
        model.bert.gradient_checkpointing_enable()
        log("gradient checkpointing: ON")

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"trainable params: {n_params / 1e6:.2f} M")

    # ---- Optimizer / scheduler
    groups = build_param_groups(model, base_lr=args.base_lr,
                                head_lr=args.head_lr,
                                layer_decay=args.layer_decay,
                                weight_decay=args.weight_decay)
    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)

    steps_per_epoch = max(1, len(dl_train) // args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(args.warmup_ratio * total_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps,
    )
    log(f"total optimizer steps: {total_steps}  warmup: {warmup_steps}")

    # ---- Loss (class-weighted BCE)
    n_pos = int(train_df["readmission_label"].sum())
    n_neg = len(train_df) - n_pos
    pos_weight = torch.tensor(n_neg / max(n_pos, 1), dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    log(f"pos_weight (neg/pos ratio): {pos_weight.item():.3f}")

    # ---- Training loop
    best_auroc = -1.0
    best_epoch = -1
    patience_left = args.patience
    best_state = None
    history = []

    t_start = time.time()
    for ep in range(1, args.epochs + 1):
        log(f"\n----- Epoch {ep}/{args.epochs} -----")
        tr_loss = train_one_epoch(
            model, dl_train, optimizer, scheduler, loss_fn, None, device,
            args.grad_accum, args.max_grad_norm, log,
        )
        v_p, v_y, _, _ = run_inference(model, dl_val, device)
        vm = compute_metrics(v_y, v_p)
        log(f"  train_loss={tr_loss:.4f}  "
            f"val AUROC={vm['auroc']:.4f}  AUPRC={vm['auprc']:.4f}  "
            f"elapsed={time.time() - t_start:.0f}s")
        history.append({"epoch": ep, "train_loss": tr_loss, **{f"val_{k}": v for k, v in vm.items()}})

        if vm["auroc"] > best_auroc + 1e-4:
            best_auroc = vm["auroc"]
            best_epoch = ep
            patience_left = args.patience
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            log(f"  [*] new best val AUROC = {best_auroc:.4f} (epoch {ep})")
        else:
            patience_left -= 1
            log(f"  no improvement; patience left = {patience_left}")
            if patience_left < 0:
                log("  early stopping.")
                break

    log(f"\nBest val AUROC: {best_auroc:.4f} at epoch {best_epoch}")

    if best_state is not None:
        model.load_state_dict(best_state)

    # ---- Final eval
    log("\nRunning final inference on VAL and TEST ...")
    v_p, v_y, v_h, v_s = run_inference(model, dl_val, device)
    t_p, t_y, t_h, t_s = run_inference(model, dl_test, device)

    thr = find_best_threshold(v_y, v_p)
    vm = compute_metrics(v_y, v_p, thr)
    tm = compute_metrics(t_y, t_p, thr)

    log("\nVAL metrics:")
    for k, vv in vm.items():
        log(f"  {k:20s} = {vv:.4f}")
    log("\nTEST metrics:")
    for k, vv in tm.items():
        log(f"  {k:20s} = {vv:.4f}")

    # ---- Save artifacts
    rows = []
    for y, p, h, s in zip(v_y, v_p, v_h, v_s):
        rows.append({
            "model": "clinicalbert_v2", "split": "validation",
            "subject_id": int(s), "hadm_id": int(h),
            "readmission_label": int(y),
            "readmission_probability": float(p),
            "readmission_prediction": int(p >= thr),
        })
    for y, p, h, s in zip(t_y, t_p, t_h, t_s):
        rows.append({
            "model": "clinicalbert_v2", "split": "test",
            "subject_id": int(s), "hadm_id": int(h),
            "readmission_label": int(y),
            "readmission_probability": float(p),
            "readmission_prediction": int(p >= thr),
        })
    pd.DataFrame(rows).to_csv(out_dir / "predictions.csv", index=False)
    log(f"\nwrote {out_dir / 'predictions.csv'}")

    pd.DataFrame([{"split": "validation", **vm},
                  {"split": "test", **tm}]).to_csv(out_dir / "metrics.csv", index=False)
    log(f"wrote {out_dir / 'metrics.csv'}")

    with (out_dir / "metrics.json").open("w") as f:
        json.dump({"val": vm, "test": tm, "best_epoch": best_epoch,
                   "best_val_auroc": best_auroc, "history": history,
                   "threshold": thr, "args": vars(args)}, f, indent=2)
    log(f"wrote {out_dir / 'metrics.json'}")

    torch.save({
        "model_state_dict": model.state_dict(),
        "args": vars(args),
        "best_val_auroc": best_auroc,
        "threshold": thr,
    }, out_dir / "best_model.pt")
    log(f"wrote {out_dir / 'best_model.pt'}")

    log("\nDone.")
    log(f"Total elapsed: {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
