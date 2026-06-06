"""
train_clinicalbert_sliding_train.py

Fine-tune ClinicalBERT with SLIDING-WINDOW TRAINING:
    - Each training sample is a RANDOM 512-token window from anywhere in
      the note. Different window per epoch -> the model learns to predict
      readmission from ANY 512-token segment.
    - At inference, run multiple windows per note and pool the
      probabilities (trim-mean of sigmoids).

Warm-started from the existing Step 10 best_model (so we don't waste the
prior learning).

Saves to: outputs/step12_clinicalbert_sliding_train/predictions.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_INIT = PROJECT_ROOT / "outputs" / "step10_clinicalbert" / "best_model"
DEFAULT_OUT = PROJECT_ROOT / "outputs" / "step12_clinicalbert_sliding_train"


class Log:
    def __init__(self, p): self.p = p; self.p.write_text("")
    def __call__(self, m=""):
        print(m, flush=True)
        with self.p.open("a") as f: f.write(str(m) + "\n")


# --------------------------------------------------------------------------
def encode_window(token_ids, start, window, cls_id, sep_id, pad_id):
    inner = window - 2
    body = token_ids[start:start + inner]
    block = [cls_id] + list(body) + [sep_id]
    attn = [1] * len(block)
    if len(block) < window:
        block = block + [pad_id] * (window - len(block))
        attn = attn + [0] * (window - len(attn))
    return block, attn


class SlidingTrainDataset(Dataset):
    """Each __getitem__ returns a RANDOM 512-token window from the note."""
    def __init__(self, df, tokenizer, *, window, seed=0):
        self.tokenizer = tokenizer
        self.window = window
        self.cls = tokenizer.cls_token_id
        self.sep = tokenizer.sep_token_id
        self.pad = tokenizer.pad_token_id

        # Pre-tokenize all texts (they fit in memory: 147K rows ~ 1.5 GB ints)
        self.token_lists = []
        for t in df["cleaned_text"].astype(str).tolist():
            ids = tokenizer.encode(str(t), add_special_tokens=False, truncation=False)
            self.token_lists.append(ids)
        self.labels = df["readmission_label"].astype(int).values
        self.hadm = df["hadm_id"].astype("int64").values
        self.subj = df["subject_id"].astype("int64").values

        # Per-worker RNG seed (different windows per epoch)
        self._epoch_seed = seed

    def set_epoch(self, ep: int):
        self._epoch_seed = ep

    def __len__(self):
        return len(self.token_lists)

    def __getitem__(self, idx):
        ids = self.token_lists[idx]
        inner = self.window - 2
        # Random window: deterministic per (epoch, idx) for reproducibility
        rng = np.random.default_rng((self._epoch_seed * 0x9E3779B97F4A7C15
                                     + idx) & 0xFFFFFFFFFFFFFFFF)
        if len(ids) <= inner:
            start = 0
        else:
            start = int(rng.integers(0, len(ids) - inner + 1))
        block, attn = encode_window(ids, start, self.window,
                                    self.cls, self.sep, self.pad)
        return {
            "input_ids": torch.tensor(block, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "label": torch.tensor(self.labels[idx], dtype=torch.float32),
        }


class SlidingInferDataset(Dataset):
    """Each note expanded to up to `max_windows` deterministic windows.
    __getitem__ returns one chunk; we'll re-aggregate by row in inference."""
    def __init__(self, df, tokenizer, *, window, stride, max_windows):
        cls = tokenizer.cls_token_id; sep = tokenizer.sep_token_id
        pad = tokenizer.pad_token_id
        self.window = window

        chunks = []           # (input_ids, attn_mask)
        owner = []            # row index
        labels = df["readmission_label"].astype(int).values
        hadm = df["hadm_id"].astype("int64").values
        subj = df["subject_id"].astype("int64").values

        inner = window - 2
        for i, t in enumerate(df["cleaned_text"].astype(str).tolist()):
            ids = tokenizer.encode(str(t), add_special_tokens=False, truncation=False)
            if not ids:
                starts = [0]
            else:
                starts = list(range(0, max(1, len(ids) - inner + stride), stride))
                if not starts: starts = [0]
                if len(starts) > max_windows:
                    if max_windows == 1:
                        starts = [starts[0]]
                    else:
                        head = 0; tail = len(starts) - 1
                        interior = max_windows - 2
                        if interior <= 0:
                            starts = [starts[head], starts[tail]]
                        else:
                            step = (tail - head) / (interior + 1)
                            mid = [starts[int(round(head + step * (k + 1)))]
                                   for k in range(interior)]
                            starts = sorted(set([starts[head]] + mid + [starts[tail]]))
            for s in starts:
                block, attn = encode_window(ids, s, window, cls, sep, pad)
                chunks.append((block, attn))
                owner.append(i)

        self.chunks = chunks
        self.owner = np.asarray(owner, dtype=np.int64)
        self.labels = labels
        self.hadm = hadm
        self.subj = subj
        self.n_rows = len(df)

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, idx):
        b, a = self.chunks[idx]
        return {
            "input_ids": torch.tensor(b, dtype=torch.long),
            "attention_mask": torch.tensor(a, dtype=torch.long),
            "owner": int(self.owner[idx]),
        }


def metrics(y, p, t):
    yp = (p >= t).astype(int)
    return {
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
        "accuracy": float(accuracy_score(y, yp)),
        "f1": float(f1_score(y, yp, zero_division=0)),
        "precision": float(precision_score(y, yp, zero_division=0)),
        "recall": float(recall_score(y, yp, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, yp)),
        "threshold": float(t),
    }


def best_threshold(y, p):
    ts = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 99)))
    bt, bf = 0.5, -1.0
    for t in ts:
        f = f1_score(y, (p >= t).astype(int), zero_division=0)
        if f > bf: bf, bt = f, float(t)
    return bt


@torch.no_grad()
def run_inference(model, ds: SlidingInferDataset, device, batch_size, log):
    model.eval()
    chunk_probs = np.zeros(len(ds), dtype=float)
    n = len(ds)
    t0 = time.time()
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        batch = [ds[i] for i in range(s, e)]
        ids = torch.stack([b["input_ids"] for b in batch]).to(device, non_blocking=True)
        mk = torch.stack([b["attention_mask"] for b in batch]).to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(input_ids=ids, attention_mask=mk).logits.squeeze(-1)
        chunk_probs[s:e] = torch.sigmoid(logits.float()).cpu().numpy()
        if (s // batch_size) % 200 == 0:
            log(f"    {e:,}/{n:,} chunks  elapsed={time.time()-t0:.0f}s")

    # Trim-mean pool per row
    per_row = [[] for _ in range(ds.n_rows)]
    for ci, oi in enumerate(ds.owner):
        per_row[int(oi)].append(chunk_probs[ci])
    pooled = np.empty(ds.n_rows, dtype=float)
    for i, ps in enumerate(per_row):
        a = np.asarray(ps, dtype=float)
        if a.size == 0:
            pooled[i] = 0.5
        elif a.size <= 2:
            pooled[i] = a.mean()
        else:
            s = np.sort(a)
            pooled[i] = s[1:-1].mean()
    return pooled


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--init-from", default=str(DEFAULT_INIT),
                   help="Warm-start from this fine-tuned model dir.")
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p.add_argument("--out-dir", default=str(DEFAULT_OUT))
    p.add_argument("--window", type=int, default=512)
    p.add_argument("--stride", type=int, default=384)
    p.add_argument("--max-windows", type=int, default=4)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-5,
                   help="Lower than initial training (we're fine-tuning a fine-tune).")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--patience", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--debug-rows", type=int, default=0)
    return p.parse_args()


def main():
    a = parse_args()
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    log = Log(out_dir / "training_log.txt")
    log("=" * 70)
    log("ClinicalBERT — sliding-window TRAINING (random 512-tok windows)")
    log("=" * 70)
    log(json.dumps(vars(a), indent=2))

    if not torch.cuda.is_available():
        log("FATAL no CUDA"); sys.exit(1)
    device = torch.device("cuda")
    log(f"device: {torch.cuda.get_device_name(0)}")

    import random
    random.seed(a.seed); np.random.seed(a.seed)
    torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)

    needed = ["hadm_id", "subject_id", "cleaned_text", "readmission_label"]
    log("\nloading data ...")
    train = pd.read_csv(Path(a.data_dir) / "train.csv", usecols=needed)
    val = pd.read_csv(Path(a.data_dir) / "val.csv", usecols=needed)
    test = pd.read_csv(Path(a.data_dir) / "test.csv", usecols=needed)
    if a.debug_rows > 0:
        train = train.head(a.debug_rows)
        val = val.head(min(2000, len(val)))
        test = test.head(min(2000, len(test)))
    log(f"train={len(train):,} val={len(val):,} test={len(test):,}")

    log(f"\nloading model from {a.init_from} (warm start) ...")
    tok = AutoTokenizer.from_pretrained(a.init_from)
    model = AutoModelForSequenceClassification.from_pretrained(a.init_from).to(device)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        log("gradient checkpointing: ON")

    log("\nbuilding datasets (pre-tokenizing all texts) ...")
    t0 = time.time()
    ds_train = SlidingTrainDataset(train, tok, window=a.window, seed=0)
    log(f"  train pre-tok done ({time.time()-t0:.0f}s)")
    ds_val = SlidingInferDataset(val, tok, window=a.window,
                                  stride=a.stride, max_windows=a.max_windows)
    log(f"  val: {len(val):,} rows -> {len(ds_val):,} chunks "
        f"(avg {len(ds_val)/max(len(val),1):.2f})")
    ds_test = SlidingInferDataset(test, tok, window=a.window,
                                    stride=a.stride, max_windows=a.max_windows)
    log(f"  test: {len(test):,} rows -> {len(ds_test):,} chunks "
        f"(avg {len(ds_test)/max(len(test),1):.2f})")

    dl_train = DataLoader(ds_train, batch_size=a.batch_size, shuffle=True,
                          num_workers=a.num_workers, pin_memory=True)

    no_decay = ("bias", "LayerNorm.weight")
    grouped = [
        {"params": [p for n, p in model.named_parameters()
                    if not any(nd in n for nd in no_decay)],
         "weight_decay": a.weight_decay},
        {"params": [p for n, p in model.named_parameters()
                    if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(grouped, lr=a.lr, betas=(0.9, 0.999), eps=1e-8)

    n_pos = int(train["readmission_label"].sum())
    n_neg = len(train) - n_pos
    pos_weight = torch.tensor(n_neg / max(n_pos, 1), dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    log(f"pos_weight = {pos_weight.item():.3f}")

    total_steps = len(dl_train) * a.epochs
    warmup = int(a.warmup_ratio * total_steps)
    sched = get_linear_schedule_with_warmup(opt, num_warmup_steps=warmup,
                                            num_training_steps=total_steps)

    best_auc = -1.0; best_epoch = -1
    best_state = None; patience = a.patience
    history = []
    t_start = time.time()

    for ep in range(1, a.epochs + 1):
        log(f"\n----- Epoch {ep}/{a.epochs} -----")
        ds_train.set_epoch(ep)
        model.train()
        running = 0.0; nb = 0
        ep_start = time.time()
        for step, b in enumerate(dl_train):
            ids = b["input_ids"].to(device, non_blocking=True)
            mk = b["attention_mask"].to(device, non_blocking=True)
            yb = b["label"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(input_ids=ids, attention_mask=mk).logits.squeeze(-1)
                loss = loss_fn(out, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.max_grad_norm)
            opt.step(); sched.step()
            running += loss.item(); nb += 1
            if (step + 1) % 200 == 0:
                log(f"  step {step+1:>6d}/{len(dl_train):<6d}  "
                    f"loss={running/nb:.4f}  lr={opt.param_groups[0]['lr']:.2e}  "
                    f"epoch_elapsed={time.time()-ep_start:.0f}s")

        log(f"  evaluating on val (sliding-window inference)...")
        v_p = run_inference(model, ds_val, device, a.eval_batch_size, log)
        v_y = ds_val.labels
        vm = metrics(v_y, v_p, 0.5)
        log(f"  train_loss={running/nb:.4f}  val AUROC={vm['auroc']:.4f}  "
            f"val AUPRC={vm['auprc']:.4f}  total_elapsed={time.time()-t_start:.0f}s")
        history.append({"epoch": ep, "train_loss": running/nb,
                        **{f"val_{k}": v for k, v in vm.items()}})

        if vm["auroc"] > best_auc + 1e-4:
            best_auc = vm["auroc"]; best_epoch = ep
            patience = a.patience
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            log(f"  [*] new best val AUROC = {best_auc:.4f}")
        else:
            patience -= 1
            log(f"  no improvement; patience left = {patience}")
            if patience < 0:
                log("  early stopping."); break

    log(f"\nBest val AUROC = {best_auc:.4f} (epoch {best_epoch})")
    if best_state is not None:
        model.load_state_dict(best_state)

    log("\nFinal inference (val + test, sliding window) ...")
    v_p = run_inference(model, ds_val, device, a.eval_batch_size, log)
    t_p = run_inference(model, ds_test, device, a.eval_batch_size, log)
    v_y = ds_val.labels; t_y = ds_test.labels
    thr = best_threshold(v_y, v_p)
    vm = metrics(v_y, v_p, thr); tm = metrics(t_y, t_p, thr)
    log("VAL:");  [log(f"  {k:20s} = {v:.4f}") for k, v in vm.items()]
    log("TEST:"); [log(f"  {k:20s} = {v:.4f}") for k, v in tm.items()]

    rows = []
    for sid, hid, lbl, p in zip(ds_val.subj, ds_val.hadm, v_y, v_p):
        rows.append({"model": "clinicalbert_sliding_train", "split": "validation",
                     "subject_id": int(sid), "hadm_id": int(hid),
                     "readmission_label": int(lbl),
                     "readmission_probability": float(p),
                     "readmission_prediction": int(p >= thr)})
    for sid, hid, lbl, p in zip(ds_test.subj, ds_test.hadm, t_y, t_p):
        rows.append({"model": "clinicalbert_sliding_train", "split": "test",
                     "subject_id": int(sid), "hadm_id": int(hid),
                     "readmission_label": int(lbl),
                     "readmission_probability": float(p),
                     "readmission_prediction": int(p >= thr)})
    pd.DataFrame(rows).to_csv(out_dir / "predictions.csv", index=False)
    pd.DataFrame([{"split": "validation", **vm},
                  {"split": "test", **tm}]).to_csv(out_dir / "metrics.csv", index=False)
    with (out_dir / "metrics.json").open("w") as f:
        json.dump({"val": vm, "test": tm, "best_epoch": best_epoch,
                   "best_val_auroc": best_auc, "history": history,
                   "threshold": thr, "args": vars(a)}, f, indent=2)
    torch.save({"model_state_dict": model.state_dict(),
                "args": vars(a), "threshold": thr}, out_dir / "best_model.pt")
    log("\nDone.")
    log(f"Total elapsed: {(time.time()-t_start)/60:.1f} min")


if __name__ == "__main__":
    main()
