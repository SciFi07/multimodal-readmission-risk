"""
train_clinicalbert_v2b.py

Minimal-change ClinicalBERT v2b: HEAD+TAIL truncation only.

Vs original step10:
    ONLY change is tokenization (head 128 + tail 382 instead of head 510).
    Same single-linear classifier head.
    Same LR (2e-5), same 4 epochs.
    Same class-weighted BCE loss.
    No MLP head, no multi-sample dropout, no LLRD.

Saves to: outputs/step10_v2b_clinicalbert/predictions.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, \
    get_linear_schedule_with_warmup


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
LOCAL_BERT = (PROJECT_ROOT / "outputs" / "step10_clinicalbert"
              / "_resolved_bioclinicalbert_source")
DEFAULT_OUT = PROJECT_ROOT / "outputs" / "step10_v2b_clinicalbert"


class Log:
    def __init__(self, p): self.p = p; self.p.write_text("")
    def __call__(self, m=""):
        print(m, flush=True)
        with self.p.open("a") as f: f.write(str(m) + "\n")


def head_tail_encode(text, tok, head, tail, max_len):
    cls = tok.cls_token_id; sep = tok.sep_token_id; pad = tok.pad_token_id
    ids = tok.encode(str(text), add_special_tokens=False, truncation=False)
    if len(ids) <= head + tail:
        core = ids
    else:
        core = ids[:head] + ids[-tail:]
    block = [cls] + core + [sep]
    if len(block) > max_len:
        block = block[:max_len - 1] + [sep]
    attn = [1] * len(block)
    pad_len = max_len - len(block)
    block += [pad] * pad_len
    attn += [0] * pad_len
    return block, attn


class NotesDataset(Dataset):
    def __init__(self, df, tok, *, head, tail, max_len):
        self.texts = df["cleaned_text"].astype(str).tolist()
        self.labels = df["readmission_label"].astype(int).values
        self.hadm = df["hadm_id"].astype("int64").values
        self.subj = df["subject_id"].astype("int64").values
        self.tok = tok; self.head = head; self.tail = tail; self.max_len = max_len

    def __len__(self): return len(self.texts)

    def __getitem__(self, idx):
        ids, attn = head_tail_encode(self.texts[idx], self.tok,
                                     self.head, self.tail, self.max_len)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "label": torch.tensor(self.labels[idx], dtype=torch.float32),
            "hadm_id": int(self.hadm[idx]),
            "subject_id": int(self.subj[idx]),
        }


def metrics(y, p, t=0.5):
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
def infer(model, loader, device):
    model.eval()
    ps, ys, hs, ss = [], [], [], []
    for batch in loader:
        ids = batch["input_ids"].to(device, non_blocking=True)
        mk = batch["attention_mask"].to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(input_ids=ids, attention_mask=mk).logits.squeeze(-1)
        ps.append(torch.sigmoid(logits.float()).cpu().numpy())
        ys.append(batch["label"].numpy())
        hs.append(np.array(batch["hadm_id"]))
        ss.append(np.array(batch["subject_id"]))
    return (np.concatenate(ps), np.concatenate(ys),
            np.concatenate(hs), np.concatenate(ss))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer", default="emilyalsentzer/Bio_ClinicalBERT")
    p.add_argument("--bert-weights", default=str(LOCAL_BERT))
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p.add_argument("--out-dir", default=str(DEFAULT_OUT))
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--head-tokens", type=int, default=128)
    p.add_argument("--tail-tokens", type=int, default=382)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--patience", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=4)
    return p.parse_args()


def set_seed(s):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def main():
    a = parse_args()
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    log = Log(out_dir / "training_log.txt")
    log("=" * 70)
    log("ClinicalBERT v2b — head+tail ONLY (clean isolated change)")
    log("=" * 70)
    log(json.dumps(vars(a), indent=2))

    if not torch.cuda.is_available():
        log("FATAL no CUDA"); sys.exit(1)
    device = torch.device("cuda")
    log(f"device: {torch.cuda.get_device_name(0)}")
    set_seed(a.seed)

    needed = ["hadm_id", "subject_id", "cleaned_text", "readmission_label"]
    train_df = pd.read_csv(Path(a.data_dir) / "train.csv", usecols=needed)
    val_df = pd.read_csv(Path(a.data_dir) / "val.csv", usecols=needed)
    test_df = pd.read_csv(Path(a.data_dir) / "test.csv", usecols=needed)
    log(f"train={len(train_df):,} val={len(val_df):,} test={len(test_df):,}")

    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    weights = a.bert_weights if Path(a.bert_weights).exists() else a.tokenizer
    log(f"loading model weights from {weights}")
    model = AutoModelForSequenceClassification.from_pretrained(
        weights, num_labels=1, problem_type="single_label_classification",
    ).to(device)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        log("gradient checkpointing: ON")

    ds_train = NotesDataset(train_df, tok, head=a.head_tokens,
                            tail=a.tail_tokens, max_len=a.max_length)
    ds_val = NotesDataset(val_df, tok, head=a.head_tokens,
                          tail=a.tail_tokens, max_len=a.max_length)
    ds_test = NotesDataset(test_df, tok, head=a.head_tokens,
                           tail=a.tail_tokens, max_len=a.max_length)

    dl_train = DataLoader(ds_train, batch_size=a.batch_size, shuffle=True,
                          num_workers=a.num_workers, pin_memory=True)
    dl_val = DataLoader(ds_val, batch_size=a.eval_batch_size, shuffle=False,
                        num_workers=a.num_workers, pin_memory=True)
    dl_test = DataLoader(ds_test, batch_size=a.eval_batch_size, shuffle=False,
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

    n_pos = int(train_df["readmission_label"].sum())
    n_neg = len(train_df) - n_pos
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
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        log(f"\n----- Epoch {ep}/{a.epochs} -----")
        model.train()
        running = 0.0; nb = 0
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
                    f"elapsed={time.time()-t0:.0f}s")

        v_p, v_y, _, _ = infer(model, dl_val, device)
        vm = metrics(v_y, v_p)
        log(f"  train_loss={running/nb:.4f}  val AUROC={vm['auroc']:.4f}  "
            f"val AUPRC={vm['auprc']:.4f}  elapsed={time.time()-t0:.0f}s")
        history.append({"epoch": ep, "train_loss": running/nb, **{f"val_{k}": v for k, v in vm.items()}})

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

    log("\nFinal inference...")
    v_p, v_y, v_h, v_s = infer(model, dl_val, device)
    t_p, t_y, t_h, t_s = infer(model, dl_test, device)
    thr = best_threshold(v_y, v_p)
    vm = metrics(v_y, v_p, thr); tm = metrics(t_y, t_p, thr)
    log("VAL:");  [log(f"  {k:20s} = {v:.4f}") for k, v in vm.items()]
    log("TEST:"); [log(f"  {k:20s} = {v:.4f}") for k, v in tm.items()]

    rows = []
    for y, p, h, s in zip(v_y, v_p, v_h, v_s):
        rows.append({"model": "clinicalbert_v2b", "split": "validation",
                     "subject_id": int(s), "hadm_id": int(h),
                     "readmission_label": int(y),
                     "readmission_probability": float(p),
                     "readmission_prediction": int(p >= thr)})
    for y, p, h, s in zip(t_y, t_p, t_h, t_s):
        rows.append({"model": "clinicalbert_v2b", "split": "test",
                     "subject_id": int(s), "hadm_id": int(h),
                     "readmission_label": int(y),
                     "readmission_probability": float(p),
                     "readmission_prediction": int(p >= thr)})
    pd.DataFrame(rows).to_csv(out_dir / "predictions.csv", index=False)
    pd.DataFrame([{"split": "validation", **vm}, {"split": "test", **tm}]
                 ).to_csv(out_dir / "metrics.csv", index=False)
    with (out_dir / "metrics.json").open("w") as f:
        json.dump({"val": vm, "test": tm, "best_epoch": best_epoch,
                   "best_val_auroc": best_auc, "history": history,
                   "threshold": thr, "args": vars(a)}, f, indent=2)
    torch.save({"model_state_dict": model.state_dict(),
                "args": vars(a), "threshold": thr}, out_dir / "best_model.pt")
    log("\nDone.")
    log(f"Total elapsed: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
