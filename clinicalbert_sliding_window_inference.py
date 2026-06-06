"""
clinicalbert_sliding_window_inference.py

Run inference of the *already-trained* Step 10 ClinicalBERT over the full
length of each note via sliding 512-token windows, then pool the chunk
probabilities back to a single per-admission probability.

Why: the original training used head-only 512-token truncation, but the
median note is ~941 tokens — half the document is unseen.  Sliding-window
inference exposes the trained model to the rest of the text without any
retraining, producing a different (and complementary) view of the data.

Pooling: trim-mean of chunk-level sigmoids, with a fallback to max for
short notes (single chunk).

Output: outputs/step10_sliding_clinicalbert/predictions.csv
        in the same schema as other base predictions.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_BEST = PROJECT_ROOT / "outputs" / "step10_clinicalbert" / "best_model"
OUT_DIR = PROJECT_ROOT / "outputs" / "step10_sliding_clinicalbert"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", default=str(DEFAULT_BEST))
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p.add_argument("--out-dir", default=str(OUT_DIR))
    p.add_argument("--window", type=int, default=512)
    p.add_argument("--stride", type=int, default=384,
                   help="overlap = window - stride; 384 stride => 128-tok overlap")
    p.add_argument("--max-windows", type=int, default=4,
                   help="cap windows per note to limit cost")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--debug-rows", type=int, default=0)
    p.add_argument("--pool", choices=["mean", "max", "trim_mean", "topk_mean"],
                   default="trim_mean")
    return p.parse_args()


class Log:
    def __init__(self, p): self.p = p; self.p.write_text("")
    def __call__(self, m=""):
        print(m, flush=True)
        with self.p.open("a") as f: f.write(str(m) + "\n")


def chunk_one(ids, window, stride, max_windows, cls_id, sep_id, pad_id):
    """Return list of [input_ids, attn_mask] pairs of length `window` for one note."""
    inner = window - 2  # leave room for [CLS], [SEP]
    chunks = []
    if not ids:
        body = []
        block = [cls_id, sep_id]
        m = [1, 1] + [0] * (window - 2)
        block += [pad_id] * (window - 2)
        chunks.append((block, m))
        return chunks

    starts = list(range(0, max(1, len(ids) - inner + stride), stride))
    if not starts:
        starts = [0]
    if len(starts) > max_windows:
        # spread evenly: head, tail, and uniform interior
        if max_windows == 1:
            keep = [starts[0]]
        else:
            head_idx = 0
            tail_idx = len(starts) - 1
            interior = max_windows - 2
            if interior <= 0:
                keep = [starts[head_idx], starts[tail_idx]]
            else:
                step = (tail_idx - head_idx) / (interior + 1)
                middle = [starts[int(round(head_idx + step * (i + 1)))]
                          for i in range(interior)]
                keep = [starts[head_idx]] + middle + [starts[tail_idx]]
        starts = sorted(set(keep))

    for s in starts:
        body = ids[s:s + inner]
        block = [cls_id] + body + [sep_id]
        attn = [1] * len(block)
        if len(block) < window:
            block = block + [pad_id] * (window - len(block))
            attn = attn + [0] * (window - len(attn))
        else:
            block = block[:window]
            attn = attn[:window]
        chunks.append((block, attn))
    return chunks


def pool_probs(arr: np.ndarray, kind: str) -> float:
    arr = np.asarray(arr, dtype=float)
    if arr.size == 0:
        return 0.5
    if arr.size == 1:
        return float(arr[0])
    if kind == "mean":
        return float(arr.mean())
    if kind == "max":
        return float(arr.max())
    if kind == "trim_mean":
        if arr.size <= 2:
            return float(arr.mean())
        s = np.sort(arr)
        return float(s[1:-1].mean())
    if kind == "topk_mean":
        k = max(1, arr.size // 2)
        return float(np.sort(arr)[-k:].mean())
    return float(arr.mean())


@torch.no_grad()
def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = Log(out_dir / "inference_log.txt")

    log("=" * 70)
    log("ClinicalBERT — sliding-window inference")
    log("=" * 70)
    log(json.dumps(vars(args), indent=2))

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required.")
    device = torch.device("cuda")
    log(f"device: {torch.cuda.get_device_name(0)}")

    log(f"\nloading tokenizer + model from {args.model_dir}")
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)
    model = model.to(device).eval()

    cls_id = tok.cls_token_id
    sep_id = tok.sep_token_id
    pad_id = tok.pad_token_id

    inner = args.window - 2

    needed = ["hadm_id", "subject_id", "cleaned_text", "readmission_label"]
    splits = {
        "validation": pd.read_csv(Path(args.data_dir) / "val.csv", usecols=needed),
        "test": pd.read_csv(Path(args.data_dir) / "test.csv", usecols=needed),
    }
    if args.debug_rows > 0:
        splits = {s: df.head(args.debug_rows) for s, df in splits.items()}

    all_rows = []
    metrics_summary = {}

    for split_name, df in splits.items():
        log(f"\n--- {split_name}: {len(df):,} admissions ---")
        # Pre-tokenize all texts and build a flat list of (row_idx, chunk_idx, ids, mask)
        # to enable batched GPU forward.
        flat_ids, flat_masks, flat_owner = [], [], []
        chunk_count_per_row = []
        t0 = time.time()
        texts = df["cleaned_text"].astype(str).tolist()
        for i, text in enumerate(texts):
            ids = tok.encode(text, add_special_tokens=False, truncation=False)
            chunks = chunk_one(ids, args.window, args.stride, args.max_windows,
                               cls_id, sep_id, pad_id)
            chunk_count_per_row.append(len(chunks))
            for (b, m) in chunks:
                flat_ids.append(b); flat_masks.append(m); flat_owner.append(i)
            if (i + 1) % 5000 == 0:
                log(f"  tokenized {i + 1:,}/{len(df):,}  "
                    f"elapsed={time.time() - t0:.1f}s")
        log(f"  total chunks: {len(flat_ids):,}  "
            f"avg {len(flat_ids) / max(len(df), 1):.2f} per note  "
            f"max chunks per row capped at {args.max_windows}")

        n_chunks = len(flat_ids)
        chunk_probs = np.zeros(n_chunks, dtype=float)

        ids_tensor = torch.tensor(flat_ids, dtype=torch.long, pin_memory=True)
        mask_tensor = torch.tensor(flat_masks, dtype=torch.long, pin_memory=True)

        log(f"  running GPU inference (batch={args.batch_size}) ...")
        t1 = time.time()
        for s in range(0, n_chunks, args.batch_size):
            e = min(s + args.batch_size, n_chunks)
            ib = ids_tensor[s:e].to(device, non_blocking=True)
            mb = mask_tensor[s:e].to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(input_ids=ib, attention_mask=mb).logits.squeeze(-1)
            chunk_probs[s:e] = torch.sigmoid(logits.float()).cpu().numpy()
            if (s // args.batch_size) % 100 == 0:
                done = e
                log(f"    {done:,}/{n_chunks:,} chunks  "
                    f"elapsed={time.time() - t1:.1f}s")

        # Pool per-row
        owner = np.asarray(flat_owner)
        per_row = [[] for _ in range(len(df))]
        for ci, oi in enumerate(owner):
            per_row[int(oi)].append(chunk_probs[ci])

        pooled = np.array([pool_probs(np.array(ps), args.pool) for ps in per_row])
        y = df["readmission_label"].astype(int).values

        auroc = float(roc_auc_score(y, pooled))
        auprc = float(average_precision_score(y, pooled))
        log(f"  {split_name} AUROC = {auroc:.4f}  AUPRC = {auprc:.4f}")
        metrics_summary[split_name] = {"auroc": auroc, "auprc": auprc}

        for sub_id, hadm_id, label, p in zip(
            df["subject_id"].astype("int64").values,
            df["hadm_id"].astype("int64").values,
            y, pooled,
        ):
            all_rows.append({
                "model": "clinicalbert_sliding",
                "split": split_name,
                "subject_id": int(sub_id),
                "hadm_id": int(hadm_id),
                "readmission_label": int(label),
                "readmission_probability": float(p),
                "readmission_prediction": int(p >= 0.5),
            })

    pd.DataFrame(all_rows).to_csv(out_dir / "predictions.csv", index=False)
    log(f"\nwrote {out_dir / 'predictions.csv'}")
    with (out_dir / "metrics.json").open("w") as f:
        json.dump({"args": vars(args), **metrics_summary}, f, indent=2)
    log(f"wrote {out_dir / 'metrics.json'}")

    log("\nDone.")


if __name__ == "__main__":
    main()
