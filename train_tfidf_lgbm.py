"""
train_tfidf_lgbm.py

Fit TF-IDF (1+2 grams) on train, transform val/test, train LightGBM
on the sparse matrix.  Adds a NEW base model based on a feature paradigm
not yet represented (linear-text + non-linear classifier).

Output:
    outputs/step12_tfidf_lgbm/predictions.csv
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    f1_score, precision_score, recall_score, roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
OUT_DIR = PROJECT_ROOT / "outputs" / "step12_tfidf_lgbm"
OUT_DIR.mkdir(parents=True, exist_ok=True)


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


def main():
    log_path = OUT_DIR / "training_log.txt"
    log_path.write_text("")
    def log(m=""):
        print(m, flush=True)
        with log_path.open("a") as f: f.write(str(m) + "\n")

    log("TF-IDF + LightGBM"); log("=" * 50)

    needed = ["hadm_id", "subject_id", "cleaned_text", "readmission_label"]
    log("loading data ...")
    train = pd.read_csv(DATA_DIR / "train.csv", usecols=needed)
    val = pd.read_csv(DATA_DIR / "val.csv", usecols=needed)
    test = pd.read_csv(DATA_DIR / "test.csv", usecols=needed)
    log(f"train={len(train):,} val={len(val):,} test={len(test):,}")

    t0 = time.time()
    log("\nfitting TF-IDF (1+2 grams, max_features=50000) ...")
    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=50000,
        min_df=5,
        max_df=0.95,
        sublinear_tf=True,
        strip_accents="unicode",
    )
    Xtr = vec.fit_transform(train["cleaned_text"].astype(str))
    log(f"  vocab size: {len(vec.vocabulary_):,}  fit_time={time.time()-t0:.0f}s")
    Xva = vec.transform(val["cleaned_text"].astype(str))
    Xte = vec.transform(test["cleaned_text"].astype(str))
    log(f"  shapes: Xtr={Xtr.shape}  Xva={Xva.shape}  Xte={Xte.shape}")
    log(f"  Xtr nnz/row: {Xtr.nnz / Xtr.shape[0]:.0f}  total: {Xtr.nnz:,}")

    ytr = train["readmission_label"].astype(int).values
    yva = val["readmission_label"].astype(int).values
    yte = test["readmission_label"].astype(int).values
    n_pos = int(ytr.sum()); n_neg = len(ytr) - n_pos
    spw = n_neg / max(n_pos, 1)

    log(f"\nTraining LightGBM on sparse TF-IDF (scale_pos_weight={spw:.3f}) ...")
    params = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "max_depth": -1,
        "min_data_in_leaf": 200,
        "feature_fraction": 0.4,
        "bagging_fraction": 0.85,
        "bagging_freq": 5,
        "lambda_l1": 0.1,
        "lambda_l2": 1.0,
        "scale_pos_weight": spw,
        "verbosity": -1,
        "seed": 42,
        "n_jobs": 8,
    }
    dtrain = lgb.Dataset(Xtr, label=ytr)
    dval = lgb.Dataset(Xva, label=yva, reference=dtrain)
    booster = lgb.train(
        params, dtrain,
        num_boost_round=2000,
        valid_sets=[dtrain, dval], valid_names=["train", "val"],
        callbacks=[lgb.early_stopping(stopping_rounds=80, verbose=False),
                   lgb.log_evaluation(period=100)],
    )
    log(f"  best_iter={booster.best_iteration}  "
        f"best val_auc={booster.best_score['val']['auc']:.4f}")

    pv = booster.predict(Xva, num_iteration=booster.best_iteration)
    pt = booster.predict(Xte, num_iteration=booster.best_iteration)
    thr = best_threshold(yva, pv)
    vm = metrics(yva, pv, thr); tm = metrics(yte, pt, thr)
    log("\nVAL:");  [log(f"  {k:20s} = {v:.4f}") for k, v in vm.items()]
    log("\nTEST:"); [log(f"  {k:20s} = {v:.4f}") for k, v in tm.items()]

    rows = []
    for split_name, df, y, p in [("validation", val, yva, pv),
                                   ("test", test, yte, pt)]:
        for sid, hid, lbl, prob in zip(
            df["subject_id"].astype("int64").values,
            df["hadm_id"].astype("int64").values,
            y, p,
        ):
            rows.append({"model": "tfidf_lgbm", "split": split_name,
                         "subject_id": int(sid), "hadm_id": int(hid),
                         "readmission_label": int(lbl),
                         "readmission_probability": float(prob),
                         "readmission_prediction": int(prob >= thr)})
    pd.DataFrame(rows).to_csv(OUT_DIR / "predictions.csv", index=False)
    pd.DataFrame([{"split": "validation", **vm}, {"split": "test", **tm}]
                 ).to_csv(OUT_DIR / "metrics.csv", index=False)
    booster.save_model(str(OUT_DIR / "lgbm_model.txt"),
                       num_iteration=booster.best_iteration)
    log(f"\nwrote {OUT_DIR / 'predictions.csv'}")
    log("Done.")


if __name__ == "__main__":
    main()
