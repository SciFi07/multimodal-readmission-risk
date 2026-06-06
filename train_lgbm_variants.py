"""
train_lgbm_variants.py

Cheap diversity augmentation. Reuses cached BERT [CLS] embeddings from
outputs/step12_bert_lgbm_fusion/embeddings_*.npy and trains several more
LightGBM bases with different feature subsets / seeds:

    A. text-only LightGBM:     768-d BERT [CLS] embeddings
    B. structured-only LGBM:   28-d structured features
    C. fused-seed-123 LGBM:    same 796-d as fusion, different seed/params

Saves to:
    outputs/step12_bert_lgbm_text_only/predictions.csv
    outputs/step12_bert_lgbm_struct_only/predictions.csv
    outputs/step12_bert_lgbm_seed2/predictions.csv

Run:
    python train_lgbm_variants.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    f1_score, precision_score, recall_score, roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
EMB_DIR = PROJECT_ROOT / "outputs" / "step12_bert_lgbm_fusion"

STRUCTURED_FEATURES = [
    "age", "gender", "length_of_stay", "admission_type",
    "prior_admission_count", "icu_stay_flag",
    "charlson_comorbidity_index", "abnormal_lab_count",
    "creatinine_min", "creatinine_max",
    "hemoglobin_min", "hemoglobin_max",
    "potassium_min", "potassium_max",
    "sodium_min", "sodium_max",
    "platelet_count_min", "platelet_count_max",
    "white_blood_cell_count_min", "white_blood_cell_count_max",
    "glucose_min", "glucose_max",
    "bun_min", "bun_max",
    "prescription_count", "los_log", "prescription_log",
]

ADM_MAP = {"ELECTIVE": 0, "EMERGENCY": 1, "URGENT": 2, "OBSERVATION": 3,
           "DIRECT": 4, "AMBULATORY": 5, "EW EMER.": 1, "EU OBSERVATION": 3}


def _struct(df):
    x = df[STRUCTURED_FEATURES].copy()
    if x["admission_type"].dtype == object:
        x["admission_type"] = (x["admission_type"].astype(str)
                               .map(ADM_MAP).fillna(-1))
    return x.astype(np.float32).fillna(0.0).values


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


def train_lgbm(name, Xtr, ytr, Xva, yva, Xte, yte, params, out_dir, log,
               sub_va, hadm_va, sub_te, hadm_te, model_label):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    log(f"\n=== {name} ===")
    log(f"  feature shape: train={Xtr.shape}  val={Xva.shape}  test={Xte.shape}")
    log(f"  params: {params}")
    dtrain = lgb.Dataset(Xtr, label=ytr)
    dval = lgb.Dataset(Xva, label=yva, reference=dtrain)
    booster = lgb.train(
        params, dtrain,
        num_boost_round=3000,
        valid_sets=[dtrain, dval], valid_names=["train", "val"],
        callbacks=[lgb.early_stopping(stopping_rounds=80, verbose=False),
                   lgb.log_evaluation(period=200)],
    )
    log(f"  best_iter={booster.best_iteration}  "
        f"best_val_auc={booster.best_score['val']['auc']:.4f}")
    pv = booster.predict(Xva, num_iteration=booster.best_iteration)
    pt = booster.predict(Xte, num_iteration=booster.best_iteration)
    thr = best_threshold(yva, pv)
    vm = metrics(yva, pv, thr); tm = metrics(yte, pt, thr)
    log(f"  VAL  auroc={vm['auroc']:.4f}  auprc={vm['auprc']:.4f}")
    log(f"  TEST auroc={tm['auroc']:.4f}  auprc={tm['auprc']:.4f}")

    rows = []
    for s, h, l, p in zip(sub_va, hadm_va, yva, pv):
        rows.append({"model": model_label, "split": "validation",
                     "subject_id": int(s), "hadm_id": int(h),
                     "readmission_label": int(l),
                     "readmission_probability": float(p),
                     "readmission_prediction": int(p >= thr)})
    for s, h, l, p in zip(sub_te, hadm_te, yte, pt):
        rows.append({"model": model_label, "split": "test",
                     "subject_id": int(s), "hadm_id": int(h),
                     "readmission_label": int(l),
                     "readmission_probability": float(p),
                     "readmission_prediction": int(p >= thr)})
    pd.DataFrame(rows).to_csv(out_dir / "predictions.csv", index=False)
    pd.DataFrame([{"split": "validation", **vm},
                  {"split": "test", **tm}]).to_csv(out_dir / "metrics.csv", index=False)
    booster.save_model(str(out_dir / "lgbm_model.txt"),
                       num_iteration=booster.best_iteration)
    log(f"  wrote {out_dir / 'predictions.csv'}")
    return tm


def main():
    log_path = EMB_DIR.parent / "lgbm_variants_log.txt"
    log_path.write_text("")
    def log(m=""):
        print(m, flush=True)
        with log_path.open("a") as f: f.write(str(m) + "\n")

    log("Training cheap LGBM diversity variants (cached embeddings)")
    log("=" * 60)

    needed = (["hadm_id", "subject_id", "readmission_label"] + STRUCTURED_FEATURES)
    train = pd.read_csv(DATA_DIR / "train.csv", usecols=needed)
    val = pd.read_csv(DATA_DIR / "val.csv", usecols=needed)
    test = pd.read_csv(DATA_DIR / "test.csv", usecols=needed)
    log(f"loaded train={len(train):,}  val={len(val):,}  test={len(test):,}")

    emb_train = np.load(EMB_DIR / "embeddings_train.npy")
    emb_val = np.load(EMB_DIR / "embeddings_val.npy")
    emb_test = np.load(EMB_DIR / "embeddings_test.npy")
    log(f"loaded embeddings: train{emb_train.shape}  val{emb_val.shape}  test{emb_test.shape}")

    s_train = _struct(train); s_val = _struct(val); s_test = _struct(test)
    ytr = train["readmission_label"].astype(int).values
    yva = val["readmission_label"].astype(int).values
    yte = test["readmission_label"].astype(int).values

    sub_va = val["subject_id"].astype("int64").values
    hadm_va = val["hadm_id"].astype("int64").values
    sub_te = test["subject_id"].astype("int64").values
    hadm_te = test["hadm_id"].astype("int64").values

    n_pos = int(ytr.sum()); n_neg = len(ytr) - n_pos
    spw = n_neg / max(n_pos, 1)

    # ============ A. text-only ============
    p_a = {"objective": "binary", "metric": "auc", "learning_rate": 0.02,
           "num_leaves": 63, "max_depth": 7, "min_data_in_leaf": 200,
           "feature_fraction": 0.7, "bagging_fraction": 0.85, "bagging_freq": 5,
           "lambda_l1": 0.1, "lambda_l2": 1.0, "scale_pos_weight": spw,
           "verbosity": -1, "seed": 42, "n_jobs": 8}
    train_lgbm("A. text-only (BERT [CLS] 768-d)",
               emb_train, ytr, emb_val, yva, emb_test, yte, p_a,
               PROJECT_ROOT / "outputs" / "step12_bert_lgbm_text_only",
               log, sub_va, hadm_va, sub_te, hadm_te, "bert_lgbm_text_only")

    # ============ B. structured-only ============
    p_b = {"objective": "binary", "metric": "auc", "learning_rate": 0.03,
           "num_leaves": 31, "max_depth": 6, "min_data_in_leaf": 100,
           "feature_fraction": 0.85, "bagging_fraction": 0.85, "bagging_freq": 5,
           "lambda_l1": 0.0, "lambda_l2": 0.5, "scale_pos_weight": spw,
           "verbosity": -1, "seed": 42, "n_jobs": 8}
    train_lgbm("B. structured-only (28-d)",
               s_train, ytr, s_val, yva, s_test, yte, p_b,
               PROJECT_ROOT / "outputs" / "step12_bert_lgbm_struct_only",
               log, sub_va, hadm_va, sub_te, hadm_te, "lgbm_struct_only")

    # ============ C. fused, seed=123, different hyperparams ============
    Xtr = np.hstack([emb_train, s_train])
    Xva = np.hstack([emb_val, s_val])
    Xte = np.hstack([emb_test, s_test])
    p_c = {"objective": "binary", "metric": "auc", "learning_rate": 0.015,
           "num_leaves": 127, "max_depth": 8, "min_data_in_leaf": 150,
           "feature_fraction": 0.6, "bagging_fraction": 0.8, "bagging_freq": 7,
           "lambda_l1": 0.2, "lambda_l2": 2.0, "scale_pos_weight": spw,
           "verbosity": -1, "seed": 123, "n_jobs": 8}
    train_lgbm("C. fused (seed=123, deeper)",
               Xtr, ytr, Xva, yva, Xte, yte, p_c,
               PROJECT_ROOT / "outputs" / "step12_bert_lgbm_seed2",
               log, sub_va, hadm_va, sub_te, hadm_te, "bert_lgbm_seed2")

    log("\nDone.")


if __name__ == "__main__":
    main()
