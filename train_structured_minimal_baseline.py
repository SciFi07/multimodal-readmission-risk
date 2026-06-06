"""
train_structured_minimal_baseline.py

Trains a minimal "clinical risk score-style" structured baseline using only
7 HOSPITAL/LACE-style features:

    - age
    - length_of_stay
    - admission_type
    - prior_admission_count
    - charlson_comorbidity_index
    - hemoglobin_min
    - sodium_min

This mirrors the HOSPITAL Score (Kansagara et al., JAMA 2011) and LACE Index
(van Walraven et al., CMAJ 2010) — the actual clinical risk scores used at
hospitals, and the structured baselines cited in the project's Related Work
section.

Trains TWO variants of this minimal-feature baseline:
    1. Logistic Regression  (matches HOSPITAL/LACE methodology)
    2. XGBoost              (small ML upgrade on the same features)

Expected AUROC: ~0.58-0.62  (intentionally weaker than the 27-feature models —
honestly so, because it represents 'what's used in clinical practice today').

Output:
    outputs/predictions/structured_minimal_predictions.csv
    outputs/metrics/structured_minimal_metrics.csv
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
PRED_DIR = PROJECT_ROOT / "outputs" / "predictions"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
PRED_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

MINIMAL_FEATURES = [
    "age",
    "length_of_stay",
    "admission_type",
    "prior_admission_count",
    "charlson_comorbidity_index",
    "hemoglobin_min",
    "sodium_min",
]
ADM_MAP = {"ELECTIVE": 0, "EMERGENCY": 1, "URGENT": 2, "OBSERVATION": 3,
           "DIRECT": 4, "AMBULATORY": 5, "EW EMER.": 1, "EU OBSERVATION": 3}


def _prep(df):
    x = df[MINIMAL_FEATURES].copy()
    if x["admission_type"].dtype == object:
        x["admission_type"] = (x["admission_type"].astype(str)
                               .map(ADM_MAP).fillna(-1))
    return x.astype(np.float32).fillna(x.median(numeric_only=True)).fillna(0.0).values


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
    print("=" * 60)
    print("MINIMAL STRUCTURED BASELINE (HOSPITAL/LACE-style, 7 features)")
    print("=" * 60)

    needed = (["hadm_id", "subject_id", "readmission_label"] + MINIMAL_FEATURES)
    train = pd.read_csv(DATA_DIR / "train.csv", usecols=needed)
    val = pd.read_csv(DATA_DIR / "val.csv", usecols=needed)
    test = pd.read_csv(DATA_DIR / "test.csv", usecols=needed)
    print(f"train={len(train):,}  val={len(val):,}  test={len(test):,}")

    Xtr = _prep(train); Xva = _prep(val); Xte = _prep(test)
    ytr = train["readmission_label"].astype(int).values
    yva = val["readmission_label"].astype(int).values
    yte = test["readmission_label"].astype(int).values
    print(f"features: {MINIMAL_FEATURES}")

    sc = StandardScaler().fit(Xtr)
    Xtr_s = sc.transform(Xtr); Xva_s = sc.transform(Xva); Xte_s = sc.transform(Xte)

    pred_rows = []
    metric_rows = []

    # --- Variant 1: Minimal LR ---
    print("\n--- Minimal LR (HOSPITAL-style) ---")
    lr = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced",
                             solver="lbfgs", random_state=42)
    lr.fit(Xtr_s, ytr)
    pv = lr.predict_proba(Xva_s)[:, 1]; pt = lr.predict_proba(Xte_s)[:, 1]
    thr = best_threshold(yva, pv)
    vm = metrics(yva, pv, thr); tm = metrics(yte, pt, thr)
    print(f"  VAL  AUROC={vm['auroc']:.4f}  AUPRC={vm['auprc']:.4f}")
    print(f"  TEST AUROC={tm['auroc']:.4f}  AUPRC={tm['auprc']:.4f}")
    metric_rows.append({"model": "minimal_lr_hospital_style",
                          "split": "validation", **vm})
    metric_rows.append({"model": "minimal_lr_hospital_style",
                          "split": "test", **tm})
    for split, df, y, p in [("validation", val, yva, pv), ("test", test, yte, pt)]:
        for sid, hid, lbl, prob in zip(df["subject_id"].astype("int64").values,
                                         df["hadm_id"].astype("int64").values,
                                         y, p):
            pred_rows.append({"model": "minimal_lr_hospital_style",
                                "split": split,
                                "subject_id": int(sid), "hadm_id": int(hid),
                                "readmission_label": int(lbl),
                                "readmission_probability": float(prob),
                                "readmission_prediction": int(prob >= thr)})

    # --- Variant 2: Minimal XGBoost on same 7 features ---
    print("\n--- Minimal XGBoost (same 7 features) ---")
    n_pos = int(ytr.sum()); n_neg = len(ytr) - n_pos
    spw = n_neg / max(n_pos, 1)
    xgb_clf = xgb.XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9,
        reg_lambda=1.0, scale_pos_weight=spw,
        objective="binary:logistic", eval_metric="auc",
        tree_method="hist", random_state=42, n_jobs=4, verbosity=0,
    )
    xgb_clf.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    pv = xgb_clf.predict_proba(Xva)[:, 1]; pt = xgb_clf.predict_proba(Xte)[:, 1]
    thr = best_threshold(yva, pv)
    vm = metrics(yva, pv, thr); tm = metrics(yte, pt, thr)
    print(f"  VAL  AUROC={vm['auroc']:.4f}  AUPRC={vm['auprc']:.4f}")
    print(f"  TEST AUROC={tm['auroc']:.4f}  AUPRC={tm['auprc']:.4f}")
    metric_rows.append({"model": "minimal_xgb_hospital_style",
                          "split": "validation", **vm})
    metric_rows.append({"model": "minimal_xgb_hospital_style",
                          "split": "test", **tm})
    for split, df, y, p in [("validation", val, yva, pv), ("test", test, yte, pt)]:
        for sid, hid, lbl, prob in zip(df["subject_id"].astype("int64").values,
                                         df["hadm_id"].astype("int64").values,
                                         y, p):
            pred_rows.append({"model": "minimal_xgb_hospital_style",
                                "split": split,
                                "subject_id": int(sid), "hadm_id": int(hid),
                                "readmission_label": int(lbl),
                                "readmission_probability": float(prob),
                                "readmission_prediction": int(prob >= thr)})

    pd.DataFrame(pred_rows).to_csv(PRED_DIR / "structured_minimal_predictions.csv",
                                    index=False)
    pd.DataFrame(metric_rows).to_csv(METRICS_DIR / "structured_minimal_metrics.csv",
                                       index=False)
    print(f"\nwrote {PRED_DIR / 'structured_minimal_predictions.csv'}")
    print(f"wrote {METRICS_DIR / 'structured_minimal_metrics.csv'}")


if __name__ == "__main__":
    main()
