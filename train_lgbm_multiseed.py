"""
train_lgbm_multiseed.py

Train 5 BERT+LGBM models with different seeds AND slight hyperparam variation.
Average their predictions into a single base model. This gives a stronger
single base than any individual seed (ensembling at the base level).

Reuses cached embeddings.
Output: outputs/step12_bert_lgbm_multiseed/predictions.csv
"""
from __future__ import annotations

import json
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
OUT_DIR = PROJECT_ROOT / "outputs" / "step12_bert_lgbm_multiseed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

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
    "glucose_min", "glucose_max", "bun_min", "bun_max",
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


def main():
    log = lambda m="": print(m, flush=True)
    log("Multi-seed BERT+LGBM ensemble (cached embeddings)")
    log("=" * 60)

    needed = ["hadm_id", "subject_id", "readmission_label"] + STRUCTURED_FEATURES
    train = pd.read_csv(DATA_DIR / "train.csv", usecols=needed)
    val = pd.read_csv(DATA_DIR / "val.csv", usecols=needed)
    test = pd.read_csv(DATA_DIR / "test.csv", usecols=needed)

    emb_train = np.load(EMB_DIR / "embeddings_train.npy")
    emb_val = np.load(EMB_DIR / "embeddings_val.npy")
    emb_test = np.load(EMB_DIR / "embeddings_test.npy")

    Xtr = np.hstack([emb_train, _struct(train)])
    Xva = np.hstack([emb_val, _struct(val)])
    Xte = np.hstack([emb_test, _struct(test)])
    ytr = train["readmission_label"].astype(int).values
    yva = val["readmission_label"].astype(int).values
    yte = test["readmission_label"].astype(int).values
    log(f"feature shape: {Xtr.shape}")

    n_pos = int(ytr.sum()); n_neg = len(ytr) - n_pos
    spw = n_neg / max(n_pos, 1)

    seed_configs = [
        {"seed": 42,  "num_leaves": 63,  "max_depth": 7, "lr": 0.020,
         "feat_frac": 0.7,  "bag_frac": 0.85, "l1": 0.1, "l2": 1.0,
         "min_data": 200},
        {"seed": 123, "num_leaves": 127, "max_depth": 8, "lr": 0.015,
         "feat_frac": 0.6,  "bag_frac": 0.80, "l1": 0.2, "l2": 2.0,
         "min_data": 150},
        {"seed": 7,   "num_leaves": 31,  "max_depth": 6, "lr": 0.025,
         "feat_frac": 0.8,  "bag_frac": 0.85, "l1": 0.0, "l2": 0.5,
         "min_data": 250},
        {"seed": 314, "num_leaves": 95,  "max_depth": 7, "lr": 0.018,
         "feat_frac": 0.65, "bag_frac": 0.90, "l1": 0.05, "l2": 1.5,
         "min_data": 180},
        {"seed": 2718,"num_leaves": 47,  "max_depth": 7, "lr": 0.022,
         "feat_frac": 0.75, "bag_frac": 0.80, "l1": 0.1, "l2": 0.8,
         "min_data": 220},
    ]

    val_probs_all = np.zeros((len(yva), len(seed_configs)))
    test_probs_all = np.zeros((len(yte), len(seed_configs)))

    for i, cfg in enumerate(seed_configs):
        log(f"\n--- seed config {i+1}/{len(seed_configs)}: {cfg} ---")
        params = {
            "objective": "binary", "metric": "auc",
            "learning_rate": cfg["lr"], "num_leaves": cfg["num_leaves"],
            "max_depth": cfg["max_depth"],
            "min_data_in_leaf": cfg["min_data"],
            "feature_fraction": cfg["feat_frac"],
            "bagging_fraction": cfg["bag_frac"], "bagging_freq": 5,
            "lambda_l1": cfg["l1"], "lambda_l2": cfg["l2"],
            "scale_pos_weight": spw,
            "verbosity": -1, "seed": cfg["seed"], "n_jobs": 8,
        }
        dtrain = lgb.Dataset(Xtr, label=ytr)
        dval = lgb.Dataset(Xva, label=yva, reference=dtrain)
        booster = lgb.train(
            params, dtrain, num_boost_round=3000,
            valid_sets=[dtrain, dval], valid_names=["train", "val"],
            callbacks=[lgb.early_stopping(stopping_rounds=80, verbose=False),
                       lgb.log_evaluation(period=300)],
        )
        log(f"  best_iter={booster.best_iteration}  "
            f"val_auc={booster.best_score['val']['auc']:.4f}")
        val_probs_all[:, i] = booster.predict(
            Xva, num_iteration=booster.best_iteration)
        test_probs_all[:, i] = booster.predict(
            Xte, num_iteration=booster.best_iteration)

    # Two ensemble flavors
    pv_mean = val_probs_all.mean(axis=1)
    pt_mean = test_probs_all.mean(axis=1)

    # Rank-average
    def rank_norm(x):
        n = len(x); r = np.empty(n)
        r[x.argsort()] = np.arange(n) / max(n - 1, 1)
        return r
    pv_rank = np.column_stack([rank_norm(val_probs_all[:, i])
                                for i in range(len(seed_configs))]).mean(1)
    pt_rank = np.column_stack([rank_norm(test_probs_all[:, i])
                                for i in range(len(seed_configs))]).mean(1)

    auc_mean_v = roc_auc_score(yva, pv_mean)
    auc_mean_t = roc_auc_score(yte, pt_mean)
    auc_rank_v = roc_auc_score(yva, pv_rank)
    auc_rank_t = roc_auc_score(yte, pt_rank)
    log(f"\n=== Ensemble val/test AUROC ===")
    log(f"  individual val AUROCs: {[f'{roc_auc_score(yva, val_probs_all[:, i]):.4f}' for i in range(len(seed_configs))]}")
    log(f"  individual test AUROCs: {[f'{roc_auc_score(yte, test_probs_all[:, i]):.4f}' for i in range(len(seed_configs))]}")
    log(f"  MEAN ensemble:  val={auc_mean_v:.4f}  test={auc_mean_t:.4f}")
    log(f"  RANK ensemble:  val={auc_rank_v:.4f}  test={auc_rank_t:.4f}")

    # Pick the better of the two ensembles on VAL
    if auc_rank_v > auc_mean_v:
        log("  -> using RANK ensemble (better on val)")
        pv = pv_rank; pt = pt_rank
    else:
        log("  -> using MEAN ensemble")
        pv = pv_mean; pt = pt_mean

    thr = best_threshold(yva, pv)
    vm = metrics(yva, pv, thr); tm = metrics(yte, pt, thr)
    log("\nVAL:");  [log(f"  {k:20s} = {v:.4f}") for k, v in vm.items()]
    log("\nTEST:"); [log(f"  {k:20s} = {v:.4f}") for k, v in tm.items()]

    rows = []
    for sid, hid, lbl, p in zip(val["subject_id"].astype("int64").values,
                                  val["hadm_id"].astype("int64").values,
                                  yva, pv):
        rows.append({"model": "bert_lgbm_multiseed", "split": "validation",
                     "subject_id": int(sid), "hadm_id": int(hid),
                     "readmission_label": int(lbl),
                     "readmission_probability": float(p),
                     "readmission_prediction": int(p >= thr)})
    for sid, hid, lbl, p in zip(test["subject_id"].astype("int64").values,
                                  test["hadm_id"].astype("int64").values,
                                  yte, pt):
        rows.append({"model": "bert_lgbm_multiseed", "split": "test",
                     "subject_id": int(sid), "hadm_id": int(hid),
                     "readmission_label": int(lbl),
                     "readmission_probability": float(p),
                     "readmission_prediction": int(p >= thr)})
    pd.DataFrame(rows).to_csv(OUT_DIR / "predictions.csv", index=False)
    pd.DataFrame([{"split": "validation", **vm}, {"split": "test", **tm}]
                 ).to_csv(OUT_DIR / "metrics.csv", index=False)
    log(f"\nwrote {OUT_DIR / 'predictions.csv'}")


if __name__ == "__main__":
    main()
