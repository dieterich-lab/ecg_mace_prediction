#!/usr/bin/env python3
"""Train LightGBM on frozen OGB ECG embeddings only for 30-day MACE prediction.

Uses the existing 365d embeddings (ECG-only, 768-dim) with 30d labels extracted
from the 30d squashfs. No demographic, lab, or ICD features.

Usage
-----
python mimic_iv/src/train_lgbm_ecg_only_30d.py
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import lightgbm as lgbm
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, f1_score, precision_score,
    recall_score, roc_auc_score,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
EMB_DIR  = Path("data/mimic_mace_prepared_allcause/h365/allcause_horizon_run_20260330_164524/embeddings_ogb")
SQSH_365 = Path("archives/allcause_horizon_365d_data.sqsh")
SQSH_30  = Path("archives/allcause_horizon_30d_data.sqsh")
OUT_DIR  = Path("outputs/lgbm_ecg_only_30d")

# Best Optuna params from 365d run (reasonable starting point; same feature space)
LGBM_PARAMS = {
    "objective":        "binary",
    "metric":           "average_precision",
    "learning_rate":    0.011354320755401907,
    "num_leaves":       413,
    "min_data_in_leaf": 233,
    "feature_fraction": 0.7098708150566666,
    "bagging_fraction": 0.8386252584381773,
    "bagging_freq":     5,
    "lambda_l1":        8.773472263092467e-05,
    "lambda_l2":        0.02423240823201054,
    "n_jobs":           8,
    "verbose":          -1,
    "seed":             42,
}


def find_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_t, best_f1 = 0.5, 0.0
    for t in np.linspace(0.01, 0.99, 99):
        f1 = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def evaluate(name: str, y_true, y_prob, y_val, val_prob) -> dict:
    auroc = roc_auc_score(y_true, y_prob)
    auprc = average_precision_score(y_true, y_prob)
    p_05  = precision_score(y_true, (y_prob >= 0.5).astype(int), zero_division=0)
    r_05  = recall_score(y_true,    (y_prob >= 0.5).astype(int), zero_division=0)
    f1_05 = f1_score(y_true,        (y_prob >= 0.5).astype(int), zero_division=0)
    opt_t = find_best_f1_threshold(y_val, val_prob)
    pred  = (y_prob >= opt_t).astype(int)
    p_opt = precision_score(y_true, pred, zero_division=0)
    r_opt = recall_score(y_true,    pred, zero_division=0)
    f1_opt= f1_score(y_true,        pred, zero_division=0)

    print(f"\n{'=' * 60}")
    print(f"EVALUATION — {name}")
    print("=" * 60)
    print(f"  AUROC : {auroc:.4f}")
    print(f"  AUPRC : {auprc:.4f}")
    print(f"  F1@0.50   : {f1_05:.4f}  (P={p_05:.4f}  R={r_05:.4f})")
    print(f"  F1@{opt_t:.3f} : {f1_opt:.4f}  (P={p_opt:.4f}  R={r_opt:.4f})")
    print("=" * 60)
    return {
        "auroc": auroc, "auprc": auprc,
        "threshold_0.50": {"precision": p_05, "recall": r_05, "f1": f1_05},
        "optimal_threshold": {"threshold": opt_t, "precision": p_opt, "recall": r_opt, "f1": f1_opt},
    }


def mount(sqsh: Path) -> tuple[str, str]:
    mnt = tempfile.mkdtemp()
    subprocess.run(["squashfuse", str(sqsh), mnt], check=True)
    return mnt


def umount(mnt: str) -> None:
    subprocess.run(["fusermount", "-u", mnt], check=False)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load embeddings and split assignments
    # ------------------------------------------------------------------
    print("Loading embeddings …")
    X = np.load(EMB_DIR / "embeddings.npy")          # (670042, 768)
    splits_arr = np.load(EMB_DIR / "splits.npy", allow_pickle=True)
    print(f"  embeddings: {X.shape}")

    # ------------------------------------------------------------------
    # 2. Extract 30d labels aligned to embedding order
    #    The embeddings were built from the 365d squashfs in train→val→test
    #    order. We join 30d labels via study_id using the 365d metadata as
    #    the reference ordering.
    # ------------------------------------------------------------------
    print("Mounting squashfs archives to extract labels …")
    mnt365 = mount(SQSH_365)
    mnt30  = mount(SQSH_30)

    meta365_parts, meta30_parts = [], []
    for split in ["train", "val", "test"]:
        m = pd.read_csv(f"{mnt365}/{split}_metadata.csv", usecols=["study_id"])
        m["split"] = split
        meta365_parts.append(m)
        m = pd.read_csv(f"{mnt30}/{split}_metadata.csv", usecols=["study_id", "mace"])
        m["split"] = split
        meta30_parts.append(m)

    umount(mnt365); umount(mnt30)

    meta365 = pd.concat(meta365_parts, ignore_index=True)
    meta30  = pd.concat(meta30_parts,  ignore_index=True)

    # Reconstruct embedding order: train → val → test
    meta365_ordered = pd.concat(
        [meta365[meta365["split"] == s] for s in ["train", "val", "test"]],
        ignore_index=True,
    )
    meta30_ordered = pd.concat(
        [meta30[meta30["split"] == s] for s in ["train", "val", "test"]],
        ignore_index=True,
    )

    merged = meta365_ordered[["study_id"]].merge(
        meta30_ordered[["study_id", "mace"]], on="study_id", how="left"
    )
    assert merged["mace"].isna().sum() == 0, "Label alignment failed: NaN labels found"
    y_all = merged["mace"].values.astype(np.int32)
    print(f"  30d labels: N={len(y_all):,}, pos={y_all.sum():,}, pos_rate={y_all.mean():.4f}")

    # ------------------------------------------------------------------
    # 3. Split
    # ------------------------------------------------------------------
    train_mask = splits_arr == "train"
    val_mask   = splits_arr == "val"
    test_mask  = splits_arr == "test"

    X_train, y_train = X[train_mask], y_all[train_mask]
    X_val,   y_val   = X[val_mask],   y_all[val_mask]
    X_test,  y_test  = X[test_mask],  y_all[test_mask]

    print(f"  train: {X_train.shape}  pos={y_train.sum():,}")
    print(f"  val  : {X_val.shape}    pos={y_val.sum():,}")
    print(f"  test : {X_test.shape}   pos={y_test.sum():,}")

    # ------------------------------------------------------------------
    # 4. Train LightGBM (embeddings only)
    # ------------------------------------------------------------------
    pos_weight = (1 - y_train.mean()) / y_train.mean()
    print(f"\nTraining LightGBM (pos_weight={pos_weight:.2f}) …")

    ds_train = lgbm.Dataset(X_train, label=y_train)
    ds_val   = lgbm.Dataset(X_val,   label=y_val, reference=ds_train)

    params = {**LGBM_PARAMS, "scale_pos_weight": pos_weight}

    bst = lgbm.train(
        params,
        ds_train,
        num_boost_round=3000,
        valid_sets=[ds_val],
        callbacks=[
            lgbm.early_stopping(stopping_rounds=50, verbose=True),
            lgbm.log_evaluation(period=100),
        ],
    )

    bst.save_model(str(OUT_DIR / "lgbm_ecg_only_30d_model.txt"))
    print(f"Model saved to {OUT_DIR}/lgbm_ecg_only_30d_model.txt")

    # ------------------------------------------------------------------
    # 5. Evaluate
    # ------------------------------------------------------------------
    val_prob  = bst.predict(X_val)
    test_prob = bst.predict(X_test)

    results = evaluate(
        "LightGBM — ECG embeddings only (30d MACE)",
        y_test, test_prob, y_val, val_prob,
    )
    results["best_iteration"] = bst.best_iteration

    out_path = OUT_DIR / "results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
