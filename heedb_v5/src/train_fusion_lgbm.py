#!/usr/bin/env python3
"""Train LightGBM on ECG embeddings + tabular features, evaluate on all cohorts.

Usage:
  python heedb_v5/src/train_fusion_lgbm.py \
    --fusion-dir heedb_v5/outputs/fusion_v5 \
    --eval-dir   heedb_v5/outputs
"""

import argparse
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def main():
    parser = argparse.ArgumentParser(description="Train LightGBM fusion model")
    parser.add_argument("--fusion-dir", required=True, help="Dir with embeddings_*.npy and tabular_*.npy")
    parser.add_argument("--eval-dir", required=True, help="Dir with eval_v5_* subdirectories")
    args = parser.parse_args()

    fdir = Path(args.fusion_dir)
    edir = Path(args.eval_dir)

    # ── Load train/val data ─────────────────────────────────────────────────
    emb_train = np.load(fdir / "embeddings_train.npy")
    tab_train = np.load(fdir / "tabular_train.npy")
    y_train   = np.load(fdir / "labels_train.npy").ravel()

    emb_val = np.load(fdir / "embeddings_val.npy")
    tab_val = np.load(fdir / "tabular_val.npy")
    y_val   = np.load(fdir / "labels_val.npy").ravel()

    X_train = np.concatenate([emb_train, tab_train], axis=1)
    X_val   = np.concatenate([emb_val,   tab_val],   axis=1)

    print(f"Train: X={X_train.shape}, pos={y_train.sum():.0f} ({100 * y_train.mean():.1f}%)")
    print(f"Val:   X={X_val.shape},   pos={y_val.sum():.0f} ({100 * y_val.mean():.1f}%)")

    # ── Train LightGBM ──────────────────────────────────────────────────────
    pos_weight = (len(y_train) - y_train.sum()) / (y_train.sum() + 1e-8)
    print(f"scale_pos_weight: {pos_weight:.2f}")

    model = lgb.LGBMClassifier(
        objective="binary",
        metric="average_precision",
        boosting_type="gbdt",
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=pos_weight,
        random_state=42,
        n_jobs=-1,
        verbose=50,
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(50)],
    )

    # Validation performance
    y_val_prob = model.predict_proba(X_val)[:, 1]
    val_auroc = roc_auc_score(y_val, y_val_prob)
    val_auprc = average_precision_score(y_val, y_val_prob)
    print(f"\nVal AUROC: {val_auroc:.4f}  AUPRC: {val_auprc:.4f}")

    joblib.dump(model, fdir / "lgbm_fusion.pkl")
    print(f"Model saved to {fdir / 'lgbm_fusion.pkl'}")

    # ── Feature importance ────────────────────────────────────────────────
    n_emb = emb_train.shape[1]
    n_tab = tab_train.shape[1]
    TAB_NAMES = [
        "age", "sex_male", "heart_failure", "ckd", "diabetes", "hypertension",
        "prior_mi", "afib", "stroke", "hyperlipidemia", "pad",
        "valvular_heart_disease", "congenital_heart_disease",
        "abdominal_aortic_aneurysm", "coronary_artery_disease", "cancer",
    ]
    assert n_tab == len(TAB_NAMES), f"tabular width {n_tab} != {len(TAB_NAMES)} names"
    feat_names = [f"emb_{i}" for i in range(n_emb)] + TAB_NAMES
    importances = model.feature_importances_
    top = np.argsort(importances)[-20:][::-1]
    print("\nTop 20 features:")
    for i in top:
        print(f"  {feat_names[i]:30s}: {importances[i]:.6f}")

    # ══════════════════════════════════════════════════════════════════════════
    # Evaluate
    # ══════════════════════════════════════════════════════════════════════════
    results = {}

    # ── Internal test (fusion) ──────────────────────────────────────────────
    emb_test = np.load(fdir / "embeddings_test.npy")
    tab_test = np.load(fdir / "tabular_test.npy")
    y_test   = np.load(fdir / "labels_test.npy").ravel()
    X_test   = np.concatenate([emb_test, tab_test], axis=1)
    y_prob   = model.predict_proba(X_test)[:, 1]

    results["MGH_internal_fusion"] = _metrics(y_test, y_prob)

    # ── ECG-only baselines ─────────────────────────────────────────────────
    ecg_cohorts = {
        "MGH_internal_ECG_only": "eval_v5_internal",
        "DZHK_ECG_only":         "eval_v5_dzhk",
        "DZHK_strict_ECG_only":  "eval_v5_dzhk_strict",
        "Heidelberg_ECG_only":   "eval_v5_heidelberg_orig",
        "Emory_ECG_only":        "eval_v5_emory",
    }

    for name, subdir in ecg_cohorts.items():
        out_path = edir / subdir / "outputs_test.npy"
        targ_path = edir / subdir / "targets_test.npy"
        if out_path.exists() and targ_path.exists():
            yp = np.fromfile(out_path, dtype=np.float32).reshape(-1, 1)
            yt = np.fromfile(targ_path, dtype=np.float32).reshape(-1, 1)
            results[name] = _metrics(yt, yp)

    # ── Print summary ──────────────────────────────────────────────────────
    print("\n" + "=" * 75)
    print("FINAL RESULTS — ECG + Tabular Fusion (V5)")
    print("=" * 75)
    for name, r in results.items():
        tag = "★" if "fusion" in name else " "
        print(f" {tag} {name:30s}: N={r['n']:>8,}  prev={100*r['prev']:.1f}%  "
              f"AUROC={r['auroc']:.4f}  AUPRC={r['auprc']:.4f}")

    with open(fdir / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {fdir / 'results.json'}")


def _metrics(y_true, y_prob):
    yt = y_true.ravel()
    yp = y_prob.ravel()
    return {
        "n": len(yt),
        "pos": int(yt.sum()),
        "prev": float(yt.mean()),
        "auroc": float(roc_auc_score(yt, yp)),
        "auprc": float(average_precision_score(yt, yp)),
    }


if __name__ == "__main__":
    main()
