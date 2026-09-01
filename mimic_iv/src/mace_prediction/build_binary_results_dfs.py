#!/usr/bin/env python3
"""build_binary_results_dfs.py — assemble results_dfs.pkl for TRIPOD-AI evaluation.

For MIMIC (GPU4) and HEEDB (v5), builds fusion feature matrices and trains
LightGBM fusion models (with-labs 786-dim and no-labs 777-dim for MIMIC;
777-dim for HEEDB). Loads ECG-only logits from external eval runs.

Saves into --out_dir:
  results_dfs.pkl                cohort -> DataFrame(y_true, prob_ecg_only,
                                 prob_fusion, prob_fusion_nolabs, age, sex_binary)
  fusion_model_{mimic,heedb}.pkl  LightGBM fusion models (SHAP)
  X_fusion_{mimic,heedb}_test.npz feature matrix (SHAP)

Run on a node with squashfuse (MIMIC squashfs) — use the general partition with
the squashfs archive mounted via the wrapper script.
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

ROOT = Path("/prj/acribis/ecg_mace_prediction")
sys.path.insert(0, str(ROOT / "mimic_iv" / "src" / "mace_prediction"))

from train_xgboost_multimodal import (  # noqa: E402
    build_feature_matrix, load_metadata, load_patients, LAB_COLS, ICD_COLS)
from external_demographics import get_demographics  # noqa: E402


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def train_lgbm(X_tr, y_tr, X_val, y_val, num_leaves=31, lr=0.05):
    pos_weight = (len(y_tr) - y_tr.sum()) / (y_tr.sum() + 1e-8)
    model = lgb.LGBMClassifier(
        objective="binary", metric="average_precision",
        n_estimators=500, learning_rate=lr, max_depth=6, num_leaves=num_leaves,
        min_child_samples=50, subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=pos_weight, random_state=42, n_jobs=-1, verbose=-1,
    )
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
              callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)])
    return model


def load_logits(dirpath):
    def blob(p):
        hp = p.replace(".npy", "_header.pkl")
        with open(hp, "rb") as f:
            h = pickle.load(f)
        return np.fromfile(p, dtype=np.dtype(h.get("dtype", "float32"))).reshape(h["shape"]).reshape(-1)
    return blob(f"{dirpath}/outputs_test.npy"), blob(f"{dirpath}/targets_test.npy").astype(int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--sqsh_root", required=True, help="Mounted squashfs root (for MIMIC metadata)")
    ap.add_argument("--model", choices=["mimic", "heedb"], default="mimic",
                    help="Which development model to build results for (external cohorts use that model's logits)")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results = {}

    if args.model == "mimic":
        # ===================== MIMIC (GPU4) =====================
        print("=== MIMIC (GPU4) ===")
        emb_dir = ROOT / "data" / "mimic_gpu4_embeddings"
        emb = np.load(emb_dir / "embeddings.npy")
        splits = np.load(emb_dir / "splits.npy", allow_pickle=True)
        y_all = np.load(emb_dir / "labels.npy").astype(int)

        metadata = load_metadata(Path(args.sqsh_root), ["train", "val", "test"])
        patients = load_patients(ROOT / "hosp" / "patients.csv.gz")
        lab = pd.read_csv(ROOT / "data/mimic_mace_prepared_allcause/h365/xgb_multimodal_365d/lab_features.csv")
        icd = pd.read_csv(ROOT / "outputs/xgb_multimodal_365d/icd_features.csv",
                          dtype={c: "int8" for c in ICD_COLS if c != "sample_id"})

        # ---- with labs (785: ECG + age/sex + 8 labs + 7 ICDs) ----
        tab_full = build_feature_matrix(emb, splits, metadata, patients, lab, icd)
        # Missingness is handled internally by LightGBM (NaN) — drop explicit _missing
        # indicator columns so the feature set matches the original best LGBM (785-dim).
        tab_full = tab_full.drop(columns=[c for c in tab_full.columns if c.endswith("_missing")])
        # ---- without labs (777, matches HEEDB) ----
        tab_nolabs = build_feature_matrix(emb, splits, metadata, patients, None, icd)

        X_full = np.concatenate([emb, tab_full.drop(columns=["split"]).values.astype(np.float32)], axis=1)
        X_nolabs = np.concatenate([emb, tab_nolabs.drop(columns=["split"]).values.astype(np.float32)], axis=1)
        age = tab_full["anchor_age"].values.astype(np.float32)
        sex = tab_full["sex"].values.astype(np.int8)

        tr = splits == "train"; va = splits == "val"; te = splits == "test"
        # fusion WITHOUT labs (777 = ECG + age/sex/ICDs, matches HEEDB -> head-to-head model)
        m_nolabs = train_lgbm(X_nolabs[tr], y_all[tr], X_nolabs[va], y_all[va])
        prob_fusion = m_nolabs.predict_proba(X_nolabs[te])[:, 1]
        # fusion WITH labs (793 = ECG + age/sex/ICDs + labs, MIMIC enhancement)
        m_full = train_lgbm(X_full[tr], y_all[tr], X_full[va], y_all[va])
        prob_fusion_labs = m_full.predict_proba(X_full[te])[:, 1]

        # ECG-only logits (from hydra_validate on GPU4 test split)
        ecg_logits, ecg_targets = load_logits(ROOT / "outputs/mimic_gpu4_internal")
        results["MIMIC"] = pd.DataFrame({
            "y_true": ecg_targets, "prob_ecg_only": sigmoid(ecg_logits),
            "prob_fusion": prob_fusion, "prob_fusion_labs": prob_fusion_labs,
            "age": age[te], "sex_binary": (1 - sex[te]).astype(np.int8),
        })
        # Primary SHAP artifacts = 777 (head-to-head fusion)
        feat_names = [f"emb_{i}" for i in range(768)] + list(tab_nolabs.drop(columns=["split"]).columns)
        np.savez_compressed(out / "X_fusion_mimic_test.npz", X=X_nolabs[te], feature_names=feat_names)
        joblib.dump(m_nolabs, out / "fusion_model_mimic.pkl")
        # With-labs artifacts (optional extra SHAP)
        feat_names_labs = [f"emb_{i}" for i in range(768)] + list(tab_full.drop(columns=["split"]).columns)
        np.savez_compressed(out / "X_fusion_mimic_labs_test.npz", X=X_full[te], feature_names=feat_names_labs)
        joblib.dump(m_full, out / "fusion_model_mimic_labs.pkl")
        print(f"  MIMIC fusion(777)    AUROC = {roc_auc_score(results['MIMIC'].y_true, prob_fusion):.4f}")
        print(f"  MIMIC fusion_labs(793) AUROC = {roc_auc_score(results['MIMIC'].y_true, prob_fusion_labs):.4f}")

    else:
        # ===================== HEEDB (v5-rawnorm) =====================
        print("=== HEEDB (v5-rawnorm) ===")
        h_dir = ROOT / "heedb_v5" / "outputs" / "fusion_v5_rawnorm"
        emb_h = np.load(h_dir / "embeddings_test.npy").astype(np.float32)
        tab_h = np.nan_to_num(np.load(h_dir / "tabular_test.npy").astype(np.float32), nan=0.0)
        y_h = np.load(h_dir / "labels_test.npy").ravel().astype(int)
        fus_model = joblib.load(h_dir / "lgbm_fusion.pkl")
        prob_fusion_h = fus_model.predict_proba(np.concatenate([emb_h, tab_h], axis=1))[:, 1]

        ecg_logits_h, ecg_targets_h = load_logits(ROOT / "outputs/heedb_v5_rawnorm_internal")
        results["HEEDB"] = pd.DataFrame({
            "y_true": ecg_targets_h, "prob_ecg_only": sigmoid(ecg_logits_h),
            "prob_fusion": prob_fusion_h, "prob_fusion_labs": np.nan,
            "age": tab_h[:, 0], "sex_binary": tab_h[:, 1].astype(int),
        })
        joblib.dump(fus_model, out / "fusion_model_heedb.pkl")
        n_emb = emb_h.shape[1]
        feat_names_h = [f"emb_{i}" for i in range(n_emb)] + [
            "age", "sex_male", "heart_failure", "ckd", "diabetes", "hypertension", "prior_mi", "afib", "stroke"]
        np.savez_compressed(out / "X_fusion_heedb_test.npz",
                            X=np.concatenate([emb_h, tab_h], axis=1), feature_names=feat_names_h)
        print(f"  HEEDB fusion AUROC = {roc_auc_score(y_h, prob_fusion_h):.4f}")

    # ===================== External (ECG-only + demographics) =====================
    if args.model == "mimic":
        ext_map = {
            "DZHK": ROOT / "outputs/eval_dzhk_gpu4",
            "Heidelberg": ROOT / "outputs/eval_heidelberg_gpu4",
            "Emory": ROOT / "outputs/eval_emory_gpu4",
        }
    else:
        ext_map = {
            "DZHK": ROOT / "outputs/eval_dzhk_heedb_rawnorm",
            "Heidelberg": ROOT / "outputs/eval_heidelberg_heedb_rawnorm",
            "Emory": ROOT / "outputs/eval_emory_heedb_rawnorm",
        }
    for cohort, d in ext_map.items():
        lg, tg = load_logits(d)
        age, sex, n_missing = get_demographics(cohort)
        results[cohort] = pd.DataFrame({
            "y_true": tg, "prob_ecg_only": sigmoid(lg),
            "prob_fusion": np.nan, "prob_fusion_labs": np.nan,
            "age": age, "sex_binary": sex,
        })
        print(f"  {cohort:<12} demographics: {len(age):,} rows, {n_missing} missing age")

    with open(out / "results_dfs.pkl", "wb") as f:
        pickle.dump(results, f)
    print(f"\nSaved {out / 'results_dfs.pkl'}")
    for name, d in results.items():
        print(f"  {name:<12} n={len(d):>8,}  ECG AUC={roc_auc_score(d.y_true, d.prob_ecg_only):.4f}")


if __name__ == "__main__":
    main()
