#!/usr/bin/env python3
"""Train an XGBoost multimodal classifier (ECG embeddings + Age + Sex).

Data sources
------------
- ECG embeddings  : data/mimic_mace_prepared_allcause/h365/.../embeddings_ogb/
                    embeddings.npy  (N, 768)
                    labels.npy      (N,)
                    splits.npy      (N,)   'train' / 'val' / 'test'
- Per-ECG metadata: {train,val,test}_metadata.csv inside the squashfs archive
                    columns: sample_id, subject_id, study_id, ecg_time, record_stem, mace
- Patient demographics: hosp/patients.csv.gz
                    columns: subject_id, gender, anchor_age, ...

Usage
-----
python mimic_iv/src/train_xgboost_multimodal.py \
    --embeddings_dir data/mimic_mace_prepared_allcause/h365/allcause_horizon_run_20260330_164524/embeddings_ogb \
    --sqsh            archives/allcause_horizon_365d_data.sqsh \
    --patients_csv    hosp/patients.csv.gz \
    --out_dir         outputs/xgb_multimodal_365d

Or, if the squashfs is already mounted:

python mimic_iv/src/train_xgboost_multimodal.py \
    --embeddings_dir data/mimic_mace_prepared_allcause/h365/allcause_horizon_run_20260330_164524/embeddings_ogb \
    --sqsh_mount     /path/to/mounted_sqsh \
    --patients_csv    hosp/patients.csv.gz \
    --out_dir         outputs/xgb_multimodal_365d
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import lightgbm as lgbm
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


# ---------------------------------------------------------------------------
# SquashFS helpers
# ---------------------------------------------------------------------------

@contextmanager
def maybe_mount_sqsh(sqsh: Path | None, sqsh_mount: Path | None):
    """Yield the metadata directory.

    If sqsh_mount is already provided, yield it directly.
    If sqsh is provided, mount it with squashfuse and yield the mount point.
    """
    if sqsh_mount is not None:
        yield sqsh_mount
        return

    if sqsh is None:
        raise ValueError("Provide either --sqsh or --sqsh_mount.")

    if not shutil.which("squashfuse"):
        raise RuntimeError(
            "squashfuse not found. Install it or pass --sqsh_mount with a pre-mounted path."
        )

    mount_point = Path(tempfile.mkdtemp(prefix="sqsh_mount_"))
    subprocess.run(["squashfuse", str(sqsh), str(mount_point)], check=True)
    try:
        yield mount_point
    finally:
        subprocess.run(["fusermount", "-u", str(mount_point)], check=False)
        try:
            mount_point.rmdir()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

LAB_COLS = [
    "creatinine", "hemoglobin", "wbc", "potassium", "glucose",
    "sodium", "ntprobnp", "troponin_t",
]
# troponin_i excluded: itemids 51002/52642 yield 100% missing in MIMIC-IV

ICD_COLS = [
    "heart_failure", "ckd", "diabetes", "hypertension", "prior_mi", "afib",
    "stroke", "hyperlipidemia", "pad",
    "valvular_heart_disease", "congenital_heart_disease",
    "abdominal_aortic_aneurysm", "coronary_artery_disease", "cancer",
]

ADMISSION_COLS = ["n_admissions_12m", "any_admission_12m", "n_admissions_prior"]


def load_metadata(sqsh_root: Path, splits: list[str]) -> pd.DataFrame:
    """Load and concatenate per-split metadata CSVs from the squashfs root."""
    dfs = []
    for split in splits:
        meta_path = sqsh_root / f"{split}_metadata.csv"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Metadata file not found: {meta_path}\n"
                "Make sure the squashfs is mounted at the correct root."
            )
        df = pd.read_csv(meta_path, usecols=["sample_id", "subject_id"])
        df["split"] = split
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)


def load_patients(patients_csv: Path) -> pd.DataFrame:
    """Load MIMIC-IV patients.csv[.gz] and return subject_id, anchor_age, gender."""
    patients = pd.read_csv(patients_csv, usecols=["subject_id", "anchor_age", "gender"])
    # Binary encode gender: M=0, F=1
    patients["sex"] = (patients["gender"].str.upper() == "F").astype(np.float32)
    patients = patients.drop(columns=["gender"])
    patients["anchor_age"] = patients["anchor_age"].astype(np.float32)
    return patients


def build_feature_matrix(
    embeddings: np.ndarray,
    splits_arr: np.ndarray,
    metadata: pd.DataFrame,
    patients: pd.DataFrame,
    lab_features: pd.DataFrame | None = None,
    icd_features: pd.DataFrame | None = None,
    admission_features: pd.DataFrame | None = None,
    exclude_lab_cols: set[str] | None = None,
) -> pd.DataFrame:
    """Merge demographic, lab, ICD, and admission features onto the per-embedding rows."""
    exclude_lab_cols = exclude_lab_cols or set()
    # Reconstruct the row-order that extract_embeddings.py used: train → val → test
    meta_ordered = pd.concat(
        [metadata[metadata["split"] == s] for s in ["train", "val", "test"]],
        ignore_index=True,
    )

    if len(meta_ordered) != len(embeddings):
        raise ValueError(
            f"Metadata row count ({len(meta_ordered)}) != embeddings row count ({len(embeddings)}). "
            "Check that all three split metadata CSVs are present."
        )

    # Merge patient demographics
    meta_ordered = meta_ordered.merge(patients, on="subject_id", how="left")
    assert len(meta_ordered) == len(embeddings), (
        f"Row count changed after patients merge: {len(meta_ordered)} (expected {len(embeddings)}). "
        "patients.csv may have duplicate subject_id rows."
    )

    # Impute missing demographic values
    median_age = meta_ordered["anchor_age"].median()
    mode_sex = meta_ordered["sex"].mode()[0]
    meta_ordered["anchor_age"] = meta_ordered["anchor_age"].fillna(median_age)
    meta_ordered["sex"] = meta_ordered["sex"].fillna(mode_sex)

    missing_age = meta_ordered["anchor_age"].isna().sum()
    missing_sex = meta_ordered["sex"].isna().sum()
    if missing_age > 0 or missing_sex > 0:
        print(f"[WARN] Remaining missing after imputation — age: {missing_age}, sex: {missing_sex}")

    feature_cols = ["split", "anchor_age", "sex"]

    # Optionally merge lab features
    if lab_features is not None:
        # Only include lab columns present in the provided CSV (forward-compatible)
        available_lab_cols = [c for c in LAB_COLS if c in lab_features.columns]
        # Drop user-excluded labs (e.g. high-missingness BNP/troponin)
        available_lab_cols = [c for c in available_lab_cols if c not in exclude_lab_cols]
        meta_ordered = meta_ordered.merge(
            lab_features[["sample_id", "split"] + available_lab_cols],
            on=["sample_id", "split"],
            how="left",
        )
        # Add explicit binary missingness indicators alongside the native NaN values.
        # Trees handle NaN natively, and the indicator lets the model distinguish
        # "lab not drawn" as an explicit clinical signal.
        lab_missing_cols = []
        for col in available_lab_cols:
            pct_missing = meta_ordered[col].isna().mean() * 100
            print(f"[INFO] {col}: {pct_missing:.1f}% missing")
            missing_col = f"{col}_missing"
            meta_ordered[missing_col] = meta_ordered[col].isna().astype(np.float32)
            lab_missing_cols.append(missing_col)
        feature_cols += available_lab_cols + lab_missing_cols

    # Optionally merge prior-admission features
    if admission_features is not None:
        available_adm_cols = [c for c in ADMISSION_COLS if c in admission_features.columns]
        meta_ordered = meta_ordered.merge(
            admission_features[["sample_id", "split"] + available_adm_cols],
            on=["sample_id", "split"],
            how="left",
        )
        for col in available_adm_cols:
            meta_ordered[col] = meta_ordered[col].fillna(0).astype(np.float32)
        print(f"[INFO] Admission features merged: {available_adm_cols}")
        feature_cols += available_adm_cols

    # Optionally merge ICD comorbidity flags
    if icd_features is not None:
        available_icd_cols = [c for c in ICD_COLS if c in icd_features.columns]
        meta_ordered = meta_ordered.merge(
            icd_features[["sample_id", "split"] + available_icd_cols],
            on=["sample_id", "split"],
            how="left",
        )
        for col in available_icd_cols:
            meta_ordered[col] = meta_ordered[col].fillna(0).astype(np.float32)
        n_present = sum(meta_ordered[c].mean() for c in available_icd_cols)
        print(f"[INFO] ICD flags merged: {available_icd_cols}")
        feature_cols += available_icd_cols

    return meta_ordered[feature_cols]


# ---------------------------------------------------------------------------
# Threshold tuning
# ---------------------------------------------------------------------------

def find_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Return the probability threshold that maximises F1 on the given set."""
    thresholds = np.linspace(0.01, 0.99, 99)
    best_t, best_f1 = 0.5, 0.0
    for t in thresholds:
        f1 = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = t
    return best_t


def evaluate_model(
    model_name: str,
    y_val: np.ndarray,
    val_prob: np.ndarray,
    y_test: np.ndarray,
    test_prob: np.ndarray,
) -> dict:
    """Compute AUROC, AUPRC, P/R/F1 at 0.5 and optimal threshold. Print and return."""
    auroc = roc_auc_score(y_test, test_prob)
    auprc = average_precision_score(y_test, test_prob)

    test_pred_05 = (test_prob >= 0.50).astype(int)
    prec_05 = precision_score(y_test, test_pred_05, zero_division=0)
    rec_05  = recall_score(y_test, test_pred_05, zero_division=0)
    f1_05   = f1_score(y_test, test_pred_05, zero_division=0)

    opt_t = find_best_f1_threshold(y_val, val_prob)
    test_pred_opt = (test_prob >= opt_t).astype(int)
    prec_opt = precision_score(y_test, test_pred_opt, zero_division=0)
    rec_opt  = recall_score(y_test, test_pred_opt, zero_division=0)
    f1_opt   = f1_score(y_test, test_pred_opt, zero_division=0)

    print(f"\n{'=' * 60}")
    print(f"EVALUATION ON TEST SET — {model_name}")
    print("=" * 60)
    print(f"\n  AUROC  : {auroc:.4f}")
    print(f"  AUPRC  : {auprc:.4f}")
    print(f"\n  --- Threshold = 0.50 (default) ---")
    print(f"  Precision : {prec_05:.4f}")
    print(f"  Recall    : {rec_05:.4f}")
    print(f"  F1        : {f1_05:.4f}")
    print(f"\n  --- Optimal threshold = {opt_t:.3f} (max F1 on val set) ---")
    print(f"  Precision : {prec_opt:.4f}")
    print(f"  Recall    : {rec_opt:.4f}")
    print(f"  F1        : {f1_opt:.4f}")
    print("=" * 60)

    return {
        "auroc": auroc,
        "auprc": auprc,
        "threshold_0.50": {"precision": prec_05, "recall": rec_05, "f1": f1_05},
        "optimal_threshold": {
            "threshold": opt_t,
            "precision": prec_opt,
            "recall": rec_opt,
            "f1": f1_opt,
        },
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="XGBoost multimodal ECG + demographics classifier")
    parser.add_argument(
        "--embeddings_dir",
        type=Path,
        default=Path("data/mimic_mace_prepared_allcause/h365/allcause_horizon_run_20260330_164524/embeddings_ogb"),
        help="Directory containing embeddings.npy, labels.npy, splits.npy",
    )
    parser.add_argument(
        "--sqsh",
        type=Path,
        default=None,
        help="Path to the .sqsh archive (will be mounted with squashfuse)",
    )
    parser.add_argument(
        "--sqsh_mount",
        type=Path,
        default=None,
        help="Path to an already-mounted squashfs directory containing {split}_metadata.csv",
    )
    parser.add_argument(
        "--patients_csv",
        type=Path,
        default=Path("hosp/patients.csv.gz"),
        help="Path to MIMIC-IV patients.csv or patients.csv.gz",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=Path("outputs/xgb_multimodal_365d"),
        help="Directory to save the trained model and results",
    )
    parser.add_argument("--n_estimators", type=int, default=2000)
    parser.add_argument("--learning_rate", type=float, default=0.05)
    parser.add_argument("--max_depth", type=int, default=8)
    parser.add_argument("--subsample", type=float, default=0.8)
    parser.add_argument("--colsample_bytree", type=float, default=0.8)
    parser.add_argument("--early_stopping_rounds", type=int, default=50)
    parser.add_argument("--n_jobs", type=int, default=8)
    parser.add_argument(
        "--lab_features_csv",
        type=Path,
        default=None,
        help="(Optional) Path to lab_features.csv produced by extract_lab_features.py. "
             "Adds available lab columns (creatinine, hemoglobin, wbc, potassium, glucose, "
             "sodium, ntprobnp, troponin_i, troponin_t) plus binary missingness indicators.",
    )
    parser.add_argument(
        "--icd_features_csv",
        type=Path,
        default=None,
        help="(Optional) Path to icd_features.csv produced by extract_icd_features.py. "
             "Adds binary comorbidity flags: heart_failure, ckd, diabetes, hypertension, "
             "prior_mi, afib, stroke.",
    )
    parser.add_argument(
        "--admission_features_csv",
        type=Path,
        default=None,
        help="(Optional) Path to admission_features.csv produced by "
             "extract_admission_features.py. Adds prior-admission counts "
             "(n_admissions_12m, any_admission_12m, n_admissions_prior).",
    )
    parser.add_argument(
        "--tabular_only",
        action="store_true",
        help="Train on tabular features ONLY (age + sex + labs + ICDs); drop the "
             "768 ECG embeddings from the feature matrix.",
    )
    parser.add_argument(
        "--exclude_labs",
        type=str,
        default="",
        help="Comma-separated list of lab names to exclude from the feature matrix "
             "(e.g. 'ntprobnp,troponin_t' to drop high-missingness labs).",
    )
    args = parser.parse_args()

    exclude_labs = {x.strip() for x in args.exclude_labs.split(",") if x.strip()}
    if exclude_labs:
        print(f"Excluding labs: {sorted(exclude_labs)}")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load embeddings, labels, splits
    # ------------------------------------------------------------------
    print("Loading embeddings, labels, splits …")
    embeddings = np.load(args.embeddings_dir / "embeddings.npy")   # (N, 768)
    labels     = np.load(args.embeddings_dir / "labels.npy")       # (N,)
    splits_arr = np.load(args.embeddings_dir / "splits.npy", allow_pickle=True)  # (N,)

    print(f"  embeddings : {embeddings.shape}")
    for s in ["train", "val", "test"]:
        n = (splits_arr == s).sum()
        pos = labels[splits_arr == s].sum()
        print(f"  {s:5s} : {n:7,d} samples  ({int(pos):,} positive, {int(n-pos):,} negative)")

    # ------------------------------------------------------------------
    # 2. Load metadata (subject_id) from squashfs + patients demographics
    # ------------------------------------------------------------------
    print("\nLoading metadata from squashfs …")
    with maybe_mount_sqsh(args.sqsh, args.sqsh_mount) as sqsh_root:
        metadata = load_metadata(sqsh_root, splits=["train", "val", "test"])

    print(f"  metadata rows: {len(metadata):,}")

    print("Loading patients demographics …")
    patients = load_patients(args.patients_csv)
    print(f"  patients rows: {len(patients):,}")

    # ------------------------------------------------------------------
    # 3. (Optional) Load pre-extracted lab features
    # ------------------------------------------------------------------
    lab_features = None
    if args.lab_features_csv is not None:
        print(f"\nLoading lab features from {args.lab_features_csv} …")
        lab_features = pd.read_csv(args.lab_features_csv)
        print(f"  lab_features rows: {len(lab_features):,}")
        print(f"  Missing rates:")
        for col in LAB_COLS:
            if col in lab_features.columns:
                pct = 100 * lab_features[col].isna().mean()
                print(f"    {col:15s}: {pct:.1f}% missing")

    icd_features = None
    if args.icd_features_csv is not None:
        print(f"\nLoading ICD features from {args.icd_features_csv} …")
        icd_features = pd.read_csv(args.icd_features_csv,
                                   dtype={c: "int8" for c in ICD_COLS if c != "sample_id"})
        print(f"  icd_features rows: {len(icd_features):,}")
        print(f"  Prevalence:")
        for col in ICD_COLS:
            if col in icd_features.columns:
                pct = 100 * icd_features[col].mean()
                print(f"    {col:15s}: {pct:.1f}%")

    admission_features = None
    if args.admission_features_csv is not None:
        print(f"\nLoading admission features from {args.admission_features_csv} …")
        admission_features = pd.read_csv(args.admission_features_csv)
        print(f"  admission_features rows: {len(admission_features):,}")
        print(f"  Mean per split:")
        print(admission_features.groupby("split")[ADMISSION_COLS].mean())

    # ------------------------------------------------------------------
    # 4. Build unified feature matrix  [ECG_emb(768) | age(1) | sex(1) | labs(5)]
    # ------------------------------------------------------------------
    print("\nBuilding feature matrix …")
    demog = build_feature_matrix(embeddings, splits_arr, metadata, patients,
                                 lab_features, icd_features, admission_features,
                                 exclude_lab_cols=exclude_labs)

    tab_cols = [c for c in demog.columns if c != "split"]
    tab_data = demog[tab_cols].values.astype(np.float32)
    if args.tabular_only:
        X_all = tab_data
    else:
        X_all = np.concatenate([embeddings, tab_data], axis=1)
    y_all = labels.astype(np.int32)
    split_col = demog["split"].values

    n_ecg = 0 if args.tabular_only else embeddings.shape[1]
    n_tab = tab_data.shape[1]
    n_lab_cols = len([c for c in tab_cols if c in LAB_COLS])
    n_missing_cols = len([c for c in tab_cols if c.endswith("_missing")])
    n_icd_cols = len([c for c in tab_cols if c in ICD_COLS])
    parts = ["1 age", "1 sex"]
    if n_lab_cols:     parts.append(f"{n_lab_cols} labs + {n_missing_cols} missing indicators")
    if n_icd_cols:     parts.append(f"{n_icd_cols} ICD flags")
    tab_desc = " + ".join(parts)

    if args.tabular_only:
        print(f"  Feature dim : {X_all.shape[1]}  (TABULAR ONLY: {tab_desc})")
    else:
        print(f"  Feature dim : {X_all.shape[1]}  ({n_ecg} ECG + {tab_desc})")

    X_train = X_all[split_col == "train"]
    y_train = y_all[split_col == "train"]
    X_val   = X_all[split_col == "val"]
    y_val   = y_all[split_col == "val"]
    X_test  = X_all[split_col == "test"]
    y_test  = y_all[split_col == "test"]

    # ------------------------------------------------------------------
    # 5. Train XGBoost
    # ------------------------------------------------------------------
    n_neg_train = int((y_train == 0).sum())
    n_pos_train = int((y_train == 1).sum())
    scale_pos_weight = n_neg_train / n_pos_train
    print(f"\nTraining XGBoost …")
    print(f"  scale_pos_weight = {n_neg_train}/{n_pos_train} = {scale_pos_weight:.4f}")

    xgb_model = xgb.XGBClassifier(
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        max_depth=args.max_depth,
        subsample=args.subsample,
        colsample_bytree=args.colsample_bytree,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        early_stopping_rounds=args.early_stopping_rounds,
        n_jobs=args.n_jobs,
        random_state=42,
        verbosity=1,
    )
    xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=50)
    print(f"  Best iteration: {xgb_model.best_iteration}")

    xgb_val_prob  = xgb_model.predict_proba(X_val)[:, 1]
    xgb_test_prob = xgb_model.predict_proba(X_test)[:, 1]
    xgb_metrics = evaluate_model("XGBoost", y_val, xgb_val_prob, y_test, xgb_test_prob)

    # ------------------------------------------------------------------
    # 6. Train LightGBM
    # ------------------------------------------------------------------
    print(f"\nTraining LightGBM …")

    # Wrap arrays in DataFrames so LightGBM assigns stable feature names
    # (avoids the "fitted with feature names" warning at predict time).
    feature_names = tab_cols  # reuse the list built above
    if args.tabular_only:
        full_feature_names = list(feature_names)
    else:
        full_feature_names = [f"ecg_{i}" for i in range(embeddings.shape[1])] + list(feature_names)
    df_train = pd.DataFrame(X_train, columns=full_feature_names)
    df_val   = pd.DataFrame(X_val,   columns=full_feature_names)
    df_test  = pd.DataFrame(X_test,  columns=full_feature_names)

    # LightGBM notes:
    #   - class_weight='balanced' is more stable than scale_pos_weight in the
    #     sklearn API for heavily imbalanced data.
    #   - num_leaves=255 is the native depth control for leaf-wise trees;
    #     max_depth alone is too restrictive.
    #   - average_precision gives cleaner gradient signal on imbalanced data
    #     compared to plain AUC which saturates quickly.
    lgbm_model = lgbm.LGBMClassifier(
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        num_leaves=255,
        subsample=args.subsample,
        colsample_bytree=args.colsample_bytree,
        class_weight="balanced",
        n_jobs=args.n_jobs,
        random_state=42,
        verbose=-1,
    )
    lgbm_model.fit(
        df_train, y_train,
        eval_set=[(df_val, y_val)],
        eval_metric="average_precision",
        callbacks=[
            lgbm.early_stopping(args.early_stopping_rounds, verbose=False),
            lgbm.log_evaluation(period=50),
        ],
    )
    print(f"  Best iteration: {lgbm_model.best_iteration_}")

    lgbm_val_prob  = lgbm_model.predict_proba(df_val)[:, 1]
    lgbm_test_prob = lgbm_model.predict_proba(df_test)[:, 1]
    lgbm_metrics = evaluate_model("LightGBM", y_val, lgbm_val_prob, y_test, lgbm_test_prob)

    # ------------------------------------------------------------------
    # 7. Save models and results
    # ------------------------------------------------------------------
    xgb_model_path = args.out_dir / "xgb_model.json"
    xgb_model.save_model(str(xgb_model_path))
    print(f"\nXGBoost model saved to {xgb_model_path}")

    lgbm_model_path = args.out_dir / "lgbm_model.txt"
    lgbm_model.booster_.save_model(str(lgbm_model_path))
    print(f"LightGBM model saved to {lgbm_model_path}")

    results = {
        "feature_dim": int(X_all.shape[1]),
        "tabular_only": bool(args.tabular_only),
        "excluded_labs": sorted(exclude_labs),
        "n_ecg_cols": n_ecg,
        "n_tab_cols": n_tab,
        "n_lab_cols": n_lab_cols,
        "n_missing_cols": n_missing_cols,
        "n_icd_cols": n_icd_cols,
        "labs_included": lab_features is not None,
        "icd_included": icd_features is not None,
        "scale_pos_weight": scale_pos_weight,
        "xgboost": {
            **xgb_metrics,
            "best_iteration": int(xgb_model.best_iteration),
        },
        "lightgbm": {
            **lgbm_metrics,
            "best_iteration": int(lgbm_model.best_iteration_),
        },
    }

    results_path = args.out_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {results_path}")


if __name__ == "__main__":
    main()
