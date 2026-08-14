#!/usr/bin/env python3
"""Optuna hyperparameter sweep for LightGBM on the multimodal ECG dataset.

Optimises AUPRC on the validation set.  Saves the best hyperparameters to
<out_dir>/lgbm_best_params.json and trains a final model with those params,
saving it to <out_dir>/lgbm_optimised_model.txt and metrics to
<out_dir>/lgbm_optimised_results.json.

Search space
------------
  num_leaves          : 64 – 512
  learning_rate       : 0.005 – 0.2  (log-uniform)
  min_data_in_leaf    : 20 – 300
  feature_fraction    : 0.5 – 1.0   (= colsample_bytree)
  bagging_fraction    : 0.5 – 1.0   (= subsample)
  bagging_freq        : 1 – 7
  lambda_l1           : 1e-8 – 10   (log-uniform)
  lambda_l2           : 1e-8 – 10   (log-uniform)

Usage
-----
python mimic_iv/src/optimize_lgbm.py \\
    --embeddings_dir  data/mimic_mace_prepared_allcause/h365/.../embeddings_ogb \\
    --sqsh            archives/allcause_horizon_365d_data.sqsh \\
    --patients_csv    hosp/patients.csv.gz \\
    --lab_features_csv outputs/xgb_multimodal_365d/lab_features.csv \\
    --icd_features_csv outputs/xgb_multimodal_365d/icd_features.csv \\
    --out_dir         outputs/xgb_multimodal_365d \\
    --n_trials        50 \\
    --n_jobs          16
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import lightgbm as lgbm
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score

# Silence optuna's verbose trial logs; we print our own summary
optuna.logging.set_verbosity(optuna.logging.WARNING)

# Reuse data-loading helpers from the training script
import sys
sys.path.insert(0, str(Path(__file__).parent))
from train_xgboost_multimodal import (
    maybe_mount_sqsh,
    load_metadata,
    load_patients,
    build_feature_matrix,
    find_best_f1_threshold,
    LAB_COLS,
)

ICD_COLS = [
    "heart_failure", "ckd", "diabetes", "hypertension", "prior_mi", "afib", "stroke"
]


def load_icd_features(icd_csv: Path) -> pd.DataFrame:
    return pd.read_csv(icd_csv, dtype={c: "int8" for c in ICD_COLS})


def build_full_feature_matrix(
    embeddings: np.ndarray,
    splits_arr: np.ndarray,
    metadata: pd.DataFrame,
    patients: pd.DataFrame,
    lab_features: pd.DataFrame | None,
    icd_features: pd.DataFrame | None,
) -> pd.DataFrame:
    """Extend build_feature_matrix with optional ICD comorbidity flags."""
    demog = build_feature_matrix(embeddings, splits_arr, metadata, patients, lab_features)

    if icd_features is not None:
        # build_feature_matrix already enforces train→val→test row order via
        # the split column; we merge on (sample_id, split)
        demog = demog.reset_index(drop=True)

        # Reconstruct sample_id column in the same row order
        meta_ordered = pd.concat(
            [metadata[metadata["split"] == s] for s in ["train", "val", "test"]],
            ignore_index=True,
        )
        demog.insert(0, "sample_id", meta_ordered["sample_id"].values)

        avail_icd = [c for c in ICD_COLS if c in icd_features.columns]
        demog = demog.merge(
            icd_features[["sample_id", "split"] + avail_icd],
            on=["sample_id", "split"],
            how="left",
        )
        for col in avail_icd:
            demog[col] = demog[col].fillna(0).astype(np.float32)

        demog = demog.drop(columns=["sample_id"])

    return demog


def make_datasets(args: argparse.Namespace):
    """Load everything and return (df_train, df_val, df_test, y_train, y_val, y_test, feature_names)."""
    print("Loading embeddings …")
    embeddings = np.load(args.embeddings_dir / "embeddings.npy")
    labels     = np.load(args.embeddings_dir / "labels.npy")
    splits_arr = np.load(args.embeddings_dir / "splits.npy", allow_pickle=True)

    print("Loading metadata …")
    with maybe_mount_sqsh(args.sqsh, args.sqsh_mount) as sqsh_root:
        metadata = load_metadata(sqsh_root, splits=["train", "val", "test"])

    patients = load_patients(args.patients_csv)

    lab_features = None
    if args.lab_features_csv is not None and args.lab_features_csv.exists():
        print("Loading lab features …")
        lab_features = pd.read_csv(args.lab_features_csv)

    icd_features = None
    if args.icd_features_csv is not None and args.icd_features_csv.exists():
        print("Loading ICD features …")
        icd_features = load_icd_features(args.icd_features_csv)

    print("Building feature matrix …")
    demog = build_full_feature_matrix(
        embeddings, splits_arr, metadata, patients, lab_features, icd_features
    )

    tab_cols = [c for c in demog.columns if c != "split"]
    tab_data = demog[tab_cols].values.astype(np.float32)
    X_all = np.concatenate([embeddings, tab_data], axis=1)
    y_all = labels.astype(np.int32)
    split_col = demog["split"].values

    ecg_names = [f"ecg_{i}" for i in range(embeddings.shape[1])]
    feature_names = ecg_names + tab_cols

    X_train = X_all[split_col == "train"]
    y_train = y_all[split_col == "train"]
    X_val   = X_all[split_col == "val"]
    y_val   = y_all[split_col == "val"]
    X_test  = X_all[split_col == "test"]
    y_test  = y_all[split_col == "test"]

    print(f"  Feature dim: {X_all.shape[1]}")
    for s, n, y in [("train", len(y_train), y_train), ("val", len(y_val), y_val), ("test", len(y_test), y_test)]:
        print(f"  {s}: {n:,}  ({y.sum():,} pos)")

    df_train = pd.DataFrame(X_train, columns=feature_names)
    df_val   = pd.DataFrame(X_val,   columns=feature_names)
    df_test  = pd.DataFrame(X_test,  columns=feature_names)

    return df_train, df_val, df_test, y_train, y_val, y_test, feature_names


def make_objective(df_train, df_val, y_train, y_val, n_jobs: int, n_estimators: int, early_stopping: int):
    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators":       n_estimators,
            "learning_rate":      trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
            "num_leaves":         trial.suggest_int("num_leaves", 64, 512),
            "min_data_in_leaf":   trial.suggest_int("min_data_in_leaf", 20, 300),
            "feature_fraction":   trial.suggest_float("feature_fraction", 0.5, 1.0),
            "bagging_fraction":   trial.suggest_float("bagging_fraction", 0.5, 1.0),
            "bagging_freq":       trial.suggest_int("bagging_freq", 1, 7),
            "lambda_l1":          trial.suggest_float("lambda_l1", 1e-8, 10.0, log=True),
            "lambda_l2":          trial.suggest_float("lambda_l2", 1e-8, 10.0, log=True),
            "class_weight":       "balanced",
            "n_jobs":             n_jobs,
            "random_state":       42,
            "verbose":            -1,
        }
        model = lgbm.LGBMClassifier(**params)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(
                df_train, y_train,
                eval_set=[(df_val, y_val)],
                eval_metric="average_precision",
                callbacks=[
                    lgbm.early_stopping(early_stopping, verbose=False),
                    lgbm.log_evaluation(period=-1),
                ],
            )
        val_prob = model.predict_proba(df_val)[:, 1]
        return average_precision_score(y_val, val_prob)

    return objective


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Optuna LightGBM hyperparameter sweep for multimodal ECG + labs + ICD"
    )
    parser.add_argument("--embeddings_dir", type=Path,
        default=Path("data/mimic_mace_prepared_allcause/h365/allcause_horizon_run_20260330_164524/embeddings_ogb"))
    parser.add_argument("--sqsh", type=Path, default=None)
    parser.add_argument("--sqsh_mount", type=Path, default=None)
    parser.add_argument("--patients_csv", type=Path, default=Path("hosp/patients.csv.gz"))
    parser.add_argument("--lab_features_csv", type=Path,
        default=Path("data/mimic_mace_prepared_allcause/h365/xgb_multimodal_365d/lab_features.csv"))
    parser.add_argument("--icd_features_csv", type=Path,
        default=Path("outputs/xgb_multimodal_365d/icd_features.csv"))
    parser.add_argument("--out_dir", type=Path, default=Path("outputs/xgb_multimodal_365d"))
    parser.add_argument("--n_trials", type=int, default=50)
    parser.add_argument("--n_estimators", type=int, default=2000)
    parser.add_argument("--early_stopping_rounds", type=int, default=50)
    parser.add_argument("--n_jobs", type=int, default=16)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    df_train, df_val, df_test, y_train, y_val, y_test, feature_names = make_datasets(args)

    # ------------------------------------------------------------------
    # Optuna sweep
    # ------------------------------------------------------------------
    print(f"\nStarting Optuna sweep ({args.n_trials} trials) …")
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    objective = make_objective(
        df_train, df_val, y_train, y_val,
        n_jobs=args.n_jobs,
        n_estimators=args.n_estimators,
        early_stopping=args.early_stopping_rounds,
    )
    study.optimize(objective, n_trials=args.n_trials, show_progress_bar=True)

    best_params = study.best_params
    best_val_auprc = study.best_value
    print(f"\nBest val AUPRC : {best_val_auprc:.4f}")
    print(f"Best params    : {best_params}")

    params_path = args.out_dir / "lgbm_best_params.json"
    with open(params_path, "w") as f:
        json.dump({"val_auprc": best_val_auprc, "params": best_params}, f, indent=2)
    print(f"Saved best params to {params_path}")

    # ------------------------------------------------------------------
    # Final model with best params
    # ------------------------------------------------------------------
    print("\nTraining final LightGBM with best params …")
    final_params = {
        **best_params,
        "n_estimators":   args.n_estimators,
        "class_weight":   "balanced",
        "n_jobs":         args.n_jobs,
        "random_state":   42,
        "verbose":        -1,
    }
    final_model = lgbm.LGBMClassifier(**final_params)
    final_model.fit(
        df_train, y_train,
        eval_set=[(df_val, y_val)],
        eval_metric="average_precision",
        callbacks=[
            lgbm.early_stopping(args.early_stopping_rounds, verbose=False),
            lgbm.log_evaluation(period=50),
        ],
    )
    print(f"  Best iteration: {final_model.best_iteration_}")

    val_prob  = final_model.predict_proba(df_val)[:, 1]
    test_prob = final_model.predict_proba(df_test)[:, 1]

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
    print("EVALUATION ON TEST SET — LightGBM (Optuna-tuned + ICD features)")
    print("=" * 60)
    print(f"\n  AUROC  : {auroc:.4f}")
    print(f"  AUPRC  : {auprc:.4f}")
    print(f"\n  --- Threshold = 0.50 ---")
    print(f"  Precision : {prec_05:.4f}  Recall : {rec_05:.4f}  F1 : {f1_05:.4f}")
    print(f"\n  --- Optimal threshold = {opt_t:.3f} ---")
    print(f"  Precision : {prec_opt:.4f}  Recall : {rec_opt:.4f}  F1 : {f1_opt:.4f}")
    print("=" * 60)

    model_path = args.out_dir / "lgbm_optimised_model.txt"
    final_model.booster_.save_model(str(model_path))
    print(f"\nModel saved to {model_path}")

    results = {
        "auroc": auroc, "auprc": auprc,
        "threshold_0.50":    {"precision": prec_05, "recall": rec_05, "f1": f1_05},
        "optimal_threshold": {"threshold": opt_t, "precision": prec_opt,
                              "recall": rec_opt, "f1": f1_opt},
        "best_iteration": int(final_model.best_iteration_),
        "best_params": best_params,
        "optuna_best_val_auprc": best_val_auprc,
        "n_trials": args.n_trials,
    }
    results_path = args.out_dir / "lgbm_optimised_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {results_path}")


if __name__ == "__main__":
    main()
