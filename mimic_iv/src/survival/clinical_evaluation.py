#!/usr/bin/env python3
"""clinical_evaluation.py — rigorous clinical evaluation of the fusion
XGBoost survival model (objective='survival:cox').

Produces three outputs:
  1. Bootstrap 95% confidence intervals for C-index and time-dependent AUROC@365
  2. Brier Skill Score (BSS) at 364 days (365 is the censoring boundary -> NaN)
  3. Decision Curve Analysis (DCA) at 365 days (dcurves, with IPCW censoring)

Usage:
  python mimic_iv/src/survival/clinical_evaluation.py \
      --emb_dir data/mimic_cox_embeddings \
      --label_dir data/mimic_cox_labels \
      --tabular_dir data/mimic_cox_embeddings \
      --out_dir outputs/clinical_eval_mimic \
      --dataset mimic
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import xgboost as xgb
import dcurves
from sksurv.metrics import (concordance_index_censored,
                            cumulative_dynamic_auc, brier_score)
from sksurv.nonparametric import kaplan_meier_estimator

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from train_coxnet_survival import load_embeddings, load_tabular, load_labels

TAB_COLS = ["age", "sex_male", "heart_failure", "ckd", "diabetes",
            "hypertension", "prior_mi", "afib", "stroke"]
ECG_COLS = [f"emb_{i}" for i in range(768)]
FUSION_COLS = ECG_COLS + TAB_COLS

RNG = np.random.default_rng(42)


# =====================================================================
# Data + model setup
# =====================================================================
def load_data(emb_dir, label_dir, tab_dir):
    def build(split):
        emb = load_embeddings(emb_dir, split).astype(np.float32)
        tab = np.nan_to_num(load_tabular(tab_dir, split).astype(np.float32), nan=0.0)
        e, t = load_labels(label_dir, split)
        X = pd.DataFrame(np.concatenate([emb, tab], axis=1), columns=FUSION_COLS)
        y = pd.DataFrame({"time_to_event": t, "event": e.astype(int)})
        return X, y

    X_train, y_train = build("train")
    X_test, y_test = build("test")
    return X_train, X_test, y_train, y_test


def to_structured(y_df):
    """pandas -> scikit-survival structured array (event, time)."""
    return np.array([(bool(e), t) for e, t in
                     zip(y_df["event"].values, y_df["time_to_event"].values)],
                    dtype=[("event", bool), ("time", float)])


def train_fusion_model(X_train, y_train):
    t = y_train["time_to_event"].values
    ev = y_train["event"].values
    y_label = np.where(ev == 1, t, -t)          # +time event, -time censored
    dtrain = xgb.DMatrix(X_train[FUSION_COLS], label=y_label)
    params = {
        "objective": "survival:cox",
        "eval_metric": "cox-nloglik",
        "tree_method": "hist",
        "max_depth": 6, "learning_rate": 0.05,
        "subsample": 0.8, "colsample_bytree": 0.8,
        "min_child_weight": 10, "random_state": 42, "n_jobs": 8,
    }
    bst = xgb.train(params, dtrain, num_boost_round=200)
    return bst


def breslow_survival(t_train, e_train, hr_train, hr_test, times):
    """S(t|x) = S0(t)^hr via Breslow baseline hazard."""
    t_train = np.asarray(t_train, dtype=float)
    e_train = np.asarray(e_train, dtype=bool)
    hr_train = np.asarray(hr_train, dtype=float)

    ev_times = t_train[e_train]
    event_times, counts = np.unique(ev_times, return_counts=True)
    order = np.argsort(t_train, kind="mergesort")
    sorted_hr = hr_train[order]
    suffix = np.cumsum(sorted_hr[::-1])[::-1]
    idx = np.searchsorted(t_train[order], event_times, side="left")
    risk_sums = np.where(idx < len(t_train), suffix[idx], 1e-12)
    H = np.cumsum(counts / np.maximum(risk_sums, 1e-12))

    times = np.asarray(times, dtype=float)
    S0 = np.exp(-np.interp(times, event_times, H, left=0.0, right=H[-1]))
    return S0[None, :] ** np.asarray(hr_test)[:, None]


# =====================================================================
# 1. Bootstrap 95% CI
# =====================================================================
def bootstrap_ci(risk_test, y_train_struct, y_test_struct, t_eval=364.0,
                 n_boot=1000):
    """Bootstrap 95% CI for C-index and time-dependent AUROC."""
    e_test = y_test_struct["event"].astype(bool)
    t_test = y_test_struct["time"].astype(float)
    n = len(t_test)

    c_indices = np.empty(n_boot)
    aucs = np.empty(n_boot)

    for b in range(n_boot):
        idx = RNG.integers(0, n, n)
        e_b = e_test[idx]
        t_b = t_test[idx]
        r_b = risk_test[idx]
        y_b = np.array([(bool(e), t) for e, t in zip(e_b, t_b)],
                       dtype=[("event", bool), ("time", float)])

        c_indices[b] = concordance_index_censored(e_b, t_b, r_b)[0]
        auc, _ = cumulative_dynamic_auc(
            y_train_struct, y_b, r_b, times=np.array([t_eval]))
        aucs[b] = auc[0]

        if (b + 1) % 200 == 0:
            print(f"    bootstrap {b+1}/{n_boot}", flush=True)

    def summarize(name, arr):
        lo, hi = np.percentile(arr, [2.5, 97.5])
        print(f"  {name}: {arr.mean():.4f} [95% CI: {lo:.4f}-{hi:.4f}]")

    print(f"\n=== Bootstrap 95% Confidence Intervals (n={n_boot}, @{t_eval:.0f}d) ===")
    summarize("C-index", c_indices)
    summarize(f"AUROC@{t_eval:.0f}", aucs)
    return {"c_index": c_indices, "auc": aucs}


# =====================================================================
# 2. Brier Skill Score
# =====================================================================
def brier_skill_score(risk_test, hr_train, hr_test, y_train_df, y_train_struct,
                      y_test_struct, t_eval=364.0):
    """BSS = 1 - (model Brier / KM-null Brier)."""
    t_train = y_train_df["time_to_event"].values
    e_train = y_train_df["event"].values
    t_test = y_test_struct["time"].astype(float)

    # Model survival probabilities at t_eval
    S_model = breslow_survival(t_train, e_train, hr_train, hr_test, [t_eval])
    model_brier = brier_score(y_train_struct, y_test_struct, S_model,
                              np.array([t_eval]))[1][0]

    # Kaplan-Meier null model (same survival for everyone)
    times_km, surv_km = kaplan_meier_estimator(e_train.astype(bool), t_train)
    s_null = float(np.interp(t_eval, times_km, surv_km, right=surv_km[-1]))
    S_null = np.full((len(t_test), 1), s_null)
    null_brier = brier_score(y_train_struct, y_test_struct, S_null,
                             np.array([t_eval]))[1][0]

    bss = 1.0 - model_brier / null_brier

    print("\n=== Brier Skill Score ===")
    print(f"  Evaluation time: {t_eval:.0f} days")
    print(f"  Model Brier: {model_brier:.4f}")
    print(f"  Null (KM) Brier: {null_brier:.4f}")
    print(f"  Brier Skill Score: {bss:.4f}")
    return model_brier, null_brier, bss


# =====================================================================
# 3. Decision Curve Analysis
# =====================================================================
def decision_curve(risk_test, hr_train, hr_test, y_train_df, y_test_df,
                   out_dir, dataset, time_eval=364.0):
    """Net benefit across thresholds using dcurves (IPCW for censoring)."""
    t_train = y_train_df["time_to_event"].values
    e_train = y_train_df["event"].values

    # P(event by time_eval) = 1 - S(time_eval|x)
    S = breslow_survival(t_train, e_train, hr_train, hr_test, [time_eval])
    p_event = 1.0 - S.ravel()

    dca_df = pd.DataFrame({
        "event": y_test_df["event"].values,
        "time_to_event": y_test_df["time_to_event"].values,
        "model_risk": p_event,
    })

    thresholds = np.arange(0.01, 0.51, 0.01)
    res = dcurves.dca(
        data=dca_df,
        outcome="event",
        modelnames=["model_risk"],
        thresholds=thresholds,
        time=time_eval,
        time_to_outcome_col="time_to_event",
    )

    # Pivot to wide for plotting: rows=threshold, cols=model, value=net_benefit
    piv = res.pivot_table(index="threshold", columns="model",
                          values="net_benefit")

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = {"model_risk": "#C73E1D", "all": "#555555", "none": "#2E86AB"}
    for col in piv.columns:
        label = {"model_risk": "XGBoost Model", "all": "Treat All",
                 "none": "Treat None"}.get(col, col)
        ls = "-" if col == "model_risk" else "--"
        ax.plot(piv.index, piv[col], color=colors.get(col, "black"),
                linewidth=2.2, linestyle=ls, label=label)

    ax.set_xlabel("Threshold Probability", fontweight="bold")
    ax.set_ylabel("Net Benefit", fontweight="bold")
    ax.set_title(f"{dataset.upper()} — Decision Curve at {time_eval:.0f} days",
                 fontweight="bold")
    ax.set_xlim(0, 0.5)
    ax.legend(loc="upper right", framealpha=0.9)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_dir / "dca_plot_365d.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\nSaved {out_dir / 'dca_plot_365d.png'}")

    res.to_csv(out_dir / "dca_net_benefit.csv", index=False)
    print(f"Saved {out_dir / 'dca_net_benefit.csv'}")
    return res


# =====================================================================
# Main
# =====================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--emb_dir", required=True)
    parser.add_argument("--label_dir", required=True)
    parser.add_argument("--tabular_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--dataset", default="mimic")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading data for {args.dataset.upper()} ...")
    X_train, X_test, y_train, y_test = load_data(
        args.emb_dir, args.label_dir, args.tabular_dir)
    print(f"Train {X_train.shape}, Test {X_test.shape}, "
          f"events={y_test['event'].sum():,}")

    y_train_struct = to_structured(y_train)
    y_test_struct = to_structured(y_test)

    print("Training XGBoost survival:cox fusion model ...")
    bst = train_fusion_model(X_train, y_train)

    # Risk = log hazard (margin). hr = exp(risk), clipped to avoid overflow
    # that would corrupt the Breslow baseline (negative BSS).
    dtest = xgb.DMatrix(X_test[FUSION_COLS])
    dtrain = xgb.DMatrix(X_train[FUSION_COLS])
    risk_test = bst.predict(dtest)
    risk_train = bst.predict(dtrain)
    hr_test = np.exp(np.clip(risk_test, -15, 15))
    hr_train = np.exp(np.clip(risk_train, -15, 15))

    c = concordance_index_censored(y_test_struct["event"].astype(bool),
                                   y_test_struct["time"], risk_test)[0]
    print(f"Fusion model C-index: {c:.4f}\n")

    bootstrap_ci(risk_test, y_train_struct, y_test_struct, t_eval=364.0, n_boot=1000)
    brier_skill_score(risk_test, hr_train, hr_test, y_train,
                      y_train_struct, y_test_struct, t_eval=364.0)
    decision_curve(risk_test, hr_train, hr_test, y_train, y_test,
                   out_dir, args.dataset, time_eval=364.0)

    print("\nDone.")


if __name__ == "__main__":
    main()
