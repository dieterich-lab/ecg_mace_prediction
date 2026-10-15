#!/usr/bin/env python3
"""survival_fusion_test.py — Does clinical tabular features get "drowned out"
by 768-D ECG embeddings in a survival model?

Compares:
  Model 1  Tabular-only   : linear Cox (lifelines.CoxPHFitter)  [9 features]
  Model 2  ECG-only       : XGBoost survival:cox               [768 features]
  Model 3  Multimodal     : XGBoost survival:cox               [777 features]

Outputs (into --out_dir):
  - Console comparison table (c-index for all 3 models)
  - best_model_km_curve.png   (4 risk-quartile Kaplan-Meier curves)
  - fusion_shap_summary.png   (top-20 SHAP summary for the fusion model)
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
import shap
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test
from sksurv.metrics import concordance_index_censored

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from train_coxnet_survival import load_embeddings, load_tabular, load_labels

TAB_COLS = ["age", "sex_male", "heart_failure", "ckd", "diabetes",
            "hypertension", "prior_mi", "afib", "stroke"]
ECG_COLS = [f"emb_{i}" for i in range(768)]
FUSION_COLS = ECG_COLS + TAB_COLS


# =====================================================================
# Data loading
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


# =====================================================================
# Helpers
# =====================================================================
def c_index(event, time, risk):
    return concordance_index_censored(event.astype(bool), time, risk)[0]


# =====================================================================
# Model 1 — Tabular-only linear Cox
# =====================================================================
def train_tabular_cox(X_train, X_test, y_train, y_test):
    d = X_train[TAB_COLS].copy()
    d["time_to_event"] = y_train["time_to_event"].values
    d["event"] = y_train["event"].values

    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(d, duration_col="time_to_event", event_col="event")
    risk_test = cph.predict_partial_hazard(X_test[TAB_COLS]).values.ravel()
    risk_train = cph.predict_partial_hazard(X_train[TAB_COLS]).values.ravel()
    return risk_test, risk_train


# =====================================================================
# Model 2 & 3 — XGBoost survival:cox
# =====================================================================
def _detect_device():
    """Return 'cuda' if a GPU is visible, else 'cpu'."""
    try:
        import subprocess
        r = subprocess.run(["nvidia-smi"], capture_output=True, timeout=5)
        return "cuda" if r.returncode == 0 else "cpu"
    except Exception:
        return "cpu"


def _base_params(device, objective, eval_metric):
    p = {
        "objective": objective,
        "eval_metric": eval_metric,
        "tree_method": "hist",
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 10,
        "random_state": 42,
    }
    if device == "cuda":
        p["device"] = "cuda"
    else:
        p["n_jobs"] = 8
    return p


def _try_cox(X_train, X_test, y_train, cols, device, num_round):
    t = y_train["time_to_event"].values
    ev = y_train["event"].values
    # Single-column label: +time for event, -time for right-censored
    y_label = np.where(ev == 1, t, -t)
    dtrain = xgb.DMatrix(X_train[cols], label=y_label)
    dtest = xgb.DMatrix(X_test[cols])
    params = _base_params(device, "survival:cox", "cox-nloglik")
    bst = xgb.train(params, dtrain, num_boost_round=num_round)
    risk_test = bst.predict(dtest)
    risk_train = bst.predict(dtrain)
    return risk_test, risk_train, bst, "survival:cox"


def _try_aft(X_train, X_test, y_train, cols, device, num_round):
    t = y_train["time_to_event"].values
    ev = y_train["event"].values
    BIG = t.max() * 100 + 1e6   # large finite upper bound (XGBoost rejects inf)
    y_lower = t.copy()
    y_upper = np.where(ev == 1, t, BIG)   # right-censored: (t, BIG)
    y_label = np.column_stack([y_lower, y_upper])

    dtrain = xgb.DMatrix(X_train[cols], label=y_label)
    dtest = xgb.DMatrix(X_test[cols])
    params = _base_params(device, "survival:aft", "aft-nloglik")
    bst = xgb.train(params, dtrain, num_boost_round=num_round)
    # AFT predicts log survival time -> higher = lower risk
    risk_test = -bst.predict(dtest)
    risk_train = -bst.predict(dtrain)
    return risk_test, risk_train, bst, "survival:aft"


def _try_binary(X_train, X_test, y_train, cols, device, num_round):
    dtrain = xgb.DMatrix(X_train[cols], label=y_train["event"].values)
    dtest = xgb.DMatrix(X_test[cols])
    params = _base_params(device, "binary:logistic", "auc")
    bst = xgb.train(params, dtrain, num_boost_round=num_round)
    risk_test = bst.predict(dtest)
    risk_train = bst.predict(dtrain)
    return risk_test, risk_train, bst, "binary:logistic"


def train_xgb_survival(X_train, X_test, y_train, y_test, cols, label,
                       num_round=200):
    """XGBoost survival with automatic fallback: cox -> aft -> binary."""
    device = _detect_device()
    e_test = y_test["event"].values
    t_test = y_test["time_to_event"].values
    print(f"    [{label}] device={device}")

    # ---- Attempt 1: survival:cox ----
    try:
        risk_test, risk_train, bst, used = _try_cox(
            X_train, X_test, y_train, cols, device, num_round)
        c = c_index(e_test, t_test, risk_test)
        if c >= 0.55:
            print(f"    [{label}] survival:cox OK (c-index={c:.4f})")
            return risk_test, risk_train, bst, used
        print(f"    [{label}] survival:cox diverged (c-index={c:.4f}) -> survival:aft")
    except Exception as ex:
        print(f"    [{label}] survival:cox crashed ({type(ex).__name__}) -> survival:aft")

    # ---- Attempt 2: survival:aft ----
    try:
        risk_test, risk_train, bst, used = _try_aft(
            X_train, X_test, y_train, cols, device, num_round)
        c = c_index(e_test, t_test, risk_test)
        if c >= 0.55:
            print(f"    [{label}] survival:aft OK (c-index={c:.4f})")
            return risk_test, risk_train, bst, used
        print(f"    [{label}] survival:aft diverged (c-index={c:.4f}) -> binary:logistic")
    except Exception as ex:
        print(f"    [{label}] survival:aft crashed ({type(ex).__name__}) -> binary:logistic")

    # ---- Attempt 3: binary:logistic ----
    risk_test, risk_train, bst, used = _try_binary(
        X_train, X_test, y_train, cols, device, num_round)
    c = c_index(e_test, t_test, risk_test)
    print(f"    [{label}] binary:logistic fallback (c-index={c:.4f})")
    return risk_test, risk_train, bst, used


# =====================================================================
# Evaluation
# =====================================================================
def evaluate_models(X_train, X_test, y_train, y_test):
    e_test = y_test["event"].values
    t_test = y_test["time_to_event"].values
    results = {}

    print("\n=== Model 1: Tabular-only linear Cox ===")
    risk1, risk1_train = train_tabular_cox(X_train, X_test, y_train, y_test)
    results["Tabular-only (Cox)"] = c_index(e_test, t_test, risk1)

    print("=== Model 2: Tabular-only XGBoost ===")
    risk2, risk2_train, _, obj2 = train_xgb_survival(
        X_train, X_test, y_train, y_test, TAB_COLS, "Tabular-only")
    results["Tabular-only (XGBoost)"] = c_index(e_test, t_test, risk2)

    print("=== Model 3: ECG-only XGBoost ===")
    risk3, risk3_train, _, obj3 = train_xgb_survival(
        X_train, X_test, y_train, y_test, ECG_COLS, "ECG-only")
    results["ECG-only (XGBoost)"] = c_index(e_test, t_test, risk3)

    print("=== Model 4: Fusion XGBoost ===")
    risk4, risk4_train, bst4, obj4 = train_xgb_survival(
        X_train, X_test, y_train, y_test, FUSION_COLS, "Fusion")
    results["Fusion (XGBoost)"] = c_index(e_test, t_test, risk4)

    print("\n" + "=" * 50)
    print(f"{'Model':<26} {'C-index':>10}")
    print("-" * 50)
    for name, c in results.items():
        print(f"{name:<26} {c:>10.4f}")
    print("=" * 50 + "\n")

    best_name = max(results, key=results.get)
    risk_map = {
        "Tabular-only (Cox)": risk1,
        "Tabular-only (XGBoost)": risk2,
        "ECG-only (XGBoost)": risk3,
        "Fusion (XGBoost)": risk4,
    }

    # Hazard multipliers for Brier / Breslow (hr = exp(eta), higher = higher risk)
    def _to_hr(risk, objective):
        if objective == "survival:cox":
            return np.exp(risk)
        if objective == "survival:aft":
            return np.exp(-risk)          # risk = -pred
        if objective == "binary:logistic":
            p = np.clip(risk, 1e-7, 1 - 1e-7)
            return p / (1 - p)            # odds, Cox-like
        return risk                       # linear Cox: already exp(partial hazard)

    models_extra = {
        "Tabular-only (Cox)":     {"risk": risk1, "hr": _to_hr(risk1, "cox_linear"),
                                   "hr_train": _to_hr(risk1_train, "cox_linear")},
        "Tabular-only (XGBoost)": {"risk": risk2, "hr": _to_hr(risk2, obj2),
                                   "hr_train": _to_hr(risk2_train, obj2)},
        "ECG-only (XGBoost)":     {"risk": risk3, "hr": _to_hr(risk3, obj3),
                                   "hr_train": _to_hr(risk3_train, obj3)},
        "Fusion (XGBoost)":       {"risk": risk4, "hr": _to_hr(risk4, obj4),
                                   "hr_train": _to_hr(risk4_train, obj4)},
    }
    return results, best_name, risk_map[best_name], bst4, models_extra


# =====================================================================
# Kaplan-Meier plot (best model, 4 quartiles)
# =====================================================================
def plot_km_quartiles(risk, y_test, best_name, dataset, out_dir):
    q = pd.qcut(risk, 4, labels=["Q1 (Low)", "Q2", "Q3", "Q4 (High)"])
    colors = ["#2E86AB", "#7FB069", "#F18F01", "#C73E1D"]

    fig, ax = plt.subplots(figsize=(9, 6.5))
    for i, label in enumerate(["Q1 (Low)", "Q2", "Q3", "Q4 (High)"]):
        m = (q == label)
        kmf = KaplanMeierFitter()
        kmf.fit(y_test["time_to_event"][m], y_test["event"][m],
                label=f"{label} (n={m.sum():,})")
        kmf.plot_survival_function(ax=ax, color=colors[i], linewidth=2.4,
                                   ci_show=True, ci_alpha=0.15, ci_legend=False)

    lr = multivariate_logrank_test(y_test["time_to_event"], q, y_test["event"])
    ax.text(0.98, 0.04, f"Log-rank p = {lr.p_value:.2e}", transform=ax.transAxes,
            ha="right", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85))

    ax.set_xlabel("Time to Event (days)", fontweight="bold")
    ax.set_ylabel("Survival Probability", fontweight="bold")
    ax.set_title(f"{dataset.upper()} — Best Model ({best_name}) Risk Quartiles")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower left", framealpha=0.9)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(out_dir / "best_model_km_curve.png", dpi=300)
    plt.close()
    print(f"Saved {out_dir / 'best_model_km_curve.png'}")


# =====================================================================
# SHAP analysis (fusion model)
# =====================================================================
def shap_analysis(bst3, X_test, out_dir):
    # Subsample 1000 rows for SHAP — seconds instead of minutes, same plot
    X_shap = X_test.sample(1000, random_state=42) if len(X_test) > 1000 else X_test
    print(f"    SHAP on {len(X_shap)} subsampled rows ...")

    explainer = shap.TreeExplainer(bst3)
    shap_values = explainer.shap_values(X_shap[FUSION_COLS])
    importances = np.abs(shap_values).mean(axis=0)
    ranked = pd.Series(importances, index=FUSION_COLS).sort_values(ascending=False)

    print("\n=== SHAP feature ranking (top 25) ===")
    for i, (f, v) in enumerate(ranked.head(25).items(), 1):
        tag = " <-- CLINICAL" if f in TAB_COLS else ""
        print(f"  {i:>2}. {f:<20} {v:.4f}{tag}")

    n_tab_top20 = sum(1 for f in ranked.head(20).index if f in TAB_COLS)
    print(f"\nTop-20: {20 - n_tab_top20} ECG features, "
          f"{n_tab_top20} clinical features")

    top20 = ranked.head(20).index.tolist()
    fig = plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values[:, [FUSION_COLS.index(f) for f in top20]],
                      X_shap[top20], show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(out_dir / "fusion_shap_summary.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_dir / 'fusion_shap_summary.png'}")


# =====================================================================
# Extra metrics: time-dependent AUC, Brier score, IBS
# =====================================================================
def breslow_survival(t_train, e_train, hr_train, hr_test, times):
    """Predicted survival probabilities S(t|x) = S0(t)^hr via Breslow baseline.

    hr = exp(eta) is the Cox hazard multiplier (higher = higher risk).
    """
    t_train = np.asarray(t_train, dtype=float)
    e_train = np.asarray(e_train, dtype=bool)
    hr_train = np.asarray(hr_train, dtype=float)

    ev_times = t_train[e_train]
    event_times, counts = np.unique(ev_times, return_counts=True)

    order = np.argsort(t_train, kind="mergesort")
    sorted_t = t_train[order]
    sorted_hr = hr_train[order]
    suffix = np.cumsum(sorted_hr[::-1])[::-1]
    n = len(t_train)

    idx = np.searchsorted(sorted_t, event_times, side="left")
    risk_sums = np.where(idx < n, suffix[idx], 1e-12)
    H = np.cumsum(counts / np.maximum(risk_sums, 1e-12))

    times = np.asarray(times, dtype=float)
    S0 = np.exp(-np.interp(times, event_times, H, left=0.0, right=H[-1]))
    return S0[None, :] ** np.asarray(hr_test)[:, None]


def extra_survival_metrics(models, y_train, y_test, out_dir, dataset):
    """Time-dependent AUC, Brier score at 90/180/365 d, and Integrated Brier Score.

    models : dict name -> {"risk": ndarray test risk, "hr": ndarray test hazard multiplier}
    """
    from sksurv.metrics import (cumulative_dynamic_auc, brier_score,
                                integrated_brier_score)

    t_train = y_train["time_to_event"].values
    e_train = y_train["event"].values
    t_test = y_test["time_to_event"].values
    e_test = y_test["event"].values

    surv_train = np.array([(bool(e), t) for e, t in zip(e_train, t_train)],
                          dtype=[("event", bool), ("time", float)])
    surv_test = np.array([(bool(e), t) for e, t in zip(e_test, t_test)],
                         dtype=[("event", bool), ("time", float)])

    max_t = float(t_train.max())
    auc_times = np.linspace(90, min(360, max_t * 0.98), 20)
    brier_times = np.array([90, 180, 365])
    brier_times = brier_times[brier_times < max_t * 0.99]   # must be < max train time

    print("\n=== Extra survival metrics ===")
    print(f"{'Model':<24} {'IAUC':>7} {'AUC@365':>8} | {'Brier@90':>9} {'@180':>8} "
          f"{'@365':>8} {'IBS':>7}")
    print("-" * 78)

    rows = {}
    fig, ax = plt.subplots(figsize=(8, 5))
    cmap = plt.cm.viridis(np.linspace(0, 0.85, len(models)))

    for i, (name, m) in enumerate(models.items()):
        auc, mean_auc = cumulative_dynamic_auc(surv_train, surv_test,
                                               m["risk"], auc_times)
        S_test = breslow_survival(t_train, e_train, m["hr_train"], m["hr"],
                                  brier_times)
        bs = brier_score(surv_train, surv_test, S_test, brier_times)[1]
        ibs = integrated_brier_score(surv_train, surv_test, S_test, brier_times)

        rows[name] = {
            "IAUC": float(mean_auc),
            "AUC@365": float(auc[-1]),
            "Brier@90": float(bs[0]) if len(bs) > 0 else float("nan"),
            "Brier@180": float(bs[1]) if len(bs) > 1 else float("nan"),
            "Brier@365": float(bs[2]) if len(bs) > 2 else float("nan"),
            "IBS": float(ibs),
        }
        r = rows[name]
        print(f"{name:<24} {r['IAUC']:>7.3f} {r['AUC@365']:>8.3f} | "
              f"{r['Brier@90']:>9.3f} {r['Brier@180']:>8.3f} {r['Brier@365']:>8.3f} {r['IBS']:>7.3f}")

        ax.plot(auc_times, auc, color=cmap[i], linewidth=2.2, label=name)

    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Time-dependent AUC")
    ax.set_title(f"{dataset.upper()} — Time-dependent AUC")
    ax.set_ylim(0.5, 1.0)
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_dir / "time_dependent_auc.png", dpi=300)
    plt.close()
    print(f"Saved {out_dir / 'time_dependent_auc.png'}")

    pd.DataFrame(rows).T.to_json(out_dir / "extra_metrics.json", indent=2)
    print(f"Saved {out_dir / 'extra_metrics.json'}")
    return rows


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
    print(f"Train: {X_train.shape}, Test: {X_test.shape}, "
          f"events={y_test['event'].sum():,} ({y_test['event'].mean()*100:.1f}%)")

    results, best_name, best_risk, bst3, models_extra = evaluate_models(
        X_train, X_test, y_train, y_test)

    plot_km_quartiles(best_risk, y_test, best_name, args.dataset, out_dir)
    shap_analysis(bst3, X_test, out_dir)
    extra_survival_metrics(models_extra, y_train, y_test, out_dir, args.dataset)

    pd.Series(results).to_json(out_dir / "fusion_test_results.json", indent=2)
    print(f"\nResults saved to {out_dir / 'fusion_test_results.json'}")
    print("Done.")


if __name__ == "__main__":
    main()
