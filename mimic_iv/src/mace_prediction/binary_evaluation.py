#!/usr/bin/env python3
"""binary_evaluation.py — TRIPOD-AI compliant evaluation of 1-year MACE
binary classification models across MIMIC, HEEDB, DZHK, Heidelberg, Emory.

Inputs (from build_binary_results_dfs.py):
  results_dfs.pkl  : dict cohort -> DataFrame(y_true, prob_ecg_only,
                     prob_fusion, age, sex_binary)
  fusion_model_{mimic,heedb}.pkl  : trained LightGBM fusion models (SHAP)
  X_fusion_{mimic,heedb}_test.npz : feature matrix for SHAP

Six tasks:
  1. Bootstrapped 95% CI for AUROC/AUPRC (all cohorts, both models)
  1b. Bootstrapped 95% CI for C-index (time-to-event, where available)
  2. DeLong's test  (MIMIC, HEEDB)
  2b. Paired bootstrap C-index test (ECG-only vs fusion)
  3. Subgroup fairness (MIMIC, HEEDB: sex, age>=65) + forest plot
  4. Calibration: Brier + reliability diagram (fusion internal, ECG-only external)
  5. Decision Curve Analysis (fusion internal, ECG-only external)
  6. SHAP feature importance (bar + beeswarm, renamed features)
  7. Confusion matrices (F1-optimal threshold, dev cohort)
  8. Time-dependent AUROC (Day 30-365) — survival
  9. 365-day calibration curve (observed vs predicted, KM) — survival

All metrics saved to *_metrics.json; plots saved to *_plots.png, so re-plotting
is independent of metric computation. Survival metrics require a `time_to_event`
column in results_dfs.pkl (added by build_binary_results_dfs.py).
"""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import rankdata, norm
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
                             precision_recall_curve, confusion_matrix, f1_score)
from sklearn.calibration import CalibrationDisplay, calibration_curve
import dcurves
from sksurv.metrics import cumulative_dynamic_auc
from lifelines import KaplanMeierFitter
# fast numba C-index (sksurv concordance_index_censored is O(n^2)-slow on 650K Emory)
from survival_metrics import fast_cindex, cindex_bootstrap, paired_cindex_test
# shared paper-figure geometry: max 2 panels per row so panels stay legible after
# the ~2x downscale to page width (see fig_layout docstring)
from fig_layout import paper_grid, flat_axes, hide_unused, save as save_fig
# Arm registry + label resolution live in a dependency-free module so the helper
# scripts do not have to import this one (and so calibration_report can import it
# without a cycle).
from arm_registry import (MODEL_COLS, MODEL_BY_COL, FUSION_COLS,  # noqa: F401
                          ECG_ONLY_LABEL, resolve_label, model_cols_for,
                          cols_for, foreign_cols_for,
                          CLASS_COLS, PAIRINGS, class_cols_for, pairings_for,
                          INTERNAL_COLS, EXTERNAL_COLS, is_internal)
# Task 4 lives in its own module so the full run and the targeted recalibration run
# (run_calibration_only.py) share one implementation.
from calibration_report import (run_calibration, present_models,
                                calibrated_arrays as load_calibrated_arrays)

TAB_COLS = ["age", "sex_male", "heart_failure", "ckd", "diabetes",
            "hypertension", "prior_mi", "afib", "stroke", "hyperlipidemia",
            "pad", "valvular_heart_disease", "congenital_heart_disease",
            "abdominal_aortic_aneurysm", "coronary_artery_disease", "cancer"]
ECG_COLS = [f"emb_{i}" for i in range(768)]

# Models reported per cohort (columns present in results_dfs.pkl):
#   ECG-only (MIMIC-GPU4)      : ECG-FM alone, MIMIC fine-tune (model of record)
#   ECG-only (HEEDB-v5)        : ECG-FM alone, HEEDB fine-tune (external head-to-head)
#   Tabular-only (31, +labs)   : age/sex + 6 labs + 6 missing + 14 ICD + 3 adm
#   Tabular-only (19, no labs) : age/sex + 14 ICD + 3 adm
#   Tabular-only (16, deploy)  : age/sex + 14 ICD  (only features every external EHR has)
#   Tabular-only (HEEDB 16/9)  : HEEDB-specific tabular arms
#   Fusion (784)               : 768 ECG + age/sex + 14 ICD  -> head-to-head w/ HEEDB
#   Fusion 7-ICD (777)         : 768 ECG + age/sex + 7 ICD   -> 7-vs-14 ICD ablation
#   Fusion + labs (792)        : 784 + 8 labs (MIMIC-only enhancement)
# ---------------------------------------------------------------------------
# Explicit applicability. Every (cohort, model) combination is recorded in
# metrics["coverage"] with status ok / missing / not_applicable + a reason, so
# the TRIPOD-AI evaluation matrix is provably complete for a reviewer instead of
# silently omitting cells.
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# MODEL_COLS / FUSION_COLS / resolve_label / model_cols_for are imported from
# arm_registry (see the import block). They used to be defined here, which forced
# every helper script to import this module — pulling in matplotlib, dcurves,
# scikit-survival, lifelines and numba just to look up an arm's display name.
# ---------------------------------------------------------------------------

APPLICABLE = {
    "internal_mimic": {
        "prob_ecg_only", "prob_tabular31", "prob_tabular19", "prob_tabular16",
        "prob_fusion", "prob_fusion_777", "prob_fusion_labs",
    },
    "internal_heedb": {
        "prob_ecg_only", "prob_tabular_heedb16", "prob_tabular_heedb9",
        "prob_fusion", "prob_fusion_777",
    },
    # External cohorts carry BOTH backbones' columns, but each side reports only
    # its own (arm_registry.EXTERNAL_COLS). The applicable set is therefore
    # computed per side at run time rather than fixed here.
}

NA_REASON = {
    "prob_ecg_only_heedb":
        "HEEDB fine-tune is only applied to the external cohorts (head-to-head); "
        "this internal cohort uses its own backbone",
    "prob_tabular16":
        "16-feature deployable tabular model is defined for external deployment only",
    "prob_tabular16_heedb":
        "HEEDB-trained 16-feature tabular arm is part of the external head-to-head only",
    "prob_fusion_heedb":
        "HEEDB-trained 784 fusion is part of the external head-to-head only",
    "prob_fusion_777_heedb":
        "HEEDB-trained 777 fusion is part of the external head-to-head only",
    "prob_tabular_heedb16":
        "HEEDB-specific tabular arm; not transferred to other cohorts",
    "prob_tabular_heedb9":
        "HEEDB-specific 7-ICD tabular arm; not transferred to other cohorts",
    "prob_tabular31":
        "cohort has no routine-laboratory table (labs unavailable)",
    "prob_tabular19":
        "cohort lacks the admission-history features (n_admissions_*)",
    "prob_fusion_labs":
        "routine labs unavailable or non-transferable in this EHR "
        "(Heidelberg coverage 7-20%; DZHK and Emory none)",
}

COHORT_CLASS = {"MIMIC": "internal_mimic", "HEEDB": "internal_heedb"}


def cohort_class(cohort: str) -> str:
    return COHORT_CLASS.get(cohort, "external")

# Development (internal) cohorts. External transfer cohorts (DZHK, Heidelberg,
# Emory) have truncated follow-up and sparse censoring, so they are excluded from
# the IPCW-based time-dependent AUROC.
INTERNAL_COHORTS = ("MIMIC", "HEEDB")

# Publication-ready feature names for SHAP plots.
FEATURE_RENAME = {
    "anchor_age": "Age (years)",
    "age": "Age (years)",
    "sex": "Sex (male)",
    "sex_male": "Sex (male)",
    "heart_failure": "Heart failure",
    "ckd": "Chronic kidney disease",
    "diabetes": "Diabetes",
    "hypertension": "Hypertension",
    "prior_mi": "Prior myocardial infarction",
    "afib": "Atrial fibrillation",
    "stroke": "Stroke",
    "hyperlipidemia": "Hyperlipidemia",
    "pad": "Peripheral artery disease",
    "valvular_heart_disease": "Valvular heart disease",
    "congenital_heart_disease": "Congenital heart disease",
    "abdominal_aortic_aneurysm": "Abdominal aortic aneurysm",
    "coronary_artery_disease": "Coronary artery disease",
    "cancer": "Cancer",
    "creatinine": "Creatinine",
    "hemoglobin": "Hemoglobin",
    "wbc": "White blood cell count",
    "potassium": "Potassium",
    "glucose": "Glucose",
    "sodium": "Sodium",
    "ntprobnp": "NT-proBNP",
    "troponin_t": "Troponin T",
    "troponin_i": "Troponin I",
}


def rename_features(feat_names):
    """Map raw feature names to publication-ready strings (emb_* -> ECG deep feature *)."""
    out = []
    for f in feat_names:
        f = str(f)
        if f.startswith("emb_"):
            out.append(f"ECG deep feature {f.split('_', 1)[1]}")
        else:
            out.append(FEATURE_RENAME.get(f, f))
    return out


# =====================================================================
# DeLong's test (fast, vectorized, tie-aware)
# =====================================================================
def _auc_delong(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    r_all = rankdata(p, method="average")
    r_pos = rankdata(p[y == 1], method="average")
    r_neg = rankdata(p[y == 0], method="average")
    auc = (r_all[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    v10 = (r_all[y == 1] - r_pos) / n_neg
    v01 = (n_pos - (r_all[y == 0] - r_neg)) / n_pos
    return auc, v10, v01


def delong_test(y, p1, p2):
    a1, v10_1, v01_1 = _auc_delong(y, p1)
    a2, v10_2, v01_2 = _auc_delong(y, p2)
    n_pos = int((np.asarray(y) == 1).sum())
    n_neg = int((np.asarray(y) == 0).sum())

    # Sun & Xu (2014) covariance estimator. Each term is normalised by
    # (n_neg * (n_pos - 1)) / (n_pos * (n_neg - 1)) — the (n-1) factor matters
    # for small n and correct variance calibration at any n.
    def cov(v10a, v01a, v10b, v01b, aa, ab):
        return (np.sum((v10a - aa) * (v10b - ab)) / (n_neg * (n_pos - 1)) +
                np.sum((v01a - aa) * (v01b - ab)) / (n_pos * (n_neg - 1)))

    s11 = cov(v10_1, v01_1, v10_1, v01_1, a1, a1)
    s22 = cov(v10_2, v01_2, v10_2, v01_2, a2, a2)
    s12 = cov(v10_1, v01_1, v10_2, v01_2, a1, a2)
    var_diff = s11 + s22 - 2 * s12
    z = (a1 - a2) / np.sqrt(max(var_diff, 1e-12))
    p = 2 * (1 - norm.cdf(abs(z)))
    return a1, a2, p


# =====================================================================
# 1. Bootstrap CI
# =====================================================================
def bootstrap_ci(y, p, n_boot=1000, seed=42, groups=None):
    """Bootstrap CIs for AUROC / AUPRC.

    `groups` enables PATIENT-CLUSTERED resampling: the units drawn are clusters
    (patients), not rows. At ECG level a patient contributes several ECGs (MIMIC
    5.41, HEEDB 5.67, Emory 2.80, Heidelberg ECG-level 5.91), so resampling rows
    treats those correlated recordings as independent draws and understates the
    interval. Clustered resampling draws whole patients and keeps all of a
    patient's ECGs together.

    `groups=None` reproduces the original row-wise behaviour exactly.
    """
    y = np.asarray(y); p = np.asarray(p)
    n = len(y)
    rng = np.random.default_rng(seed)

    if groups is None:
        clusters = None
        n_cl = n
    else:
        groups = np.asarray(groups)
        order = np.argsort(groups, kind="stable")
        gs = groups[order]
        # boundaries between runs of equal group id
        edges = np.flatnonzero(np.r_[True, gs[1:] != gs[:-1], True])
        clusters = [order[edges[i]:edges[i + 1]] for i in range(len(edges) - 1)]
        n_cl = len(clusters)

    aucs = np.empty(n_boot); auprcs = np.empty(n_boot)
    for b in range(n_boot):
        if clusters is None:
            idx = rng.integers(0, n, n)
        else:
            pick = rng.integers(0, n_cl, n_cl)
            idx = np.concatenate([clusters[j] for j in pick])
        yb, pb = y[idx], p[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            aucs[b] = auprcs[b] = np.nan
            continue
        aucs[b] = roc_auc_score(yb, pb)
        auprcs[b] = average_precision_score(yb, pb)
    return aucs, auprcs


def paired_bootstrap_diff(y, p1, p2, n_boot=1000, seed=42, groups=None):
    """Paired bootstrap of AUROC(p1) - AUROC(p2), optionally PATIENT-CLUSTERED.

    DeLong assumes independent observations, which does not hold at ECG level.
    Resampling clusters (patients) rather than rows preserves the within-patient
    correlation, giving a valid CI and p-value for a paired comparison such as
    Fusion-vs-Tabular on a cohort where every patient contributes several ECGs.

    Both models are evaluated on the SAME resampled clusters (paired), which is
    what makes the difference estimator low-variance.

    Returns (point_delta, lo, hi, p_two_sided).
    """
    y = np.asarray(y); p1 = np.asarray(p1); p2 = np.asarray(p2)
    n = len(y)
    point = float(roc_auc_score(y, p1) - roc_auc_score(y, p2))
    rng = np.random.default_rng(seed)

    if groups is None:
        clusters = None
        n_cl = n
    else:
        groups = np.asarray(groups)
        order = np.argsort(groups, kind="stable")
        gs = groups[order]
        edges = np.flatnonzero(np.r_[True, gs[1:] != gs[:-1], True])
        clusters = [order[edges[i]:edges[i + 1]] for i in range(len(edges) - 1)]
        n_cl = len(clusters)

    deltas = np.empty(n_boot)
    for b in range(n_boot):
        if clusters is None:
            idx = rng.integers(0, n, n)
        else:
            pick = rng.integers(0, n_cl, n_cl)
            idx = np.concatenate([clusters[j] for j in pick])
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            deltas[b] = np.nan
            continue
        deltas[b] = (roc_auc_score(yb, p1[idx]) - roc_auc_score(yb, p2[idx]))

    d = deltas[~np.isnan(deltas)]
    lo, hi = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
    # two-sided bootstrap p: how often the resampled difference crosses zero
    p_val = float(2 * min((d <= 0).mean(), (d >= 0).mean()))
    return point, lo, hi, min(p_val, 1.0)


def fmt_ci(arr):
    arr = arr[~np.isnan(arr)]
    return arr.mean(), np.percentile(arr, 2.5), np.percentile(arr, 97.5)


def point_ci(point, arr):
    """(full-sample point estimate, bootstrap 2.5th / 97.5th percentile).

    Papers report the point estimate with a bootstrap CI; using the bootstrap
    *mean* instead biases small cohorts (DZHK n=995: AUPRC 0.11 vs 0.10 etc.).
    """
    arr = arr[~np.isnan(arr)]
    return float(point), float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


# =====================================================================
# Survival helpers (C-index / time-dependent AUROC / calibration)
# =====================================================================
def _surv_struct(t, e):
    return np.array([(bool(x), float(y)) for x, y in zip(e, t)],
                    dtype=[("event", "bool"), ("time", "float")])


def _get_surv(df):
    """Return (time, event) arrays if time_to_event present, else (None, None)."""
    if "time_to_event" not in df or df["time_to_event"].isna().all():
        return None, None
    t = df["time_to_event"].to_numpy(dtype=float)
    e = (df["event"].to_numpy() if "event" in df else df["y_true"].to_numpy()).astype(bool)
    return t, e


def calibration_365d(t, e, p, n_bins=10):
    """Observed 365-day event rate (Kaplan-Meier) vs predicted risk within deciles."""
    df = pd.DataFrame({"t": np.asarray(t, float), "e": np.asarray(e, bool),
                       "p": np.asarray(p, float)})
    df["bin"] = pd.qcut(df["p"], n_bins, labels=False, duplicates="drop")
    rows = []
    for b in sorted(df["bin"].dropna().unique()):
        sub = df[df["bin"] == b]
        if len(sub) < 5:
            continue
        km = KaplanMeierFitter().fit(sub["t"], sub["e"])
        rows.append({"bin": int(b), "n": int(len(sub)),
                     "pred": float(sub["p"].mean()),
                     "obs": float(1.0 - km.predict(365.0))})
    return pd.DataFrame(rows)


# =====================================================================
# Main evaluation
# =====================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--calib_dir", default=None,
                    help="dir from calibrate_all_arms.py; enables calibrated "
                         "reliability curves and both raw+calibrated Brier scores")
    args = ap.parse_args()

    rdir = Path(args.results_dir)
    with open(rdir / "results_dfs.pkl", "rb") as f:
        results = pickle.load(f)

    metrics = {}

    # Arm registry for this build. ALWAYS call model_cols_for(side, cohort) inside a
    # per-cohort loop — the ECG-only label depends on the cohort too.
    side = "MIMIC" if "MIMIC" in results else ("HEEDB" if "HEEDB" in results else None)

    # Optional post-hoc calibration (calibrate_all_arms.py). When present, each arm
    # reports Brier on BOTH the raw and the calibrated probabilities, and the
    # reliability panel plots the calibrated curve as primary with the raw curve
    # faint behind it. Rank-based metrics are untouched by either.
    calib_summary: dict = {}
    calib_dir = Path(args.calib_dir) if args.calib_dir else None
    if calib_dir and (calib_dir / "summary.json").exists():
        calib_summary = json.loads((calib_dir / "summary.json").read_text())
        print(f"Calibration maps loaded from {calib_dir} "
              f"({sum(len(v['arms']) for v in calib_summary.values())} arm-cohort rows)")
    elif calib_dir:
        print(f"WARNING: --calib_dir {calib_dir} has no summary.json; reporting raw only")
    _calib_cache: dict = {}

    def calibrated_arrays(cohort: str) -> dict:
        """Lazily load the calibrated test probabilities for one cohort (Task 9)."""
        return load_calibrated_arrays(cohort, side, calib_dir, _calib_cache)

    # Cohorts that have a fusion model (prob_fusion column with any non-NaN).
    # This now includes the external cohorts (their Fusion 784 predictions are
    # row-aligned with the ECG-only logits), which is what puts external fusion
    # into the subgroup / calibration / DCA panels.
    fusion_cohorts = [
        c for c in results
        if "prob_fusion" in results[c].columns and not results[c]["prob_fusion"].isna().all()
    ]
    # Development (internal) cohorts only. Used for the figures that require a
    # complete 365-day follow-up (time-dependent AUROC) — external registries
    # have truncated/sparse censoring that breaks IPCW weighting.
    internal_fusion_cohorts = [c for c in fusion_cohorts if c in INTERNAL_COHORTS]
    print(f"Fusion cohorts: {fusion_cohorts}")
    print(f"Internal fusion cohorts: {internal_fusion_cohorts}")

    # ---- 0. Coverage matrix: every (cohort, model) cell, explicit NAs ----
    # Nothing is silently dropped: each cell is ok / missing / not_applicable
    # with a reason, so the evaluation matrix is provably complete.
    coverage = []
    for cohort, df in results.items():
        kcls = cohort_class(cohort)
        applicable = APPLICABLE.get(kcls) or set(cols_for(side, cohort))
        for name, col in model_cols_for(side, cohort):
            present = col in df.columns and not df[col].isna().all()
            if present:
                status, reason = "ok", ""
            elif col in applicable:
                status, reason = "missing", (
                    f"{col} applies to {kcls} cohorts but has no finite values")
            else:
                status, reason = "not_applicable", NA_REASON.get(
                    col, f"not defined for {kcls} cohorts")
            coverage.append({"cohort": cohort, "cohort_class": kcls, "model": name,
                             "column": col, "status": status, "reason": reason})
        # The other backbone's columns sit in the SAME external frame. Record them
        # explicitly so no column disappears unexplained from the audit trail, and
        # so it is provable that they were excluded deliberately, not overlooked.
        for col in foreign_cols_for(side, cohort):
            other = "HEEDB" if side == "MIMIC" else "MIMIC"
            coverage.append({
                "cohort": cohort, "cohort_class": kcls,
                "model": resolve_label(side, col, cohort), "column": col,
                "status": "other_backbone",
                "reason": f"other backbone; reported on the {other} side "
                          f"(side-scoped: one backbone per side)"})
    metrics["coverage"] = coverage
    n_ok = sum(1 for r in coverage if r["status"] == "ok")
    n_na = sum(1 for r in coverage if r["status"] == "not_applicable")
    n_missing = sum(1 for r in coverage if r["status"] == "missing")
    n_other = sum(1 for r in coverage if r["status"] == "other_backbone")
    print(f"\n=== 0. Coverage matrix ===")
    print(f"  {n_ok} ok / {n_na} not_applicable / {n_missing} missing / "
          f"{n_other} other_backbone (of {len(coverage)} cells)")
    for r in coverage:
        if r["status"] not in ("ok", "other_backbone"):
            print(f"    [{r['status']:<14}] {r['cohort']:<11} "
                  f"{r['model']:<26} {r['reason'][:60]}")
    if n_missing:
        print("  WARNING: 'missing' cells are applicable models with no predictions")

    # present models per cohort (used by the figure loops below). `present_models`
    # is imported from calibration_report so Task 4 and Task 5 agree by construction.

    # ---- 1. Bootstrap CI (all cohorts, all available models) ----
    print("\n=== 1. Bootstrapped 95% CI ===")
    ci_rows = []
    for cohort, df in results.items():
        for model, col in model_cols_for(side, cohort):
            if col not in df or df[col].isna().all():
                continue
            y = df["y_true"].values
            p = df[col].values
            aucs, auprcs = bootstrap_ci(y, p)
            a_pt, a_lo, a_hi = point_ci(roc_auc_score(y, p), aucs)
            p_pt, p_lo, p_hi = point_ci(average_precision_score(y, p), auprcs)
            ci_rows.append({
                "cohort": cohort, "model": model,
                "auroc": round(a_pt, 4), "auroc_lo": round(a_lo, 4), "auroc_hi": round(a_hi, 4),
                "auprc": round(p_pt, 4), "auprc_lo": round(p_lo, 4), "auprc_hi": round(p_hi, 4),
            })
            print(f"  {cohort:<12} {model:<18} AUROC {a_pt:.4f} [{a_lo:.4f}-{a_hi:.4f}]  "
                  f"AUPRC {p_pt:.4f} [{p_lo:.4f}-{p_hi:.4f}]")
    metrics["bootstrap_ci"] = ci_rows

    # ---- 1b. Bootstrapped C-index (time-to-event) ----
    print("\n=== 1b. Bootstrapped C-index (time-to-event) ===")
    cidx_rows = []
    for cohort, df in results.items():
        t, e = _get_surv(df)
        if t is None:
            continue
        for model, col in model_cols_for(side, cohort):
            if col not in df or df[col].isna().all():
                continue
            c = cindex_bootstrap(t, e, df[col].to_numpy(float))
            cm, clo, chi = point_ci(fast_cindex(t, e, df[col].to_numpy(float)), c)
            cidx_rows.append({"cohort": cohort, "model": model,
                              "cindex": round(cm, 4), "cindex_lo": round(clo, 4),
                              "cindex_hi": round(chi, 4)})
            print(f"  {cohort:<10} {model:<18} C-index {cm:.4f} [{clo:.4f}-{chi:.4f}]")
    metrics["bootstrap_cindex"] = cidx_rows

    # ---- 2. The three pre-specified pairings: DeLong (AUROC) ----
    # Pairings are (Fusion vs Tabular), (Fusion vs ECG), (ECG vs Tabular).
    # SAME-PROVENANCE BY CONSTRUCTION: `pairings_for(side, cohort)` draws all
    # three slots from THIS side's own backbone (see arm_registry), so an
    # HEEDB-trained fusion arm can no longer be tested against a MIMIC-trained
    # ECG-only baseline. The comparator is named in every row.
    print("\n=== 2. DeLong's test (Fusion/Tabular, Fusion/ECG, ECG/Tabular) ===")
    delong_rows = []
    for cohort in fusion_cohorts:
        df = results[cohort]
        for a_role, b_role, ca, cb, la, lb in pairings_for(side, cohort):
            if ca not in df or cb not in df:
                continue
            if df[ca].isna().all() or df[cb].isna().all():
                continue
            a1, a2, p = delong_test(df["y_true"].values,
                                    df[cb].values, df[ca].values)  # (b, a) -> a1 is b
            key = f"{a_role} vs {b_role}"
            delong_rows.append({
                "cohort": cohort, "pairing": key, "pairing_key": key,
                "role_a": a_role, "role_b": b_role,
                "arm_a": la, "arm_b": lb, "col_a": ca, "col_b": cb,
                "auroc_b": round(a1, 4), "auroc_a": round(a2, 4),
                "delta_auroc": round(a2 - a1, 4), "p_value": p})
            print(f"  {cohort:<11} {la} vs {lb}\n"
                  f"      {a2:.4f} vs {a1:.4f}  Δ={a2 - a1:+.4f}  p = {p:.2e}")
    metrics["delong"] = delong_rows

    # ---- 2b. The same three pairings: paired bootstrap on the C-index ----
    print("\n=== 2b. Paired bootstrap C-index (same three pairings) ===")
    pcidx_rows = []
    for cohort in fusion_cohorts:
        df = results[cohort]
        t, e = _get_surv(df)
        if t is None:
            continue
        for a_role, b_role, ca, cb, la, lb in pairings_for(side, cohort):
            if ca not in df or cb not in df:
                continue
            if df[ca].isna().all() or df[cb].isna().all():
                continue
            dm, dlo, dhi, p = paired_cindex_test(t, e, df[cb].to_numpy(float),
                                                 df[ca].to_numpy(float))
            key = f"{a_role} vs {b_role}"
            pcidx_rows.append({
                "cohort": cohort, "pairing": key, "pairing_key": key,
                "role_a": a_role, "role_b": b_role,
                "arm_a": la, "arm_b": lb, "col_a": ca, "col_b": cb,
                "diff_cindex": round(-dm, 4), "diff_lo": round(-dhi, 4),
                "diff_hi": round(-dlo, 4), "p_value": p})
            print(f"  {cohort:<11} {la} minus {lb}: "
                  f"ΔC {-dm:+.4f} [{-dhi:+.4f}-{-dlo:+.4f}]  p={p:.3f}")
    metrics["paired_cindex"] = pcidx_rows

    # ---- 3. Subgroup analysis: CHAMPION MODEL ONLY, INTERNAL COHORTS ONLY ----
    # Per the 2026-09-29 specification: exclusively the multimodal fusion model,
    # on the primary internal test sets (MIMIC, HEEDB), split by biological sex
    # (Male / Female) and age (<65 / >=65). Nothing else is stratified — no race,
    # no comorbidity, no site — and external cohorts are excluded.
    # Each of the 4 subgroups reports AUROC, AUPRC and the survival C-index, each
    # with a 1000-replicate bootstrap 95% CI.
    print("\n=== 3. Subgroup analysis (champion fusion model, internal cohorts) ===")
    fair_rows = []
    fair_spec = CLASS_COLS.get((side, side), {})
    champion_col = fair_spec.get("Fusion")
    for cohort in INTERNAL_COHORTS:
        if cohort not in results:
            continue
        df = results[cohort]
        if df["age"].isna().all() or df["sex_binary"].isna().all():
            continue
        if not champion_col or champion_col not in df \
                or df[champion_col].isna().all():
            print(f"  {cohort}: champion column {champion_col!r} absent; skipped")
            continue
        model = resolve_label(side, champion_col, cohort)
        t_all, e_all = _get_surv(df)
        subgroups = {
            "Male": df["sex_binary"] == 1,
            "Female": df["sex_binary"] == 0,
            "Age<65": df["age"] < 65,
            "Age>=65": df["age"] >= 65,
        }
        for sg, mask in subgroups.items():
            if mask.sum() < 20:
                continue
            sg_y = df.loc[mask, "y_true"].values
            sg_p = df.loc[mask, champion_col].values
            aucs, auprcs = bootstrap_ci(sg_y, sg_p, n_boot=1000)
            a_mean, a_lo, a_hi = point_ci(roc_auc_score(sg_y, sg_p), aucs)
            p_mean, p_lo, p_hi = point_ci(average_precision_score(sg_y, sg_p), auprcs)
            row = {"cohort": cohort, "model": model, "column": champion_col,
                   "subgroup": sg, "n": int(mask.sum()),
                   "auroc": round(a_mean, 4), "auroc_lo": round(a_lo, 4),
                   "auroc_hi": round(a_hi, 4),
                   "auprc": round(p_mean, 4), "auprc_lo": round(p_lo, 4),
                   "auprc_hi": round(p_hi, 4)}
            if t_all is not None:
                sg_t, sg_e = t_all[mask.values], e_all[mask.values]
                if sg_e.sum() >= 5:
                    cm, clo, chi = point_ci(
                        fast_cindex(sg_t, sg_e, sg_p),
                        cindex_bootstrap(sg_t, sg_e, sg_p, n_boot=1000))
                    row.update({"cindex": round(cm, 4), "cindex_lo": round(clo, 4),
                                "cindex_hi": round(chi, 4)})
            fair_rows.append(row)
            ci_txt = (f"C {row.get('cindex', float('nan')):.4f} "
                      f"[{row.get('cindex_lo', float('nan')):.4f}-"
                      f"{row.get('cindex_hi', float('nan')):.4f}]"
                      if "cindex" in row else "C n/a")
            print(f"  {cohort:<8} {sg:<9} n={int(mask.sum()):>7,}  "
                  f"AUROC {a_mean:.4f} [{a_lo:.4f}-{a_hi:.4f}]  "
                  f"AUPRC {p_mean:.4f} [{p_lo:.4f}-{p_hi:.4f}]  {ci_txt}")
    metrics["subgroup_fairness"] = fair_rows
    metrics["subgroup_design"] = {
        "model": "champion multimodal fusion (Fusion 1, 784)",
        "cohorts": list(INTERNAL_COHORTS),
        "stratifiers": ["sex_binary (Male/Female)", "age (<65 / >=65)"],
        "excluded": "external cohorts; ECG-only and tabular-only arms",
        "metrics": ["auroc", "auprc", "cindex"],
        "n_boot": 1000,
    }

    # ---- 3b. Subgroup forest plot: champion model, internal cohorts only ----
    # One row per metric (AUROC / AUPRC / C-index), one point per subgroup, one
    # panel per internal cohort. The dashed line is that cohort's overall value
    # for the same metric, so a subgroup deviation is readable at a glance.
    # This REPLACES the old all-arms AUROC-only forest; the old figure is
    # preserved as forest_plot_fairness_allarms.png on first regeneration.
    subgroup_order = ["Male", "Female", "Age<65", "Age>=65"]
    plotted = [c for c in INTERNAL_COHORTS if c in results and any(
        r["cohort"] == c for r in fair_rows)]
    if plotted:
        metric_specs = [("auroc", "AUROC"), ("auprc", "AUPRC"),
                        ("cindex", "C-index")]
        fig, axes = paper_grid(len(plotted), panel_w=6.2, panel_h=5.2)
        for ax, cohort in zip(flat_axes(axes), plotted):
            df_c = results[cohort]
            col_c = next(r["column"] for r in fair_rows if r["cohort"] == cohort)
            by_sg = {r["subgroup"]: r for r in fair_rows if r["cohort"] == cohort}
            ys = np.arange(len(metric_specs) * (len(subgroup_order) + 1))[::-1]
            ypos, ylabels = [], []
            y = len(ys) - 1
            for mkey, mlabel in metric_specs:
                present = [s for s in subgroup_order
                           if s in by_sg and f"{mkey}" in by_sg[s]]
                if not present:
                    continue
                for s in present:
                    r = by_sg[s]
                    lo_key, hi_key = f"{mkey}_lo", f"{mkey}_hi"
                    ax.errorbar([r[mkey]], [y],
                                xerr=[[r[mkey] - r[lo_key]], [r[hi_key] - r[mkey]]],
                                fmt="o", color="#2E86AB", capsize=4,
                                linewidth=1.5, markersize=6)
                    ax.text(r[hi_key] + 0.006, y, f"n={r['n']:,}", fontsize=7,
                            va="center", color="#555")
                    ypos.append(y); ylabels.append(f"{mlabel}: {s}")
                    y -= 1
                # overall value for this metric, drawn as a dashed reference
                overall = {"auroc": roc_auc_score(df_c["y_true"].values,
                                                  df_c[col_c].values),
                           "auprc": average_precision_score(df_c["y_true"].values,
                                                             df_c[col_c].values)}
                if mkey == "cindex":
                    t_c, e_c = _get_surv(df_c)
                    overall["cindex"] = (fast_cindex(t_c, e_c, df_c[col_c].to_numpy(float))
                                         if t_c is not None else np.nan)
                if not np.isnan(overall[mkey]):
                    ax.axvline(overall[mkey], color="#C0392B", linestyle="--",
                               linewidth=1.2, alpha=0.8)
                y -= 1  # blank spacer row between metric blocks
            ax.set_yticks(ypos); ax.set_yticklabels(ylabels, fontsize=8)
            ax.set_xlabel("Discrimination (AUROC / AUPRC / C-index)", fontsize=9)
            ax.set_title(f"{cohort} — champion model: "
                         f"{resolve_label(side, col_c, cohort)}\n"
                         f"(dashed = overall cohort value)", fontsize=10)
            ax.grid(axis="x", alpha=0.3)
            ax.set_xlim(0.5, 1.0)
        hide_unused(axes, len(plotted))
        save_fig(fig, rdir / "forest_plot_subgroup_fusion.png")
        print(f"  Saved {rdir / 'forest_plot_subgroup_fusion.png'}")

    # ---- 4. Calibration (EVERY model present in each cohort) ----
    # Implementation lives in calibration_report.py so that this full run and the
    # targeted `run_calibration_only.py` share ONE code path and cannot drift.
    metrics["calibration"] = run_calibration(
        results, side, rdir,
        calib_summary=calib_summary, calib_dir=calib_dir)

    # ---- 5. Decision Curve Analysis (EVERY model present, one curve each) ----
    print("\n=== 5. Decision Curve Analysis ===")
    for cohort, df in results.items():
        pairs = present_models(df, cohort, side)
        if not pairs:
            continue
        fig, ax = plt.subplots(figsize=(9.5, 6.5))
        for mname, pcol in pairs:
            dca_df = pd.DataFrame({"event": df["y_true"].values,
                                   "model_risk": df[pcol].values})
            res = dcurves.dca(data=dca_df, outcome="event", modelnames=["model_risk"],
                              thresholds=np.arange(0.01, 0.51, 0.01))
            piv = res.pivot_table(index="threshold", columns="model", values="net_benefit")
            for col in piv.columns:
                label = {"model_risk": mname, "all": "Treat All",
                         "none": "Treat None"}.get(col, col)
                ls = "--" if col in ("all", "none") else "-"
                ax.plot(piv.index, piv[col], linewidth=1.8, linestyle=ls, label=label)
        ax.set_xlabel("Threshold Probability"); ax.set_ylabel("Net Benefit")
        ax.set_title(f"{cohort} — Decision Curve Analysis")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(rdir / f"dca_{cohort.lower()}.png", dpi=300)
        plt.close()
        print(f"  Saved {rdir / f'dca_{cohort.lower()}.png'}")

    # ---- 6. SHAP (MIMIC, HEEDB) ----
    print("\n=== 6. SHAP feature importance ===")
    import shap
    fig, axes = paper_grid(max(1, len(fusion_cohorts)), panel_w=7.0, panel_h=6.0)
    for ax, cohort in zip(flat_axes(axes), fusion_cohorts):
        model_path = rdir / f"fusion_model_{cohort.lower()}.pkl"
        X_path = rdir / f"X_fusion_{cohort.lower()}_test.npz"
        if not model_path.exists() or not X_path.exists():
            ax.axis("off"); continue
        import joblib
        model = joblib.load(model_path)
        data = np.load(X_path)
        X = data["X"]
        X_sample = X[np.random.default_rng(42).choice(len(X), min(1000, len(X)), replace=False)]
        if "feature_names" in data:
            feat_names = list(data["feature_names"])
        else:
            # Fallback for builds without saved names: emb_0..emb_767 + generic tabular names
            feat_names = (ECG_COLS + TAB_COLS +
                          [f"feat_{i}" for i in range(len(ECG_COLS) + len(TAB_COLS), X.shape[1])])
        X_df = pd.DataFrame(X_sample, columns=feat_names[:X_sample.shape[1]])
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_df)
        if isinstance(sv, list):
            sv = sv[1] if len(sv) == 2 else sv[0]
        # Aggregate top-20 by mean |SHAP|, collapse embeddings into one bar
        imp = pd.Series(np.abs(sv).mean(axis=0), index=X_df.columns)
        agg = {}
        for f, v in imp.items():
            name = "ECG embeddings (768)" if f.startswith("emb_") else f
            agg[name] = agg.get(name, 0) + v
        top = sorted(agg.items(), key=lambda x: x[1], reverse=True)[:20]
        names, vals = zip(*top)
        ax.barh(range(len(names)), vals, color="#2E86AB")
        ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8)
        ax.invert_yaxis(); ax.set_title(f"{cohort} — SHAP (top 20)")
        ax.set_xlabel("mean |SHAP|")
    hide_unused(axes, len(fusion_cohorts))
    save_fig(fig, rdir / "shap_summary_plots.png")
    print(f"  Saved {rdir / 'shap_summary_plots.png'}")

    # ---- 6b. SHAP beeswarm summary plot (top-20, publication-ready names) ----
    for cohort in fusion_cohorts:
        model_path = rdir / f"fusion_model_{cohort.lower()}.pkl"
        X_path = rdir / f"X_fusion_{cohort.lower()}_test.npz"
        if not model_path.exists() or not X_path.exists():
            continue
        import joblib
        model = joblib.load(model_path)
        data = np.load(X_path)
        X = data["X"]
        rng = np.random.default_rng(42)
        X_sample = X[rng.choice(len(X), min(1000, len(X)), replace=False)]
        if "feature_names" in data:
            feat_names = list(data["feature_names"])
        else:
            feat_names = (ECG_COLS + TAB_COLS +
                          [f"feat_{i}" for i in range(len(ECG_COLS) + len(TAB_COLS), X.shape[1])])
        feat_names = feat_names[:X_sample.shape[1]]
        X_df = pd.DataFrame(X_sample, columns=feat_names)
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_df)
        if isinstance(sv, list):
            sv = sv[1] if len(sv) == 2 else sv[0]
        imp = pd.Series(np.abs(sv).mean(axis=0), index=feat_names)
        top_idx = np.argsort(imp.values)[::-1][:20]
        X_top = X_df.iloc[:, top_idx].copy()
        sv_top = sv[:, top_idx]
        X_top.columns = rename_features(list(X_top.columns))
        plt.figure(figsize=(8, 6))
        shap.summary_plot(sv_top, X_top, show=False, max_display=20)
        plt.title(f"{cohort} — SHAP (top 20)", fontsize=12)
        plt.tight_layout()
        plt.savefig(rdir / f"shap_summary_fusion_{cohort.lower()}.png", dpi=300,
                    bbox_inches="tight")
        plt.close()
        print(f"  Saved {rdir / f'shap_summary_fusion_{cohort.lower()}.png'}")

    # ---- 7. Confusion matrices (F1-optimal threshold on dev cohort) ----
    print("\n=== 7. Confusion matrices ===")
    cm_dir = rdir / "supplementary_cms"
    cm_dir.mkdir(exist_ok=True)
    dev = fusion_cohorts[0] if fusion_cohorts else None
    thresholds = {}
    if dev is not None:
        dev_df = results[dev]
        for model, col in model_cols_for(side, dev):
            if col in dev_df and not dev_df[col].isna().all():
                y = dev_df["y_true"].values
                p = dev_df[col].values
                prec, rec, thrs = precision_recall_curve(y, p)
                f1v = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
                best = int(np.argmax(f1v))
                thresholds[col] = float(thrs[best]) if best < len(thrs) else 0.5
                print(f"  {dev:<8} {model:<18} F1-optimal threshold = {thresholds[col]:.4f}")

    cm_rows = []
    for cohort, df in results.items():
        for model, col in model_cols_for(side, cohort):
            if col not in df or df[col].isna().all() or col not in thresholds:
                continue
            thr = thresholds[col]
            y = df["y_true"].values
            yhat = (df[col].values >= thr).astype(int)
            tn, fp, fn, tp = confusion_matrix(y, yhat).ravel()
            n = tn + fp + fn + tp
            acc = (tp + tn) / n
            sens = tp / (tp + fn) if (tp + fn) else float("nan")
            spec = tn / (tn + fp) if (tn + fp) else float("nan")
            ppv = tp / (tp + fp) if (tp + fp) else float("nan")
            npv = tn / (tn + fn) if (tn + fn) else float("nan")
            f1v = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")
            cm_rows.append({
                "cohort": cohort, "model": model, "threshold": round(thr, 4),
                "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
                "accuracy": round(acc, 4), "sensitivity": round(sens, 4),
                "specificity": round(spec, 4), "ppv": round(ppv, 4),
                "npv": round(npv, 4), "f1": round(f1v, 4),
            })
            fig, ax = plt.subplots(figsize=(5, 4.5))
            cm = np.array([[tn, fp], [fn, tp]])
            im = ax.imshow(cm, cmap="Blues")
            ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
            ax.set_xticklabels(["Predicted No", "Predicted Yes"])
            ax.set_yticklabels(["Actual No", "Actual Yes"])
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                            fontsize=14,
                            color="white" if cm[i, j] > cm.max() / 2 else "black")
            ax.set_title(f"{cohort} — {model}\nthr={thr:.3f} (F1-opt)")
            fig.colorbar(im, ax=ax, fraction=0.046)
            plt.tight_layout()
            safe_model = (model.replace(" ", "_").replace("+", "p")
                          .replace("(", "").replace(")", ""))
            plt.savefig(cm_dir / f"{cohort}__{safe_model}__thr{thr:.3f}.png", dpi=300)
            plt.close()
    metrics["confusion_matrices"] = cm_rows
    print(f"  Saved {len(cm_rows)} confusion matrices -> {cm_dir}/")

    # ---- 8. Time-dependent AUROC (Day 1-365) ----
    # Internal (development) cohorts only: the IPCW estimator behind
    # cumulative_dynamic_auc needs censoring support across the whole time grid.
    print("\n=== 8. Time-dependent AUROC (Day 1-365) ===")
    td_metrics = []
    td_cohorts = internal_fusion_cohorts or fusion_cohorts
    fig, axes = paper_grid(max(1, len(td_cohorts)), panel_w=6.0, panel_h=4.5)
    for ax, cohort in zip(flat_axes(axes), td_cohorts):
        df = results[cohort]
        t, e = _get_surv(df)
        if t is None:
            ax.axis("off"); continue
        surv = _surv_struct(t, e)
        # Clamp the grid to the observed follow-up so IPCW has censoring support.
        tmax = float(np.nanmax(t))
        surv_times = np.arange(30, int(min(366.0, tmax + 1.0)), 15)
        if len(surv_times) < 3:
            ax.axis("off"); continue
        for model, col in model_cols_for(side, cohort):
            if col not in df or df[col].isna().all():
                continue
            try:
                aucs = cumulative_dynamic_auc(surv, surv, df[col].to_numpy(float), surv_times)[0]
            except Exception as exc:
                print(f"  {cohort:<8} {model:<18} SKIPPED: {exc}")
                continue
            iad = float(np.trapezoid(aucs, surv_times) / (surv_times[-1] - surv_times[0]))
            td_metrics.append({"cohort": cohort, "model": model, "iauc": round(iad, 4),
                               "auc_365": round(float(aucs[-1]), 4)})
            ls = "--" if "ECG" in model else "-"
            ax.plot(surv_times, aucs, linewidth=2, linestyle=ls,
                    label=f"{model} (IAUC {iad:.3f})")
            print(f"  {cohort:<8} {model:<18} IAUC={iad:.4f}  AUC@365={aucs[-1]:.4f}")
        ax.set_xlabel("Days"); ax.set_ylabel("Time-dependent AUROC")
        ax.set_title(f"{cohort} — Time-dependent AUROC"); ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    hide_unused(axes, len(td_cohorts))
    save_fig(fig, rdir / "time_dependent_auroc.png")
    print(f"  Saved {rdir / 'time_dependent_auroc.png'}")
    metrics["time_dependent_auroc"] = td_metrics

    # ---- 9. 365-day calibration curve (fusion models) ----
    # ARM SELECTION. `prob_fusion` is the MIMIC-trained 784 model on BOTH builds
    # (verified byte-identical across eval6full_mimic / eval6full_heedb), so the
    # HEEDB build must read `prob_fusion_heedb` for the external cohorts — reading
    # `prob_fusion` there silently plotted the MIMIC-trained model in a directory
    # labelled HEEDB. Internal cohorts always use their own side's `prob_fusion`.
    # `side` is resolved once at the top of main().
    ext_col = "prob_fusion" if side == "MIMIC" else "prob_fusion_heedb"
    ext_label = "MIMIC-trained" if side == "MIMIC" else "HEEDB-trained"
    print("\n=== 9. 365-day calibration (observed vs predicted) ===")
    print(f"  side={side}  external arm column={ext_col}")
    cal365_rows = []
    fig, axes = paper_grid(max(1, len(fusion_cohorts)), panel_w=6.0, panel_h=5.0)
    for ax, cohort in zip(flat_axes(axes), fusion_cohorts):
        df = results[cohort]
        t, e = _get_surv(df)
        if t is None:
            ax.axis("off"); continue
        internal = cohort in INTERNAL_COHORTS
        col = "prob_fusion" if internal else ext_col
        arm = "Fusion (784)" if internal else f"Fusion 784 ({ext_label})"
        if col not in df.columns or df[col].isna().all():
            print(f"  {cohort:<8} SKIPPED: no usable '{col}' column")
            ax.axis("off"); continue
        p = df[col].to_numpy(float)
        # This IS a calibration plot, so the calibrated probabilities are primary;
        # the raw curve is kept faint behind it for comparison.
        carr = calibrated_arrays(cohort) if calib_summary else {}
        p_cal = carr.get(f"{col}__calibrated")
        p_cal = np.asarray(p_cal, float) if p_cal is not None else None
        try:
            cal = calibration_365d(t, e, p_cal if p_cal is not None else p)
        except Exception as exc:
            print(f"  {cohort:<8} SKIPPED: {exc}")
            ax.axis("off"); continue
        if len(cal) == 0:
            ax.axis("off"); continue
        # Brier on the same probabilities the curve is drawn from. A 365-day
        # calibration curve without a Brier is not actionable: the curve shows the
        # SHAPE of the miscalibration, the Brier quantifies its SIZE, and reviewers
        # ask for both. Recorded raw and calibrated where a map exists.
        brier_cal = float(brier_score_loss(df["y_true"].values,
                                           p_cal if p_cal is not None else p))
        brier_raw = float(brier_score_loss(df["y_true"].values, p))
        cal365_rows.append({"cohort": cohort, "model": arm, "source_col": col,
                            "calibrated": p_cal is not None,
                            "n_bins": int(len(cal)),
                            "brier": round(brier_cal, 5),
                            "brier_raw": round(brier_raw, 5),
                            "pred_mean": round(float(cal["pred"].mean()), 4),
                            "obs_mean": round(float(cal["obs"].mean()), 4),
                            "bins": [{"pred": round(float(r["pred"]), 4),
                                       "obs": round(float(r["obs"]), 4),
                                       "n": int(r["n"])}
                                      for _, r in cal.iterrows()]})
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect calibration")
        if p_cal is not None:
            try:
                cal_raw = calibration_365d(t, e, p)
                if len(cal_raw):
                    ax.plot(cal_raw["pred"], cal_raw["obs"], "s--", color="#999999",
                            linewidth=1.2, markersize=4,
                            label=f"raw  (Brier {brier_raw:.4f})")
            except Exception:
                pass
            cal_lbl = f"calibrated  (Brier {brier_cal:.4f})"
        else:
            cal_lbl = f"raw, no val preds  (Brier {brier_cal:.4f})"
        ax.plot(cal["pred"], cal["obs"], "o-", color="#2E86AB", linewidth=2,
                markersize=6, label=cal_lbl)
        ax.set_xlabel("Predicted 365-day risk"); ax.set_ylabel("Observed 365-day risk (KM)")
        # Arm name goes IN the panel title so the figure can never be misread.
        ax.set_title(f"{cohort} — {arm}\n"
                     f"Brier = {brier_cal:.4f}   |   obs. mean = {cal['obs'].mean():.3f}"
                     f"   |   pred. mean = {cal['pred'].mean():.3f}", fontsize=9)
        ax.legend(fontsize=7, loc="upper left")
        ax.grid(alpha=0.3); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    hide_unused(axes, len(fusion_cohorts))
    save_fig(fig, rdir / "calibration_365d.png")
    print(f"  Saved {rdir / 'calibration_365d.png'}")
    metrics["calibration_365d"] = cal365_rows
    metrics["calibration_365d_arm"] = {
        "side": side, "internal_col": "prob_fusion", "external_col": ext_col}

    with open(rdir / "all_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=float)
    print(f"\nSaved {rdir / 'all_metrics.json'}")
    print("Done.")


if __name__ == "__main__":
    main()
