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
  2. DeLong's test  (MIMIC, HEEDB)
  3. Subgroup fairness (MIMIC, HEEDB: sex, age>=65)
  4. Calibration: Brier + reliability diagram (MIMIC, HEEDB)
  5. Decision Curve Analysis (MIMIC, HEEDB)
  6. SHAP feature importance (MIMIC, HEEDB)

All metrics saved to *_metrics.json; plots saved to *_plots.png, so re-plotting
is independent of metric computation.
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
from sklearn.calibration import CalibrationDisplay
import dcurves

TAB_COLS = ["age", "sex_male", "heart_failure", "ckd", "diabetes",
            "hypertension", "prior_mi", "afib", "stroke"]
ECG_COLS = [f"emb_{i}" for i in range(768)]

# Models reported per cohort (columns present in results_dfs.pkl):
#   ECG-only            : ECG-FM alone
#   Fusion (777)        : ECG + age/sex/ICDs  -> head-to-head (matches HEEDB)
#   Fusion + labs (785) : ECG + age/sex/ICDs + 8 labs -> MIMIC enhancement
#                        (missingness handled internally by LightGBM)
MODEL_COLS = [
    ("ECG-only", "prob_ecg_only"),
    ("Fusion (777)", "prob_fusion"),
    ("Fusion + labs (785)", "prob_fusion_labs"),
]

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
def bootstrap_ci(y, p, n_boot=1000, seed=42):
    y = np.asarray(y); p = np.asarray(p)
    n = len(y)
    rng = np.random.default_rng(seed)
    aucs = np.empty(n_boot); auprcs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        yb, pb = y[idx], p[idx]
        if yb.sum() == 0 or yb.sum() == n:
            aucs[b] = auprcs[b] = np.nan
            continue
        aucs[b] = roc_auc_score(yb, pb)
        auprcs[b] = average_precision_score(yb, pb)
    return aucs, auprcs


def fmt_ci(arr):
    arr = arr[~np.isnan(arr)]
    return arr.mean(), np.percentile(arr, 2.5), np.percentile(arr, 97.5)


# =====================================================================
# Main evaluation
# =====================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", required=True)
    args = ap.parse_args()

    rdir = Path(args.results_dir)
    with open(rdir / "results_dfs.pkl", "rb") as f:
        results = pickle.load(f)

    metrics = {}

    # Cohorts that have a fusion model (prob_fusion column with any non-NaN).
    fusion_cohorts = [
        c for c in results
        if "prob_fusion" in results[c].columns and not results[c]["prob_fusion"].isna().all()
    ]
    print(f"Fusion cohorts: {fusion_cohorts}")

    # ---- 1. Bootstrap CI (all cohorts, all available models) ----
    print("\n=== 1. Bootstrapped 95% CI ===")
    ci_rows = []
    for cohort, df in results.items():
        for model, col in MODEL_COLS:
            if col not in df or df[col].isna().all():
                continue
            aucs, auprcs = bootstrap_ci(df["y_true"].values, df[col].values)
            a_mean, a_lo, a_hi = fmt_ci(aucs)
            p_mean, p_lo, p_hi = fmt_ci(auprcs)
            ci_rows.append({
                "cohort": cohort, "model": model,
                "auroc": round(a_mean, 4), "auroc_lo": round(a_lo, 4), "auroc_hi": round(a_hi, 4),
                "auprc": round(p_mean, 4), "auprc_lo": round(p_lo, 4), "auprc_hi": round(p_hi, 4),
            })
            print(f"  {cohort:<12} {model:<18} AUROC {a_mean:.4f} [{a_lo:.4f}-{a_hi:.4f}]  "
                  f"AUPRC {p_mean:.4f} [{p_lo:.4f}-{p_hi:.4f}]")
    metrics["bootstrap_ci"] = ci_rows

    # ---- 2. DeLong test (ECG-only vs each fusion variant, per development cohort) ----
    print("\n=== 2. DeLong's test (ECG-only vs Fusion) ===")
    delong_rows = []
    for cohort in fusion_cohorts:
        df = results[cohort]
        for model, col in MODEL_COLS[1:]:  # fusion variants only
            if col not in df or df[col].isna().all():
                continue
            a1, a2, p = delong_test(df["y_true"].values, df["prob_ecg_only"].values,
                                    df[col].values)
            delong_rows.append({"cohort": cohort, "model": model,
                                "auroc_ecg": round(a1, 4),
                                "auroc_fusion": round(a2, 4), "p_value": p})
            print(f"  {cohort:<8} ECG {a1:.4f} vs {model:<18} {a2:.4f}  p = {p:.2e}")
    metrics["delong"] = delong_rows

    # ---- 3. Subgroup fairness (all cohorts with demographics) ----
    print("\n=== 3. Subgroup fairness ===")
    fair_rows = []
    for cohort, df in results.items():
        if df["age"].isna().all() or df["sex_binary"].isna().all():
            continue
        model_cols = [(m, c) for m, c in MODEL_COLS if c in df and not df[c].isna().all()]
        subgroups = {
            "Male": df["sex_binary"] == 1,
            "Female": df["sex_binary"] == 0,
            "Age<65": df["age"] < 65,
            "Age>=65": df["age"] >= 65,
        }
        for model, col in model_cols:
            for sg, mask in subgroups.items():
                if mask.sum() < 20:
                    continue
                aucs, auprcs = bootstrap_ci(df.loc[mask, "y_true"].values,
                                            df.loc[mask, col].values, n_boot=500)
                a_mean, a_lo, a_hi = fmt_ci(aucs)
                p_mean, p_lo, p_hi = fmt_ci(auprcs)
                fair_rows.append({"cohort": cohort, "model": model, "subgroup": sg,
                                  "n": int(mask.sum()),
                                  "auroc": round(a_mean, 4), "auroc_lo": round(a_lo, 4),
                                  "auroc_hi": round(a_hi, 4), "auprc": round(p_mean, 4),
                                  "auprc_lo": round(p_lo, 4), "auprc_hi": round(p_hi, 4)})
                print(f"  {cohort:<12} {model:<9} {sg:<9} n={mask.sum():>7,}  AUROC {a_mean:.4f} "
                      f"[{a_lo:.4f}-{a_hi:.4f}]")
    metrics["subgroup_fairness"] = fair_rows

    # ---- 3b. Forest plot (development cohort subgroups, AUROC) ----
    if fusion_cohorts:
        dev = fusion_cohorts[0]
        dev_df = results[dev]
        dev_model_cols = [(m, c) for m, c in MODEL_COLS
                          if c in dev_df and not dev_df[c].isna().all()]
        subgroup_order = ["Male", "Female", "Age<65", "Age>=65"]
        fig, axes = plt.subplots(1, len(dev_model_cols),
                                 figsize=(5.5 * len(dev_model_cols), 4.5), squeeze=False)
        for ax, (model, col) in zip(axes[0], dev_model_cols):
            o_mean, o_lo, o_hi = fmt_ci(bootstrap_ci(dev_df["y_true"].values,
                                                     dev_df[col].values, n_boot=1000)[0])
            by_sg = {r["subgroup"]: r for r in fair_rows
                     if r["cohort"] == dev and r["model"] == model}
            present = [s for s in subgroup_order if s in by_sg]
            ys = np.arange(len(present))[::-1]
            means = [by_sg[s]["auroc"] for s in present]
            lo_err = [by_sg[s]["auroc"] - by_sg[s]["auroc_lo"] for s in present]
            hi_err = [by_sg[s]["auroc_hi"] - by_sg[s]["auroc"] for s in present]
            ax.errorbar(means, ys, xerr=[lo_err, hi_err], fmt="o", color="#2E86AB",
                        capsize=4, linewidth=1.5, markersize=6)
            ax.axvline(o_mean, color="#C0392B", linestyle="--", linewidth=1.5,
                       label=f"Overall {o_mean:.4f}")
            ax.set_yticks(ys); ax.set_yticklabels(present, fontsize=9)
            ax.set_xlabel("AUROC (95% CI)"); ax.set_xlim(0.5, 1.0)
            ax.set_title(f"{dev} — {model}", fontsize=10)
            ax.grid(axis="x", alpha=0.3); ax.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(rdir / "forest_plot_fairness.png", dpi=300)
        plt.close()
        print(f"  Saved {rdir / 'forest_plot_fairness.png'}")

    # ---- 4. Calibration (fusion where available, else ECG-only for external) ----
    # External cohorts have no fusion model -> use ECG-only probabilities so their
    # calibration / DCA are still reported (TRIPOD-AI external evaluation).
    cal_cohorts = []
    for c in results:
        df = results[c]
        use_fusion = "prob_fusion" in df and not df["prob_fusion"].isna().all()
        if use_fusion or not df["prob_ecg_only"].isna().all():
            cal_cohorts.append((c, "prob_fusion" if use_fusion else "prob_ecg_only",
                                "Fusion" if use_fusion else "ECG-only"))

    print("\n=== 4. Calibration ===")
    cal_rows = []
    fig, axes = plt.subplots(1, max(1, len(cal_cohorts)), figsize=(6 * max(1, len(cal_cohorts)), 5), squeeze=False)
    for ax, (cohort, pcol, mname) in zip(axes[0], cal_cohorts):
        df = results[cohort]
        y, p = df["y_true"].values, df[pcol].values
        bs = brier_score_loss(y, p)
        cal_rows.append({"cohort": cohort, "model": mname, "brier_score": round(bs, 4)})
        print(f"  {cohort:<10} {mname:<8} Brier = {bs:.4f}")
        CalibrationDisplay.from_predictions(y, p, n_bins=10, ax=ax,
                                            name=f"{cohort} {mname}",
                                            strategy="uniform")
        ax.set_title(f"{cohort} — Reliability Diagram")
    plt.tight_layout()
    plt.savefig(rdir / "calibration_plots.png", dpi=300)
    plt.close()
    print(f"  Saved {rdir / 'calibration_plots.png'}")
    metrics["calibration"] = cal_rows

    # ---- 5. DCA (fusion where available, else ECG-only for external) ----
    print("\n=== 5. Decision Curve Analysis ===")
    fig, axes = plt.subplots(1, max(1, len(cal_cohorts)), figsize=(6 * max(1, len(cal_cohorts)), 5), squeeze=False)
    for ax, (cohort, pcol, mname) in zip(axes[0], cal_cohorts):
        df = results[cohort]
        dca_df = pd.DataFrame({"event": df["y_true"].values,
                               "model_risk": df[pcol].values})
        res = dcurves.dca(data=dca_df, outcome="event", modelnames=["model_risk"],
                          thresholds=np.arange(0.01, 0.51, 0.01))
        piv = res.pivot_table(index="threshold", columns="model", values="net_benefit")
        for col in piv.columns:
            label = {"model_risk": mname, "all": "Treat All", "none": "Treat None"}.get(col, col)
            ls = "-" if col == "model_risk" else "--"
            ax.plot(piv.index, piv[col], linewidth=2, linestyle=ls, label=label)
        ax.set_xlabel("Threshold Probability"); ax.set_ylabel("Net Benefit")
        ax.set_title(f"{cohort} — Decision Curve ({mname})")
        ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(rdir / "dca_plots.png", dpi=300)
    plt.close()
    print(f"  Saved {rdir / 'dca_plots.png'}")

    # ---- 6. SHAP (MIMIC, HEEDB) ----
    print("\n=== 6. SHAP feature importance ===")
    import shap
    fig, axes = plt.subplots(1, max(1, len(fusion_cohorts)), figsize=(7 * max(1, len(fusion_cohorts)), 6), squeeze=False)
    for ax, cohort in zip(axes[0], fusion_cohorts):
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
    plt.tight_layout()
    plt.savefig(rdir / "shap_summary_plots.png", dpi=300)
    plt.close()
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
        for model, col in MODEL_COLS:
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
        for model, col in MODEL_COLS:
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

    with open(rdir / "all_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=float)
    print(f"\nSaved {rdir / 'all_metrics.json'}")
    print("Done.")


if __name__ == "__main__":
    main()
