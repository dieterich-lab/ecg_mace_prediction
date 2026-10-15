#!/usr/bin/env python3
"""plot_poster_shap.py — poster SHAP beeswarm, top-N, ECG embeddings highlighted.

WHY THIS EXISTS
---------------
The shipped `shap_summary_fusion_{cohort}.png` shows the top **20** features. For a
large-format poster that is too dense: the reviewer asked for the top 7-10 only, with
the ECG-embedding rows visually flagged, because the whole point of the figure is to
answer "is the AI just reading Age and ignoring the ECG?".

Answer, measured: no. On both backbones the single highest-attributed feature is an
ECG embedding dimension, and 5 of the top 10 are ECG. Highlighting those rows makes
that immediately visible instead of requiring the reader to scan the tick labels.

Cohorts
-------
  mimic  — LightGBM fusion on 768-d MIMIC-GPU4 embedding + 16 clinical features
           (outputs/eval6full_mimic/X_fusion_mimic_test.npz, .pkl)
  heedb  — LightGBM fusion on 768-d HEEDB-rawnorm embedding + 16 clinical features
           (heedb_v5/outputs/fusion_v5_rawnorm_784/)

Method
------
`shap.TreeExplainer` (exact for tree ensembles), `--n_sample` rows drawn from the
test split with a fixed seed. Values are for the positive (MACE) class.

Usage
-----
    python plot_poster_shap.py                       # both backbones, top 10
    python plot_poster_shap.py --top_n 8 --cohorts mimic
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path("/prj/acribis/ecg_mace_prediction")

# Figure titles (the raw key doubles as the output filename stem).
DISPLAY = {"mimic": "MIMIC", "heedb": "HEEDB", "mimic_labs": "MIMIC + labs",
           "mimic_labs790": "MIMIC Fusion"}

# Clinician-readable replacements. Anything not listed is prettified generically.
PRETTY = {
    "anchor_age": "Age (years)", "age": "Age (years)",
    "sex": "Sex (female)", "sex_male": "Sex (male)",
    "heart_failure": "Heart failure", "ckd": "Chronic kidney disease",
    "diabetes": "Diabetes", "hypertension": "Hypertension",
    "prior_mi": "Prior myocardial infarction", "afib": "Atrial fibrillation",
    "stroke": "Stroke", "hyperlipidemia": "Hyperlipidaemia",
    "pad": "Peripheral artery disease",
    "valvular_heart_disease": "Valvular heart disease",
    "congenital_heart_disease": "Congenital heart disease",
    "abdominal_aortic_aneurysm": "Abdominal aortic aneurysm",
    "coronary_artery_disease": "Coronary artery disease",
    # Labs — only present in the `mimic_labs` variant (fusion 792). Missing values
    # are left as NaN and routed natively by LightGBM, so these rows encode both
    # "what the value was" and "whether it was measured at all".
    "creatinine": "Creatinine", "hemoglobin": "Haemoglobin",
    "wbc": "White cell count", "potassium": "Potassium",
    "glucose": "Glucose", "sodium": "Sodium",
    "ntprobnp": "NT-proBNP", "troponin_t": "Troponin T",
    # Every variable here is built ONLY from events before the ECG — MIMIC via
    # extract_icd_features.py (dischtime < ecg_time), HEEDB via
    # build_tabular_features.py (RECORDED_DT <= ECG time). Two raw names mislead
    # unless that is spelled out:
    #   cancer — otherwise the first reaction to a cancer term near the top of a
    #            MACE model is "that must be the outcome leaking in";
    #   stroke — the flag is the whole ICD-9 430-438 / ICD-10 I60-I69 range, so it
    #            is mostly *history*, not an incident event: of the coded rows
    #            that set it, 53% are late-effect/sequela codes and 21% artery
    #            stenosis, with only ~6% an acute ischaemic infarct. 48% of
    #            positives carry the code in 2+ prior admissions (median 489 days
    #            before the ECG), which the flag cannot distinguish.
    "cancer": "Cancer (pre-ECG)",
    "stroke": "Prior stroke",
}


def pretty(name: str) -> str:
    """Map a raw feature name to its poster label; mark ECG dims explicitly."""
    if name.startswith("emb_"):
        return f"ECG deep feature {name.split('_', 1)[1]}"
    return PRETTY.get(name, name.replace("_", " ").capitalize())


def load(cohort: str):
    """Return (X, raw_feature_names, model) for one backbone."""
    # `mimic_labs`     792 = 768 ECG + age/sex + 8 labs (incl. BNP, troponin) + 14 ICD
    #                 (deprecated for the poster: BNP/troponin are 94/91% missing and
    #                  troponin is largely a triage signal)
    # `mimic_labs790` 790 = 768 ECG + age/sex + 6 routine labs + 14 ICD.
    #                 The defensible with-labs arm — see build_fusion_labs790.py.
    MIMIC_VARIANTS = {
        "mimic":        ("X_fusion_mimic_test.npz",           "fusion_model_mimic.pkl"),
        "mimic_labs":   ("X_fusion_mimic_labs_test.npz",      "fusion_model_mimic_labs.pkl"),
        "mimic_labs790": ("X_fusion_mimic_labs790_test.npz",  "fusion_model_mimic_labs790.pkl"),
    }
    if cohort in MIMIC_VARIANTS:
        npz, pkl = MIMIC_VARIANTS[cohort]
        d = ROOT / "outputs/eval6full_mimic"
        z = np.load(d / npz)
        names = [str(x) for x in z["feature_names"]]
        return z["X"], names, joblib.load(d / pkl)
    if cohort == "heedb":
        d = ROOT / "heedb_v5/outputs/fusion_v5_rawnorm_784"
        E = np.load(d / "embeddings_test.npy").astype(np.float32)
        T = np.load(d / "tabular_test.npy").astype(np.float32)
        tab = json.loads(
            (ROOT / "outputs/tripod_variants/heedb_tabular16/feature_names.json")
            .read_text())
        names = [f"emb_{i}" for i in range(E.shape[1])] + list(tab)
        model = joblib.load(d / "lgbm_fusion.pkl")
        return np.concatenate([E, T], axis=1), names, model
    raise SystemExit(f"unknown cohort {cohort!r}")


def one(cohort: str, top_n: int, n_sample: int, seed: int, out_dir: Path,
        band: bool) -> dict:
    X, names, model = load(cohort)
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(X), size=min(n_sample, len(X)), replace=False))
    Xs = X[idx]

    sv = np.asarray(shap.TreeExplainer(model).shap_values(Xs, check_additivity=False))
    if sv.ndim == 3:                      # (n, f, classes) -> positive class
        sv = sv[..., -1]

    mabs = np.abs(sv).mean(axis=0)
    order = np.argsort(mabs)[::-1][:top_n]

    X_top = pd.DataFrame(Xs[:, order], columns=[pretty(names[i]) for i in order])
    sv_top = sv[:, order]

    fig = plt.figure(figsize=(9.0, 6.0), dpi=300)
    ax = fig.add_subplot(111)
    shap.summary_plot(sv_top, X_top, show=False, max_display=top_n, plot_size=None)
    ax = plt.gca()

    # --- highlight the ECG-embedding rows -------------------------------------
    is_ecg = [c.startswith("ECG deep feature") for c in X_top.columns]
    ypos = {}
    for yt, lab in zip(ax.get_yticks(), ax.get_yticklabels()):
        ypos[lab.get_text()] = yt
    x0, x1 = ax.get_xlim()
    n_ecg = 0
    for col, flag in zip(X_top.columns, is_ecg):
        if not flag or col not in ypos:
            continue
        n_ecg += 1
        y = ypos[col]
        if band:
            ax.add_patch(Rectangle((x0, y - 0.45), x1 - x0, 0.9,
                                   facecolor="#d62728", alpha=0.10,
                                   edgecolor="none", zorder=0))
            ax.add_patch(Rectangle((x0, y - 0.45), x1 - x0, 0.9,
                                   facecolor="none", edgecolor="#d62728",
                                   linewidth=1.2, zorder=4))
        else:
            ax.add_patch(Rectangle((x0, y - 0.45), x1 - x0, 0.9,
                                   facecolor="none", edgecolor="#d62728",
                                   linewidth=1.6, zorder=4))
    ax.set_xlim(x0, x1)

    # red + bold tick label for the ECG rows
    for lab in ax.get_yticklabels():
        if lab.get_text().startswith("ECG deep feature"):
            lab.set_color("#a11610")
            lab.set_fontweight("bold")

    share = 100 * mabs[order][is_ecg].sum() / mabs[order].sum()
    ax.set_title(f"{DISPLAY.get(cohort, cohort.upper())} — SHAP top {top_n}\n"
                 f"ECG embeddings = {n_ecg}/{top_n} of the top features "
                 f"({share:.0f}% of their combined attribution)",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("SHAP value (impact on predicted 1-year MACE risk)", fontsize=10)

    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"poster_shap_top{top_n}_{cohort}.png"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(png.with_suffix(".svg"), bbox_inches="tight")   # vector copy
    plt.close(fig)

    tbl = pd.DataFrame({
        "rank": np.arange(1, top_n + 1),
        "feature": [pretty(names[i]) for i in order],
        "raw_feature": [str(names[i]) for i in order],
        "is_ecg_embedding": is_ecg,
        "mean_abs_shap": mabs[order],
    })
    tbl.to_csv(out_dir / f"poster_shap_top{top_n}_{cohort}.csv", index=False)

    print(f"\n### {cohort}  (n={len(idx):,} sampled, {len(names)} features)")
    print(f"  ECG rows in top {top_n}: {n_ecg}/{top_n}  -> {share:.1f}% of the top-{top_n} attribution")
    for _, r in tbl.iterrows():
        tag = "ECG" if r.is_ecg_embedding else "   "
        print(f"   {int(r['rank']):>2}. [{tag}] {r.feature:<30}{r.mean_abs_shap:>10.5f}")
    print(f"  saved -> {png.name}")

    return {"cohort": cohort, "n_sampled": int(len(idx)), "top_n": top_n,
            "n_ecg_in_top": int(n_ecg), "ecg_share_pct": float(share),
            "top_features": tbl.feature.tolist()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohorts", nargs="+", default=["mimic", "heedb"])
    ap.add_argument("--top_n", type=int, default=10)
    ap.add_argument("--n_sample", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", type=Path,
                    default=ROOT / "outputs/poster_figs")
    ap.add_argument("--no_band", action="store_true",
                    help="outline the ECG rows only, no tinted band")
    args = ap.parse_args()

    out = [one(c, args.top_n, args.n_sample, args.seed, args.out_dir,
               band=not args.no_band) for c in args.cohorts]
    (args.out_dir / f"poster_shap_top{args.top_n}_summary.json").write_text(
        json.dumps(out, indent=2))
    print(f"\nsummary -> {args.out_dir}/poster_shap_top{args.top_n}_summary.json")


if __name__ == "__main__":
    main()
