#!/usr/bin/env python3
"""clinical_utility.py — the five clinical-utility / survival artifacts.

Produces, per (side, cohort), the artifacts the clinical section needs:

  A. Kaplan-Meier survival curves   km_{side}_{cohort}.png
     3 risk TERTILES from the AI risk score, 365-day horizon, with a
     number-at-risk table beneath each panel, one panel per model class.
  B. Harrell C-index forest         cindex_forest_{side}_{cohort}.png
     All arms with 95% bootstrap CIs + the three class-to-class paired
     bootstrap comparisons (Tabular vs ECG, Fusion vs ECG, Fusion vs Tabular).
  C. 365-day calibration + Brier    calibration365_brier_{side}_{cohort}.png
     Predicted vs KM-observed 1-year risk with the Brier score in the panel.
  D. Subgroup fairness forest       forest_subgroup_{side}_{cohort}.png
     AUROC by Sex and Age<65 / >=65 for every arm, per cohort (the existing
     forest plot only covered the development cohort).

(Decision Curve Analysis is already complete across all four cohorts in
outputs/eval6full_*/dca_{cohort}.png and is not regenerated here.)

WHY A SEPARATE SCRIPT
---------------------
This writes ONLY to --out_dir (default outputs/clinical_utility/). It never touches
outputs/eval6full_*/, outputs/tripod_metrics/ or any pre-existing figure. C-index
values and CIs are READ from all_metrics.json rather than recomputed, so they are
identical to the reported numbers by construction; only the two missing pairwise
comparisons per cohort are computed, which is why this is a background job.

MODEL CLASSES
-------------
"Best tabular" is chosen by C-index within each cohort (MIMIC -> tabular31 with
labs; HEEDB -> tabular_heedb16; external -> the 16-feature deployable arm), and the
fusion/ECG columns follow the side's own backbone, so the HEEDB build's external
panels use the HEEDB-trained models (prob_ecg_only_heedb / prob_tabular16_heedb /
prob_fusion_heedb) and the MIMIC build's use the MIMIC-trained ones.

SIGN CONVENTION
---------------
paired_cindex_test returns risk1 - risk2. Rows are emitted with an explicit
`comparison` label of "<A> minus <B>" so a negative delta can never be misread as
the first arm being worse. (The legacy tables printed a bare negative delta.)
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test
from lifelines.plotting import add_at_risk_counts
from sklearn.metrics import brier_score_loss

ROOT = Path("/prj/acribis/ecg_mace_prediction")
sys.path.insert(0, str(ROOT / "mimic_iv/src/mace_prediction"))

from survival_metrics import paired_cindex_test            # noqa: E402
from binary_evaluation import calibration_365d             # noqa: E402
from arm_registry import (model_cols_for, resolve_label,          # noqa: E402
                          class_cols_for, PAIRINGS)
from fig_layout import paper_grid, flat_axes, hide_unused, save as save_fig  # noqa: E402

HORIZON = 365.0
RISK_TIMES = [0, 60, 120, 180, 240, 300, 365]
N_TERTILES = 3

# (side, cohort) -> {role: probability column}. Derived from the SHARED registry
# (arm_registry.CLASS_COLS) so the pairings here can never disagree with
# binary_evaluation.py, and so every role is same-provenance: for a given
# (side, cohort) the ECG, Tabular and Fusion slots all come from that side's own
# backbone. Roles are relabelled to the paper's "-only" wording.
_ROLE_NAME = {"ECG": "ECG-only", "Tabular": "Tabular-only", "Fusion": "Fusion"}

# The three pre-specified pairings, in order. Mirrors arm_registry.PAIRINGS.
PAIR_ROLE_PAIRS = [("Fusion", "Tabular-only"), ("Fusion", "ECG-only"),
                   ("ECG-only", "Tabular-only")]


def classes_for(side: str, cohort: str) -> dict:
    """{role: column} for this side/cohort, from the shared registry."""
    return {_ROLE_NAME[r]: c
            for r, c in class_cols_for(side, cohort).items() if r in _ROLE_NAME}


def n_at_risk(t: np.ndarray, times=RISK_TIMES) -> dict:
    """Subjects still under observation at each time point (t_i >= time)."""
    t = np.asarray(t, float)
    return {int(x): int((t >= x).sum()) for x in times}


def km_panel(ax, t, e, p, title, tier_label=True):
    """One KM panel: N tertiles by predicted risk + number-at-risk table."""
    q = pd.qcut(p, N_TERTILES, labels=False, duplicates="drop")
    groups, fitters, labels = {}, [], []
    for b in sorted(pd.Series(q).dropna().unique()):
        m = q == b
        groups[b] = (np.asarray(t)[m], np.asarray(e)[m].astype(bool))
    for i, b in enumerate(sorted(groups)):
        tt, ee = groups[b]
        kmf = KaplanMeierFitter()
        kmf.fit(tt, ee, label=f"T{i+1} (n={len(tt):,}, ev={int(ee.sum()):,})")
        kmf.plot_survival_function(ax=ax, ci_show=True, linewidth=2)
        fitters.append(kmf); labels.append(f"T{i+1}")
    lo, hi = groups[min(groups)], groups[max(groups)]
    lr_lohi = logrank_test(lo[0], hi[0], event_observed_A=lo[1], event_observed_B=hi[1])
    # overall test across all tertiles
    all_t = np.concatenate([groups[b][0] for b in sorted(groups)])
    all_g = np.concatenate([np.full(len(groups[b][0]), b) for b in sorted(groups)])
    all_e = np.concatenate([groups[b][1].astype(int) for b in sorted(groups)])
    overall = multivariate_logrank_test(all_t, all_g, all_e)
    ax.set_xlim(0, HORIZON); ax.set_ylim(0, 1)
    ax.set_xlabel("Days"); ax.set_ylabel("MACE-free survival")
    ax.set_title(f"{title}\nT1 vs T{N_TERTILES} log-rank p = {lr_lohi.p_value:.2e}"
                 f"   |   overall p = {overall.p_value:.2e}", fontsize=9)
    ax.grid(alpha=0.3); ax.legend(fontsize=7, loc="lower left")
    ax.set_xticks(RISK_TIMES)
    # numbers at risk, drawn beneath the curve
    add_at_risk_counts(*fitters, ax=ax, rows_to_show=["At risk"],
                       labels=[f"T{i+1}" for i in range(len(fitters))],
                       fontsize=6, ypos=-0.42)
    return {"logrank_extreme_p": float(lr_lohi.p_value),
            "logrank_overall_p": float(overall.p_value),
            "tertile_n": {f"T{i+1}": int(len(v[0])) for i, v in enumerate(groups.values())},
            "tertile_events": {f"T{i+1}": int(v[1].sum()) for i, v in enumerate(groups.values())},
            "at_risk": n_at_risk(t)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=Path, default=ROOT / "outputs/clinical_utility")
    ap.add_argument("--n_boot", type=int, default=2000,
                    help="bootstrap resamples for the new paired C-index tests")
    ap.add_argument("--only_cindex_pairs", action="store_true",
                    help="run only the (slow) pairwise C-index tests and merge")
    args = ap.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    summary: dict = {}
    if (out / "clinical_utility.json").exists() and args.only_cindex_pairs:
        summary = json.loads((out / "clinical_utility.json").read_text())

    for side in ("mimic", "heedb"):
        rdf = ROOT / f"outputs/eval6full_{side}/results_dfs.pkl"
        mdf = ROOT / f"outputs/eval6full_{side}/all_metrics.json"
        if not rdf.exists():
            print(f"skip {side}: no {rdf}")
            continue
        R = pickle.load(open(rdf, "rb"))
        M = json.loads(mdf.read_text())
        SIDE = side.upper()
        print(f"\n################ {SIDE} side ################")

        # C-index + CI straight from the reported metrics — never recomputed, so the
        # figure cannot disagree with the table.
        ci_rows = {(r["cohort"], r["model"]): r for r in M["bootstrap_cindex"]}
        sub_rows = M["subgroup_fairness"]

        for cohort, df in R.items():
            classes = classes_for(SIDE, cohort)
            if not classes:
                continue
            t = df["time_to_event"].to_numpy(float)
            e = df["event"].to_numpy(bool)
            y = df["y_true"].to_numpy(int)
            # Summary is nested side -> cohort. Keying by cohort alone made the three
            # EXTERNAL cohorts collide across builds: the HEEDB pass found the MIMIC
            # pass's comparison labels already present, skipped its own pairwise tests,
            # and then plotted the MIMIC-trained deltas in cindex_forest_heedb_*.png.
            blk = summary.setdefault(side, {}).setdefault(cohort, {})
            print(f"\n=== {cohort}  n={len(df):,}  events={int(e.sum()):,} "
                  f"({e.mean()*100:.1f}%) ===")

            # ---------------- A. Kaplan-Meier ----------------
            fig, axes = paper_grid(len(classes), panel_w=6.4, panel_h=6.4)
            km_info = {}
            for ax, (cname, col) in zip(flat_axes(axes), classes.items()):
                arm = resolve_label(SIDE, col, cohort)
                km_info[f"{cname} ({arm})"] = km_panel(
                    ax, t, e, df[col].to_numpy(float), f"{cohort} — {arm}")
            hide_unused(axes, len(classes))
            fig.suptitle(f"{cohort} — 365-day MACE-free survival by AI risk tertile",
                         fontsize=12)
            save_fig(fig, out / f"km_{side}_{cohort.lower()}.png")
            print(f"  [A] km_{side}_{cohort.lower()}.png")
            blk["km"] = {"cohort": cohort, "side": SIDE,
                         "model_classes": classes, "panels": km_info}

            # ---------------- C. 365-day calibration + Brier ----------------
            calcol = classes["Fusion"]
            calnpz = ROOT / f"outputs/calibration_v2/calibrated_{side}_{cohort.lower()}.npz"
            p_raw = df[calcol].to_numpy(float)
            p_cal = None
            if calnpz.exists():
                d = np.load(calnpz)
                if f"{calcol}__calibrated" in d.files:
                    p_cal = np.asarray(d[f"{calcol}__calibrated"], float)
                    # Guard against a calibration map that is stale relative to this
                    # results_dfs (different split sizes) — better to fall back to raw
                    # with a loud warning than to crash or silently mis-pair rows.
                    if len(p_cal) != len(df):
                        print(f"  WARNING {cohort}: calibrated array has {len(p_cal):,} "
                              f"rows but the cohort has {len(df):,} — using RAW")
                        p_cal = None
            use = p_cal if p_cal is not None else p_raw
            cal = calibration_365d(t, e, use)
            brier_cal = float(brier_score_loss(y, use))
            brier_raw = float(brier_score_loss(y, p_raw))
            fig, ax = plt.subplots(figsize=(7, 6))
            ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
            if p_cal is not None:
                obs_raw = calibration_365d(t, e, p_raw)
                if len(obs_raw):
                    ax.plot(obs_raw["pred"], obs_raw["obs"], "s--", color="#999999",
                            lw=1.2, markersize=4,
                            label=f"raw  (Brier {brier_raw:.4f})")
            ax.plot(cal["pred"], cal["obs"], "o-", color="#2E86AB", lw=2, markersize=6,
                    label=(f"calibrated  (Brier {brier_cal:.4f})" if p_cal is not None
                           else f"raw  (Brier {brier_cal:.4f})"))
            ax.set_xlabel("Predicted 365-day MACE risk")
            ax.set_ylabel("Observed 365-day MACE risk (Kaplan-Meier)")
            ax.set_title(f"{cohort} — 365-day calibration\n"
                         f"{resolve_label(SIDE, calcol, cohort)}   "
                         f"Brier = {brier_cal:.4f}   "
                         f"observed mean = {cal['obs'].mean():.3f}", fontsize=10)
            ax.legend(fontsize=8, loc="upper left"); ax.grid(alpha=0.3)
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            save_fig(fig, out / f"calibration365_brier_{side}_{cohort.lower()}.png")
            print(f"  [C] calibration365_brier_{side}_{cohort.lower()}.png  "
                  f"Brier {brier_cal:.4f} (raw {brier_raw:.4f})")
            blk["calibration_365d"] = {
                "model": resolve_label(SIDE, calcol, cohort),
                "calibrated": p_cal is not None,
                "brier_calibrated": round(brier_cal, 5),
                "brier_raw": round(brier_raw, 5),
                "pred_mean": round(float(use.mean()), 4),
                "obs_mean": round(float(cal["obs"].mean()), 4),
                "bins": [{"pred": round(float(r["pred"]), 4),
                          "obs": round(float(r["obs"]), 4), "n": int(r["n"])}
                         for _, r in cal.iterrows()]}

            # ---------------- D. Subgroup fairness forest ----------------
            # The subgroup design is champion-fusion + INTERNAL cohorts only, so the
            # external cohorts have no subgroup rows. Skip rather than emit a figure
            # whose subgroup panel is silently empty. (The eval writes
            # forest_plot_subgroup_fusion.png for the internal cohorts.)
            cohort_sub = [r for r in sub_rows if r["cohort"] == cohort]
            if not cohort_sub:
                print(f"  [D] forest_subgroup_{side}_{cohort.lower()}.png — SKIPPED "
                      f"(subgroups are champion-fusion, internal cohorts only)")
            else:
                arms = [(lbl, col) for lbl, col in model_cols_for(SIDE, cohort)
                        if col in df.columns and not df[col].isna().all()]
                sg_order = ["Male", "Female", "Age<65", "Age>=65"]
                height = max(3.0, 0.62 * len(arms)) * len(sg_order) / 4 + 2.0
                fig, axes2 = plt.subplots(1, 2, figsize=(13, max(5.5, height)))
                ax = axes2[0]
                xpos = np.arange(len(arms))[::-1]
                ov = [ci_rows.get((cohort, lbl)) for lbl, _ in arms]
                ax.errorbar([r["cindex"] for r in ov if r],
                            xpos[[i for i, r in enumerate(ov) if r]],
                            xerr=[[r["cindex"] - r["cindex_lo"] for r in ov if r],
                                  [r["cindex_hi"] - r["cindex"] for r in ov if r]],
                            fmt="o", color="#111", capsize=4, lw=1.6,
                            label="overall C-index")
                ax.set_yticks(xpos)
                ax.set_yticklabels([l for l, _ in arms], fontsize=7)
                ax.set_xlabel("Harrell C-index (95% CI)")
                ax.grid(axis="x", alpha=0.3)
                ax.set_title(f"{cohort} — overall", fontsize=10)
                ax2 = axes2[1]
                for i, (lbl, _) in enumerate(arms):
                    xs, ys = [], []
                    for j, sg in enumerate(sg_order):
                        rec = next((r for r in cohort_sub
                                    if r["model"] == lbl and r["subgroup"] == sg),
                                   None)
                        if rec:
                            xs.append(rec["auroc"])
                            ys.append(xpos[i] + (1.5 - j) * 0.14)
                    if xs:
                        ax2.plot(xs, ys, "o", ms=4,
                                 color="#2E86AB" if i % 2 == 0 else "#C0392B")
                ax2.set_yticks(xpos)
                ax2.set_yticklabels([l for l, _ in arms], fontsize=7)
                ax2.set_xlabel("Subgroup AUROC")
                ax2.grid(axis="x", alpha=0.3)
                ax2.set_xlim(0.5, 1.0); ax2.axvline(0.5, color="#888", lw=0.8)
                ax2.set_title(f"{cohort} — subgroups  "
                              f"(markers: {', '.join(sg_order)}, 4 per arm)",
                              fontsize=9)
                save_fig(fig, out / f"forest_subgroup_{side}_{cohort.lower()}.png")
                print(f"  [D] forest_subgroup_{side}_{cohort.lower()}.png")

            # ---------------- B. C-index forest + pairwise tests ----------------
            # Every (side, cohort) runs the SAME three pre-specified pairings.
            # `--only_cindex_pairs` recomputes just the ones not already stored.
            pair_rows = [r for r in blk.get("cindex_pairs", [])
                         if "comparison_key" in r]   # drop pre-schema rows, else duplicates
            # Resume on the CLASS-level key, not the display label. The class token
            # ("Fusion minus Tabular-only") is stable; the display label embeds the
            # resolved arm names, which differ per side and would otherwise force a
            # needless recompute.
            done = {r["comparison_key"] for r in pair_rows}
            pairs = [p for p in PAIR_ROLE_PAIRS
                     if f"{p[0]} minus {p[1]}" not in done] \
                if args.only_cindex_pairs else list(PAIR_ROLE_PAIRS)
            for a, b in pairs:
                key = f"{a} minus {b}"
                if key in done:
                    continue
                # Name the ACTUAL arms. On the external cohorts both a MIMIC-trained
                # and a HEEDB-trained variant of each class exists, so a bare
                # "Tabular-only minus ECG-only" is ambiguous — it does not say which
                # of the two backbones was tested.
                la = resolve_label(SIDE, classes[a], cohort)
                lb = resolve_label(SIDE, classes[b], cohort)
                label = f"{la} minus {lb}"
                r1 = df[classes[a]].to_numpy(float)
                r2 = df[classes[b]].to_numpy(float)
                d, lo, hi, pv = paired_cindex_test(t, e, r1, r2, n_boot=args.n_boot)
                pair_rows.append({
                    "comparison": label,
                    "comparison_key": key,
                    "arm_a": la, "arm_b": lb,
                    "cindex_a": float(ci_rows.get((cohort, la), {}).get("cindex", np.nan)),
                    "cindex_b": float(ci_rows.get((cohort, lb), {}).get("cindex", np.nan)),
                    "delta": round(float(d), 4),
                    "delta_lo": round(float(lo), 4), "delta_hi": round(float(hi), 4),
                    "p_value": float(pv), "n_boot": args.n_boot,
                    "positive_means": f"{la} has the higher C-index",
                })
                print(f"  [B] {key:<28} dC={d:+.4f} [{lo:+.4f},{hi:+.4f}] p={pv:.2e}")

            fig, axes3 = plt.subplots(1, 2, figsize=(12.5, max(5.5, 0.5 * len(arms) + 2)),
                                      width_ratios=[1.5, 1])
            axL = axes3[0]
            means = [r["cindex"] for r in ov if r]
            lo_e = [r["cindex"] - r["cindex_lo"] for r in ov if r]
            hi_e = [r["cindex_hi"] - r["cindex"] for r in ov if r]
            keep = [i for i, r in enumerate(ov) if r]
            axL.errorbar(means, xpos[keep], xerr=[lo_e, hi_e], fmt="o",
                         color="#2E86AB", capsize=4, lw=1.6, ms=6)
            axL.set_yticks(xpos)
            axL.set_yticklabels([f"{l}\n(C={r['cindex']:.3f})" if r else l
                                 for (l, _), r in zip(arms, ov)], fontsize=7)
            axL.set_xlabel("Harrell C-index (95% bootstrap CI)")
            axL.set_title(f"{cohort} — C-index by arm", fontsize=10)
            axL.grid(axis="x", alpha=0.3)
            axR = axes3[1]
            yp = np.arange(len(pair_rows))[::-1]
            axR.errorbar([r["delta"] for r in pair_rows], yp,
                         xerr=[[r["delta"] - r["delta_lo"] for r in pair_rows],
                               [r["delta_hi"] - r["delta"] for r in pair_rows]],
                         fmt="o", color="#C0392B", capsize=4, lw=1.6, ms=7)
            axR.axvline(0, color="#444", ls="--", lw=1.2)
            for y, r in zip(yp, pair_rows):
                star = "***" if r["p_value"] < 0.001 else ("**" if r["p_value"] < 0.01
                       else ("*" if r["p_value"] < 0.05 else "n.s."))
                axR.annotate(f"p={r['p_value']:.1e} {star}", (r["delta"], y),
                             textcoords="offset points", xytext=(0, 9),
                             ha="center", fontsize=7)
            axR.set_yticks(yp); axR.set_yticklabels([r["comparison"] for r in pair_rows],
                                                    fontsize=7)
            axR.set_xlabel("ΔC-index (95% CI);  > 0 means the first arm is better")
            axR.set_title(f"{cohort} — paired bootstrap comparisons", fontsize=10)
            axR.grid(axis="x", alpha=0.3)
            save_fig(fig, out / f"cindex_forest_{side}_{cohort.lower()}.png")
            print(f"  [B] cindex_forest_{side}_{cohort.lower()}.png")
            blk["cindex_pairs"] = pair_rows
            blk["cindex_arms"] = [
                {"model": l, "cindex": r["cindex"], "lo": r["cindex_lo"],
                 "hi": r["cindex_hi"]} for (l, _), r in zip(arms, ov) if r]

    (out / "clinical_utility.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {out / 'clinical_utility.json'}")


if __name__ == "__main__":
    main()
