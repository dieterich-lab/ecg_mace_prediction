#!/usr/bin/env python3
"""recalibration_in_the_large.py — local intercept update ("recalibration-in-the-large") for the
external cohorts, both backbones, Fusion-784 and ECG-only.

TRIPOD model updating, simplest form: the development model and its development Platt map are
kept; only the intercept is re-estimated on the external cohort,
    logit(p_upd) = logit(p_dev) + a,   a fitted by logistic regression with offset logit(p_dev).
It needs one parameter (the local baseline risk) and leaves the ranking — AUROC — unchanged.

Reported per cohort x backbone x arm (development map = same maps and arrays as Figure 3):
  * before: O:E, Brier, calibration intercept (CITL = a) and slope
  * after : O:E and Brier in-sample (O:E = 1 by construction) and **5-fold patient-level
            cross-fitted** (a fitted on 4/5 of the patients, applied to the held-out 1/5), which
            is the honest estimate of what the update achieves on new patients of that site
  * net benefit at 10 % and 20 % thresholds, before and after (cross-fitted)
  * patient-clustered bootstrap 95 % CI for a and the slope (200 replicates, seed 42)
Slope is NOT changed by an intercept update; slope < 1 means predictions are too extreme.

Run with MACE_ROOT=<final_v3>. Writes (new folder only):
  <MACE_ROOT>/outputs/recalibration_external/recalibration_in_the_large.{json,md}
  <MACE_ROOT>/outputs/recalibration_external/calibration_after_intercept_update.{png,pdf}
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("MACE_ROOT", "/prj/acribis/ecg_mace_prediction"))
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_paper_figures as F  # noqa: E402  (Figure 3 maps, arrays and helpers)
from patient_ids import clusters, load_ids, resample  # noqa: E402

OUT = ROOT / "outputs/recalibration_external"
COHORTS = {"DZHK": "DZHK", "Heidelberg": "UKHD", "Emory": "HEEDB-EUH"}
BACKBONES = {"MIMIC backbone": "MIMIC-IV", "HEEDB backbone": "HEEDB-MGH"}
ARMS = {"Fusion-784": ("prob_fusion784.npy", 0), "ECG-only": ("prob_ecg_only.npy", 1)}
N_BOOT, K_FOLD, SEED = 200, 5, 42
EPS = 1e-6


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def fit_intercept(y, off, iters=50):
    """Logistic regression y ~ 1 with offset `off` (Newton); returns a."""
    a = float(np.log(y.mean() / (1 - y.mean())) - np.log(expit(off).mean() / (1 - expit(off).mean())))
    for _ in range(iters):
        p = expit(off + a)
        g, h = float(np.sum(y - p)), float(np.sum(p * (1 - p)))
        step = g / max(h, 1e-12)
        a += step
        if abs(step) < 1e-10:
            break
    return a


def fit_slope(y, x, iters=50):
    """Logistic regression y ~ b0 + b1*x (Newton); returns (b0, b1)."""
    b = np.zeros(2)
    X = np.column_stack([np.ones_like(x), x])
    for _ in range(iters):
        p = expit(X @ b)
        W = p * (1 - p)
        H = X.T @ (X * W[:, None])
        step = np.linalg.solve(H, X.T @ (y - p))
        b += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return float(b[0]), float(b[1])


def net_benefit(y, p, t):
    tp = np.sum((p >= t) & (y == 1)); fp = np.sum((p >= t) & (y == 0)); n = len(y)
    return float(tp / n - fp / n * t / (1 - t))


def main() -> None:
    fig_only = "--figure-only" in sys.argv          # redraw the figure from the same arrays only
    if not fig_only and OUT.exists() and any(OUT.iterdir()):
        raise SystemExit(f"{OUT} exists and is not empty -- not overwriting")
    OUT.mkdir(parents=True, exist_ok=True)
    maps = {bb: F._cal_arms(bb)[1] for bb in BACKBONES}      # [(label, raw, (slope, icept), colour)]
    rng = np.random.default_rng(SEED)
    rows, curves = [], {}
    for cohort, cname in COHORTS.items():
        for bb, bname in BACKBONES.items():
            d = ROOT / F.CAL_EXT[bb][cohort]
            y = np.load(d / "targets.npy").astype(int)
            ids = load_ids(ROOT, cohort, len(y))
            cl = clusters(ids)
            pid_index = np.unique(ids, return_inverse=True)[1]
            fold = np.random.default_rng(SEED).integers(0, K_FOLD, pid_index.max() + 1)[pid_index]
            for arm, (fname, k) in ARMS.items():
                raw = np.load(d / fname).astype(float)
                s, i = maps[bb][k][2]
                p_dev = F._apply_platt(raw, s, i)
                off = logit(p_dev)
                a = fit_intercept(y, off)
                b0, b1 = fit_slope(y, off)
                p_in = expit(off + a)
                p_cv = np.empty_like(p_dev)
                for f in range(K_FOLD):
                    tr, te = fold != f, fold == f
                    p_cv[te] = expit(off[te] + fit_intercept(y[tr], off[tr]))
                boots_a, boots_s = [], []
                for _ in range(0 if fig_only else N_BOOT):
                    j = resample(rng, len(y), cl)
                    if y[j].sum() in (0, len(j)):
                        continue
                    boots_a.append(fit_intercept(y[j], off[j]))
                    boots_s.append(fit_slope(y[j], off[j])[1])
                oe = lambda p: float(y.mean() / p.mean())
                br = lambda p: float(np.mean((p - y) ** 2))
                rec = dict(cohort=cname, backbone=bname, arm=arm, n=int(len(y)), patients=int(len(cl)),
                           prevalence=round(float(y.mean()), 4),
                           mean_pred_dev=round(float(p_dev.mean()), 4),
                           oe_dev=round(oe(p_dev), 3), brier_dev=round(br(p_dev), 4),
                           citl_a=round(a, 3), citl_a_ci=[round(float(np.percentile(boots_a, q)), 3) if boots_a else None for q in (2.5, 97.5)],
                           slope=round(b1, 3), slope_ci=[round(float(np.percentile(boots_s, q)), 3) if boots_s else None for q in (2.5, 97.5)],
                           oe_updated_insample=round(oe(p_in), 3), brier_updated_insample=round(br(p_in), 4),
                           oe_updated_crossfit=round(oe(p_cv), 3), brier_updated_crossfit=round(br(p_cv), 4),
                           nb10_dev=round(net_benefit(y, p_dev, 0.10), 4), nb10_updated=round(net_benefit(y, p_cv, 0.10), 4),
                           nb20_dev=round(net_benefit(y, p_dev, 0.20), 4), nb20_updated=round(net_benefit(y, p_cv, 0.20), 4),
                           treat_all_nb10=round(float(y.mean() - (1 - y.mean()) * 0.10 / 0.90), 4),
                           treat_all_nb20=round(float(y.mean() - (1 - y.mean()) * 0.20 / 0.80), 4),
                           n_boot_ok=len(boots_a))
                rows.append(rec)
                if arm == "Fusion-784":
                    curves.setdefault(cohort, []).append((bname, y, p_dev, p_cv))
                if not fig_only:
                  print(f"{cname:10s} {bname:9s} {arm:10s} O:E {rec['oe_dev']:.2f} -> {rec['oe_updated_crossfit']:.2f} "
                      f"(cross-fit) | CITL {a:+.2f} {rec['citl_a_ci']} | slope {b1:.2f} {rec['slope_ci']} | "
                      f"Brier {rec['brier_dev']:.4f} -> {rec['brier_updated_crossfit']:.4f} | "
                      f"NB10 {rec['nb10_dev']:+.4f} -> {rec['nb10_updated']:+.4f} (treat-all {rec['treat_all_nb10']:+.4f})",
                      flush=True)

    payload = {"method": "intercept-only update on the logit of the development-calibrated risk "
                         "(recalibration-in-the-large); slope unchanged by design",
               "development_maps": "same Platt maps and arrays as Figure 3 (make_paper_figures._cal_arms, CAL_EXT)",
               "crossfit": f"{K_FOLD}-fold, folds by patient, seed {SEED}",
               "bootstrap": f"patient-clustered, {N_BOOT} replicates, seed {SEED} (CI for intercept and slope)",
               "rows": rows}
    if not fig_only:
        (OUT / "recalibration_in_the_large.json").write_text(json.dumps(payload, indent=1))
        hdr = ("| Cohort | Backbone | Arm | n | Prevalence | O:E dev map | O:E after update (cross-fitted) | "
               "Intercept update a [95 % CI] | Calibration slope [95 % CI] | Brier dev → updated | "
               "Net benefit @10 % dev → updated (treat-all) |\n|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        body = "".join(
            f"| {r['cohort']} | {r['backbone']} | {r['arm']} | {r['n']:,} | {100 * r['prevalence']:.1f} % | {r['oe_dev']:.2f} | "
            f"{r['oe_updated_crossfit']:.2f} | {r['citl_a']:+.2f} [{r['citl_a_ci'][0]:+.2f}, {r['citl_a_ci'][1]:+.2f}] | "
            f"{r['slope']:.2f} [{r['slope_ci'][0]:.2f}, {r['slope_ci'][1]:.2f}] | {r['brier_dev']:.4f} → {r['brier_updated_crossfit']:.4f} | "
            f"{r['nb10_dev']:+.4f} → {r['nb10_updated']:+.4f} ({r['treat_all_nb10']:+.4f}) |\n" for r in rows)
        (OUT / "recalibration_in_the_large.md").write_text(
            "# External calibration after a local intercept update (recalibration-in-the-large)\n\n" + hdr + body)

    # figure: Figure 3 panels C-E after the intercept update (cross-fitted), both backbones
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    F.apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(F.W2, 0.36 * F.W2))
    col = {"MIMIC-IV": F.C_MIMIC, "HEEDB-MGH": F.C_HEEDB}
    for ax, letter, (cohort, cname) in zip(axes, "ABC", COHORTS.items()):
        cv = [(f"{b} backbone (O:E {r_oe:.2f})", y, p, col[b], "-")
              for (b, y, _pd, p), r_oe in zip(curves[cohort],
                                              [r["oe_updated_crossfit"] for r in rows
                                               if r["cohort"] == cname and r["arm"] == "Fusion-784"])]
        nb = 10 if len(cv[0][1]) >= 10000 else 5
        F._cal_panel(ax, f"{letter}    {cname}", cv, nb, F._curves_lim(cv, nb, floor=0.15))
        ax.legend(loc="upper left", fontsize=F.MIN_PT, frameon=True, framealpha=1.0, edgecolor="none")
    fig.tight_layout()
    if "--fig-out" in sys.argv:          # figure of the calibration after the local update
        F.save(fig, Path(sys.argv[sys.argv.index("--fig-out") + 1]), "FigureS4_calibration_after_local_update")
    else:
        for ext in ("png", "pdf"):
            fig.savefig(OUT / f"calibration_after_intercept_update.{ext}", dpi=600, bbox_inches="tight")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
