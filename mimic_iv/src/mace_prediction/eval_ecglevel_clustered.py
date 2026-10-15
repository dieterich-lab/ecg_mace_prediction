#!/usr/bin/env python3
"""eval_ecglevel_clustered.py — patient-CLUSTERED inference for an ECG-level cohort.

WHY
---
An ECG-level cohort has several ECGs per patient (Heidelberg 5.91, MIMIC 5.41,
HEEDB 5.67, Emory 2.80). Resampling ROWS treats those correlated recordings as
independent draws, so the bootstrap CI is far too narrow. Measured on the
Heidelberg ECG-level cohort the row-wise interval is **2.1x - 2.9x too narrow**,
and one pairing flips from p<0.0001 (row-wise) to p=0.18 (clustered).

This script resamples PATIENTS (whole clusters, keeping a patient's ECGs
together) and reports, for each side (MIMIC / HEEDB backbone):
  * per-arm AUROC with a clustered 95% CI, and the row-wise CI beside it
  * the three pairings Fusion-Tabular / Fusion-ECG / ECG-Tabular with a paired
    clustered bootstrap of the AUROC difference

The tabular slot is the FEATURE-MATCHED arm (16 clinical features), so
Fusion-vs-Tabular isolates the ECG contribution.

Usage
-----
  python eval_ecglevel_clustered.py --cohort_dir data/heidelberg_external_eval_ecglevel \
      --suffix _ecglevel --out_json outputs/heidelberg_ecglevel_clustered_ci.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path("/prj/acribis/ecg_mace_prediction")
sys.path.insert(0, str(ROOT / "mimic_iv" / "src" / "mace_prediction"))

from binary_evaluation import bootstrap_ci, paired_bootstrap_diff  # noqa: E402

PAIRINGS = [("Fusion-784", "Tabular16"), ("Fusion-784", "ECG-only"),
            ("ECG-only", "Tabular16")]


def arm_paths(cohort: str, sfx: str) -> dict:
    """Map (side, arm) -> prediction file path, per the project's conventions."""
    d784 = ROOT / f"outputs/{cohort}_external_fusion784{sfx}"
    d777 = ROOT / f"outputs/{cohort}_external_fusion777{sfx}"
    h784 = ROOT / f"outputs/{cohort}_external_fusion784_heedb{sfx}"
    h777 = ROOT / f"outputs/{cohort}_external_fusion777_heedb{sfx}"
    tab_m = ROOT / f"outputs/tripod_variants/external_tabular16/{cohort}{sfx}/preds.npy"
    tab_h = ROOT / (f"outputs/tripod_variants/external_tabular16_heedb/"
                    f"{cohort}{sfx}/preds.npy")
    return {
        ("MIMIC", "ECG-only"):   d784 / "prob_ecg_only.npy",
        ("MIMIC", "Tabular16"):  tab_m,
        ("MIMIC", "Fusion-784"): d784 / "prob_fusion784.npy",
        ("MIMIC", "Fusion-777"): d777 / "prob_fusion777.npy",
        ("HEEDB", "ECG-only"):   h784 / "prob_ecg_only.npy",
        ("HEEDB", "Tabular16"):  tab_h,
        ("HEEDB", "Fusion-784"): h784 / "prob_fusion784.npy",
        ("HEEDB", "Fusion-777"): h777 / "prob_fusion777.npy",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="heidelberg")
    ap.add_argument("--cohort_dir", type=Path,
                    default=ROOT / "data/heidelberg_external_eval_ecglevel")
    ap.add_argument("--suffix", default="_ecglevel")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_json", type=Path, default=None)
    args = ap.parse_args()

    meta = pd.read_csv(args.cohort_dir / "metadata.csv")
    y = np.load(args.cohort_dir / "test_labels/y.npy").astype(int).ravel()
    if len(meta) != len(y):
        raise ValueError(f"metadata {len(meta)} != labels {len(y)}")
    groups = meta["pid"].to_numpy()
    n_pt = meta["pid"].nunique()
    print(f"n={len(y):,}  patients={n_pt:,}  pos={int(y.sum()):,} "
          f"({100*y.mean():.2f}%)  ECGs/patient={len(y)/n_pt:.2f}")

    out = {"cohort": args.cohort, "n": int(len(y)), "n_patients": int(n_pt),
           "n_pos": int(y.sum()), "ecgs_per_patient": len(y) / n_pt,
           "n_boot": args.n_boot, "seed": args.seed, "arms": {}, "pairings": {}}

    paths = arm_paths(args.cohort, args.suffix)
    P = {}
    print("\n" + "=" * 92)
    print("PER-ARM AUROC — row-wise vs PATIENT-CLUSTERED bootstrap")
    print("=" * 92)
    print(f"  {'side':<7}{'arm':<12}{'AUROC':>8}{'row 95% CI':>19}"
          f"{'clustered 95% CI':>21}{'width ratio':>12}")
    for (side, arm), pth in paths.items():
        if not Path(pth).exists():
            print(f"  {side:<7}{arm:<12}  MISSING {pth}")
            continue
        p = np.load(pth).astype(float).ravel()
        if len(p) != len(y):
            print(f"  {side:<7}{arm:<12}  MISALIGNED ({len(p)} vs {len(y)})")
            continue
        P[(side, arm)] = p
        a = float(roc_auc_score(y, p))
        r = bootstrap_ci(y, p, n_boot=args.n_boot, seed=args.seed)[0]
        c = bootstrap_ci(y, p, n_boot=args.n_boot, seed=args.seed, groups=groups)[0]
        r = r[~np.isnan(r)]; c = c[~np.isnan(c)]
        rlo, rhi = np.percentile(r, [2.5, 97.5])
        clo, chi = np.percentile(c, [2.5, 97.5])
        ratio = (chi - clo) / (rhi - rlo)
        print(f"  {side:<7}{arm:<12}{a:>8.4f}   [{rlo:.4f},{rhi:.4f}]   "
              f"[{clo:.4f},{chi:.4f}] {ratio:>10.2f}x")
        out["arms"][f"{side}|{arm}"] = {
            "auroc": a, "ci_row": [float(rlo), float(rhi)],
            "ci_clustered": [float(clo), float(chi)],
            "ci_width_ratio": float(ratio)}

    print("\n" + "=" * 92)
    print("3-WAY PAIRINGS — paired bootstrap of dAUROC, clustered by patient")
    print("=" * 92)
    print(f"  {'side':<7}{'comparison':<26}{'dAUROC':>9}{'row p':>10}"
          f"{'clustered 95% CI':>24}{'clust p':>9}")
    for side in ("MIMIC", "HEEDB"):
        for a, b in PAIRINGS:
            if (side, a) not in P or (side, b) not in P:
                continue
            d, lo, hi, pv = paired_bootstrap_diff(
                y, P[(side, a)], P[(side, b)], n_boot=args.n_boot,
                seed=args.seed, groups=groups)
            _, _, _, rpv = paired_bootstrap_diff(
                y, P[(side, a)], P[(side, b)], n_boot=args.n_boot, seed=args.seed)
            print(f"  {side:<7}{a + ' - ' + b:<26}{d:>+9.4f}{rpv:>10.4f}   "
                  f"[{lo:+.4f},{hi:+.4f}] {pv:>8.4f}")
            out["pairings"][f"{side}|{a}-{b}"] = {
                "delta": d, "ci_clustered": [lo, hi], "p_clustered": pv,
                "p_row": rpv}

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out, indent=2))
        print(f"\nSaved -> {args.out_json}")


if __name__ == "__main__":
    main()
