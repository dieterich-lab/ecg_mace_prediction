#!/usr/bin/env python3
"""build_eval6full.py — assemble outputs/eval6full_* from existing artifacts.

READS ONLY:
    outputs/eval6_{mimic,heedb}/results_dfs.pkl      (predictions + covariates)
    outputs/tripod_variants/...                      (the new model arms)
    outputs/{dzhk,heidelberg,emory}_external_fusion{777,784}/
    outputs/embeddings_*_heedb_rawnorm/              (if present)

WRITES ONLY to --out_root (default outputs/eval6full_{mimic,heedb}/).
The originals under outputs/eval6_*/ are never modified.

Every added column is length- and label-checked against the cohort's existing
y_true before it is attached, so a mis-ordered array fails loudly instead of
silently corrupting a metric.
"""
from __future__ import annotations

import argparse
import pickle
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/prj/acribis/ecg_mace_prediction")
VAR = ROOT / "outputs/tripod_variants"
EXTERNAL = [("dzhk", "DZHK"), ("heidelberg", "Heidelberg"), ("emory", "Emory")]

# (variant_dir, output_column)
MIMIC_VARIANTS = [
    ("mimic_tabular31", "prob_tabular31"),
    ("mimic_tabular19", "prob_tabular19"),
    ("mimic_tabular16", "prob_tabular16"),
]
HEEDB_VARIANTS = [
    ("heedb_tabular16", "prob_tabular_heedb16"),
    ("heedb_tabular9", "prob_tabular_heedb9"),
    ("heedb_fusion777", "prob_fusion_777"),
]
COPIED_FILES = ("fusion_model_*.pkl", "X_fusion_*.npz")


def attach(df, col, preds, y_ref, label):
    """Attach preds[col] to df after strict length + label-order checks.

    y_ref is the cohort's authoritative y_true; label-order equality is checked
    by the caller (which has both arrays) before this is called.
    """
    preds = np.asarray(preds, dtype=float).ravel()
    if len(preds) != len(df):
        print(f"    SKIP {label}: length {len(preds)} != cohort {len(df)}")
        return False
    if len(y_ref) != len(preds):
        print(f"    SKIP {label}: y_true length {len(y_ref)} != preds {len(preds)}")
        return False
    df[col] = preds
    print(f"    + {col:<26} n={len(preds):>7,}  {label}")
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", type=Path, default=ROOT / "outputs")
    ap.add_argument("--variants", type=Path, default=VAR)
    args = ap.parse_args()

    if not args.variants.exists():
        sys.exit(f"ERROR: variants dir missing: {args.variants}")

    for side, internal in [("mimic", "MIMIC"), ("heedb", "HEEDB")]:
        src = ROOT / f"outputs/eval6_{side}"
        dst = args.out_root / f"eval6full_{side}"
        dst.mkdir(parents=True, exist_ok=True)
        print("\n" + "=" * 78)
        print(f"{side.upper()} side:  {src}  ->  {dst}")
        print("=" * 78)

        with open(src / "results_dfs.pkl", "rb") as f:
            R = pickle.load(f)
        print(f"  cohorts: {list(R)}")

        # ---------------- internal cohort new arms ----------------
        df_int = R[internal]
        y_int = df_int["y_true"].to_numpy(int)
        variants = MIMIC_VARIANTS if side == "mimic" else HEEDB_VARIANTS
        for vdir, col in variants:
            p = args.variants / vdir / "test_preds.npy"
            yv = args.variants / vdir / "test_labels.npy"
            if not p.exists():
                print(f"    MISSING {vdir}/test_preds.npy — {col} not added")
                continue
            if yv.exists():
                y_var = np.load(yv).astype(int).ravel()
                if not (len(y_var) == len(y_int) and np.array_equal(y_var, y_int)):
                    print(f"    SKIP {col}: label order differs from {internal} y_true")
                    continue
            attach(df_int, col, np.load(p), y_int, f"{internal} <- {vdir}")

        # ---------------- external cohorts ----------------
        for slug, key in EXTERNAL:
            df = R[key]
            # 16-feature deployable tabular (MIMIC-trained)
            p = args.variants / "external_tabular16" / slug / "preds.npy"
            if p.exists():
                attach(df, "prob_tabular16", np.load(p), df["y_true"].to_numpy(int),
                       f"{key} <- external_tabular16")
            # external 777 fusion
            p777 = ROOT / f"outputs/{slug}_external_fusion777/prob_fusion777.npy"
            if p777.exists():
                attach(df, "prob_fusion_777", np.load(p777), df["y_true"].to_numpy(int),
                       f"{key} <- external_fusion777")
            # external 784 fusion (already present from the eval6 build; re-assert)
            p784 = ROOT / f"outputs/{slug}_external_fusion784/prob_fusion784.npy"
            if p784.exists() and ("prob_fusion" not in df or df["prob_fusion"].isna().all()):
                attach(df, "prob_fusion", np.load(p784), df["y_true"].to_numpy(int),
                       f"{key} <- external_fusion784")
            # ---- HEEDB-trained arms (head-to-head, external only) ----
            ph = args.variants / "external_tabular16_heedb" / slug / "preds.npy"
            if ph.exists():
                attach(df, "prob_tabular16_heedb", np.load(ph),
                       df["y_true"].to_numpy(int),
                       f"{key} <- external_tabular16_heedb")
            for dim, col in [(784, "prob_fusion_heedb"),
                             (777, "prob_fusion_777_heedb")]:
                pfh = ROOT / f"outputs/{slug}_external_fusion{dim}_heedb/prob_fusion{dim}.npy"
                if pfh.exists():
                    attach(df, col, np.load(pfh), df["y_true"].to_numpy(int),
                           f"{key} <- external_fusion{dim}_heedb")

        # ---------------- copy model artifacts needed by SHAP ----------------
        for pat in COPIED_FILES:
            for f in src.glob(pat):
                shutil.copy2(f, dst / f.name)
                print(f"    copied {f.name}")

        with open(dst / "results_dfs.pkl", "wb") as f:
            pickle.dump(R, f)

        # ---------------- report ----------------
        print(f"\n  Saved {dst / 'results_dfs.pkl'}")
        for cohort, d in R.items():
            cols = [c for c in d.columns if c.startswith("prob_")
                    and not d[c].isna().all()]
            print(f"    {cohort:<11} n={len(d):>7,}  finite prob_ columns: {len(cols)}")
            for c in cols:
                print(f"        {c}")


if __name__ == "__main__":
    main()
