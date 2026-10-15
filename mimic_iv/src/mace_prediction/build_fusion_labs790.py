#!/usr/bin/env python3
"""build_fusion_labs790.py — MIMIC Fusion-790: ECG + age + sex + 6 routine labs + 14 ICD.

WHY THIS ARM EXISTS
-------------------
The poster's with-labs arm (`fusion_model_mimic_labs.pkl`, 792-dim, produced by
build_binary_results_dfs.py) includes `ntprobnp` and `troponin_t`. Both are
pathologically missing (94.1% / 90.7% on the test split) and, worse, troponin is
only drawn when ACS is suspected — so roughly half its SHAP contribution is *the
fact that a clinician ordered the test*, and the MACE endpoint includes AMI. It is
close to circular and cannot be defended.

The `fusion_v3_clean` run (799) did drop those two, but it also added three
admission-history features, and those do NOT exist in any external cohort:
`external_covariates.json` reports zero admission columns for DZHK, Emory and
Heidelberg, and every external run uses the same 16-feature tabular block
(age + sex + 14 ICD). Keeping them makes the headline number MIMIC-only and
unvalidatable. Their ablation value is also tiny (+0.0023 AUROC in the
tabular-only comparison).

This arm is therefore the with-labs model that can still be defended:

    768  ECG embeddings
      1  anchor_age
      1  sex
      6  creatinine, hemoglobin, wbc, potassium, glucose, sodium
     14  ICD flags
    ---
    790

Deliberately dropped, each for a stated reason:
  * ntprobnp, troponin_t  — 94/91% missing, troponin is a triage signal
  * n_admissions_12m / any_admission_12m / n_admissions_prior
                          — absent from all external cohorts; +0.0023 AUROC
  * all `*_missing` flags — LightGBM routes NaN natively; in the 799 model three
                            of the six had exactly zero gain and the largest had
                            0.09% of tabular gain

Everything else matches build_binary_results_dfs.py exactly — same embeddings,
same `build_feature_matrix`, same `train_lgbm` — so the resulting SHAP plot is
directly comparable with the poster's 784 and 792 panels.

Output (into --out_dir, default outputs/eval6full_mimic/)
    X_fusion_mimic_labs790_test.npz     X (test rows) + feature_names
    fusion_model_mimic_labs790.pkl      fitted LightGBM
    fusion_mimic_labs790_results.json   AUROC/AUPRC + feature-set audit

Usage
-----
    python mimic_iv/src/mace_prediction/build_fusion_labs790.py

Then, for the poster figure:
    python mimic_iv/src/mace_prediction/plot_poster_shap.py --cohorts mimic_labs790
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path("/prj/acribis/ecg_mace_prediction")
sys.path.insert(0, str(ROOT / "mimic_iv/src/mace_prediction"))

from train_xgboost_multimodal import (                            # noqa: E402
    build_feature_matrix, load_metadata, load_patients, ICD_COLS)
from build_binary_results_dfs import train_lgbm                   # noqa: E402

EXCLUDE_LABS = {"ntprobnp", "troponin_t"}
RETAINED_LABS = ["creatinine", "hemoglobin", "wbc",
                 "potassium", "glucose", "sodium"]


@contextmanager
def maybe_mount(sqsh: Path | None, mount: Path | None):
    if mount is not None:
        yield mount
        return
    if sqsh is None:
        raise ValueError("Provide either --sqsh or --sqsh_mount.")
    if not shutil.which("squashfuse"):
        raise RuntimeError("squashfuse not found; install it or pass --sqsh_mount.")
    mp = Path(tempfile.mkdtemp(prefix="sqsh_labs790_"))
    subprocess.run(["squashfuse", str(sqsh), str(mp)], check=True)
    try:
        yield mp
    finally:
        subprocess.run(["fusermount", "-u", str(mp)], check=False)
        shutil.rmtree(mp, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sqsh", type=Path,
                    default=ROOT / "archives/allcause_horizon_365d_data.sqsh")
    ap.add_argument("--sqsh_mount", type=Path, default=None)
    ap.add_argument("--out_dir", type=Path, default=ROOT / "outputs/eval6full_mimic")
    args = ap.parse_args()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- inputs
    emb_dir = ROOT / "data/mimic_gpu4_embeddings"
    emb = np.load(emb_dir / "embeddings.npy")
    splits = np.load(emb_dir / "splits.npy", allow_pickle=True)
    y_all = np.load(emb_dir / "labels.npy").astype(int)
    print(f"embeddings {emb.shape}  splits {np.bincount(pd.factorize(splits)[0])}")

    with maybe_mount(args.sqsh, args.sqsh_mount) as sqsh_root:
        metadata = load_metadata(sqsh_root, ["train", "val", "test"])
    patients = load_patients(ROOT / "hosp/patients.csv.gz")
    lab = pd.read_csv(ROOT / "data/mimic_mace_prepared_allcause/h365/"
                             "xgb_multimodal_365d/lab_features.csv")
    icd = pd.read_csv(ROOT / "outputs/xgb_multimodal_365d/icd_features.csv",
                      dtype={c: "int8" for c in ICD_COLS if c != "sample_id"})

    # ------------------------------------------------- feature matrix (790)
    # admission_features=None  -> the three admission-history columns never appear
    # exclude_lab_cols         -> ntprobnp / troponin_t dropped
    tab = build_feature_matrix(emb, splits, metadata, patients, lab, icd,
                               None, exclude_lab_cols=EXCLUDE_LABS)
    # LightGBM handles NaN natively; the explicit indicators were inert.
    tab = tab.drop(columns=[c for c in tab.columns if c.endswith("_missing")])

    cols = [c for c in tab.columns if c != "split"]
    X = np.concatenate([emb, tab[cols].values.astype(np.float32)], axis=1)
    names = [f"emb_{i}" for i in range(emb.shape[1])] + cols

    assert X.shape[1] == 790, f"expected 790 features, built {X.shape[1]}"
    assert len(names) == X.shape[1]
    assert not any(c.endswith("_missing") for c in cols), "missing flags leaked in"
    assert not any(c.startswith("n_admissions") or c == "any_admission_12m"
                   for c in cols), "admission features leaked in"
    assert not ({"ntprobnp", "troponin_t"} & set(cols)), "excluded lab leaked in"
    print(f"\nfeature set ({X.shape[1]}):")
    print(f"   768  ECG embeddings")
    for c in cols:
        print(f"     1  {c}")

    tr, va, te = splits == "train", splits == "val", splits == "test"
    print(f"\ntrain {tr.sum():,}  val {va.sum():,}  test {te.sum():,}")

    # ------------------------------------------------------------- training
    model = train_lgbm(X[tr], y_all[tr], X[va], y_all[va])
    p_te = model.predict_proba(X[te])[:, 1]
    auroc = roc_auc_score(y_all[te], p_te)
    auprc = average_precision_score(y_all[te], p_te)
    prev = float(y_all[te].mean())
    print(f"\nMIMIC internal test:  n={int(te.sum()):,}  prevalence={100*prev:.2f}%")
    print(f"  AUROC = {auroc:.4f}    AUPRC = {auprc:.4f}    "
          f"lift = {auprc/prev:.2f}x    gain = {(auprc-prev)/(1-prev):.3f}")

    # --------------------------------------------------------------- write
    np.savez_compressed(out / "X_fusion_mimic_labs790_test.npz",
                        X=X[te], feature_names=names)
    joblib.dump(model, out / "fusion_model_mimic_labs790.pkl")
    (out / "fusion_mimic_labs790_results.json").write_text(json.dumps({
        "arm": "Fusion 790 (ECG + age + sex + 6 routine labs + 14 ICD)",
        "n_features": int(X.shape[1]),
        "n_ecg_cols": int(emb.shape[1]),
        "n_tab_cols": len(cols),
        "tabular_columns": cols,
        "excluded_labs": sorted(EXCLUDE_LABS),
        "admission_features_used": [],
        "missing_indicators_used": [],
        "n_test": int(te.sum()),
        "prevalence": prev,
        "auroc": round(float(auroc), 4),
        "auprc": round(float(auprc), 4),
    }, indent=2))
    print(f"\nwrote -> {out}/X_fusion_mimic_labs790_test.npz")
    print(f"wrote -> {out}/fusion_model_mimic_labs790.pkl")


if __name__ == "__main__":
    main()
