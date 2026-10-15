#!/usr/bin/env python3
"""extract_dzhk_fusion_features.py — DZHK clinical-only (784) fusion features.

Aligns the strict DZHK eval cohort (N=995) to the MIMIC-GPU4 eval6 784 feature
columns: anchor_age, sex (female=1) + 14 ICD comorbidity flags. Comorbidities are
mapped from the DZHK baseline questionnaire (basis_*) + prevalent_mi/stroke (NOT
ICD codes -> semantic caveat).

Only 10 of the 14 flags exist in the DZHK questionnaire. The remaining four
(valvular_heart_disease, congenital_heart_disease, abdominal_aortic_aneurysm,
cancer) are emitted as NaN so LightGBM treats them as MISSING rather than as
"absent" — this keeps the 784-column layout without fabricating negatives.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/prj/acribis/ecg_mace_prediction")
COHORT = Path("/beegfs/homes/shegde/dzhk_acribis/dzhk_mace_cohort_old.csv")

FLAG_COLS = [
    "heart_failure", "ckd", "diabetes", "hypertension", "prior_mi", "afib", "stroke",
    "hyperlipidemia", "pad", "valvular_heart_disease", "congenital_heart_disease",
    "abdominal_aortic_aneurysm", "coronary_artery_disease", "cancer",
]

# Flags derivable from the DZHK baseline questionnaire.
DZHK_AVAILABLE_FLAGS = [
    "heart_failure", "ckd", "diabetes", "hypertension", "prior_mi", "afib", "stroke",
    "hyperlipidemia", "pad", "coronary_artery_disease",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta_csv", type=Path,
                    default=ROOT / "data/dzhk_external_eval/metadata.csv")
    ap.add_argument("--cohort_csv", type=Path, default=COHORT)
    ap.add_argument("--out_dir", type=Path, default=ROOT / "outputs/dzhk_fusion_features")
    args = ap.parse_args()

    meta = pd.read_csv(args.meta_csv, usecols=["sample_id", "export_id",
                                               "studien_id", "zentrum_id", "baseline_date"])
    meta["baseline_date"] = pd.to_datetime(meta["baseline_date"], errors="coerce")
    for c in ["export_id", "studien_id", "zentrum_id"]:
        meta[c] = meta[c].astype(str).str.strip()
    print(f"DZHK eval ECGs: {len(meta):,}")

    co = pd.read_csv(args.cohort_csv, sep=";", low_memory=False,
                     usecols=["export", "StudienID", "ZentrumsID", "baseline_date",
                              "basis_geschlecht", "basis_gebdatum", "basis_diabetes",
                              "basis_hypertonie", "basis_insuffizienz", "basis_niereinsuf",
                              "basis_vorhof", "basis_dyslipi", "basis_pavk", "basis_khk",
                              "prevalent_mi", "prevalent_stroke"])
    co = co.rename(columns={"export": "export_id", "StudienID": "studien_id",
                            "ZentrumsID": "zentrum_id"})
    co["baseline_date"] = pd.to_datetime(co["baseline_date"], errors="coerce")
    for c in ["export_id", "studien_id", "zentrum_id"]:
        co[c] = co[c].astype(str).str.strip()
    co["basis_gebdatum"] = pd.to_datetime(co["basis_gebdatum"], errors="coerce")

    m = meta.merge(co, on=["export_id", "studien_id", "zentrum_id", "baseline_date"],
                   how="left")
    print(f"  join coverage: {100*m['basis_geschlecht'].notna().mean():.1f}%")

    # sex female=1 (matches MIMIC X convention)
    m["sex"] = (m["basis_geschlecht"].astype(str).str.lower().str.startswith("w")).astype(np.float32)
    m["anchor_age"] = ((m["baseline_date"] - m["basis_gebdatum"]).dt.days / 365.25).astype(np.float32)

    def _yes(s: pd.Series) -> pd.Series:
        return (s.astype(str).str.strip().str.lower() == "ja").astype(np.float32)

    m["heart_failure"] = _yes(m["basis_insuffizienz"])
    m["ckd"] = _yes(m["basis_niereinsuf"])
    m["diabetes"] = _yes(m["basis_diabetes"])
    m["hypertension"] = _yes(m["basis_hypertonie"])
    m["afib"] = _yes(m["basis_vorhof"])
    m["prior_mi"] = m["prevalent_mi"].fillna(False).astype(bool).astype(np.float32)
    m["stroke"] = m["prevalent_stroke"].fillna(False).astype(bool).astype(np.float32)
    # 3 additional flags available in the DZHK questionnaire
    m["hyperlipidemia"] = _yes(m["basis_dyslipi"])
    m["pad"] = _yes(m["basis_pavk"])
    m["coronary_artery_disease"] = _yes(m["basis_khk"])
    # 4 flags have no DZHK field -> NaN (missing), NOT 0 (absent)
    for _c in [c for c in FLAG_COLS if c not in DZHK_AVAILABLE_FLAGS]:
        m[_c] = np.nan

    out = m[["sample_id", "anchor_age", "sex"] + FLAG_COLS]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "dzhk_fusion_features.csv"
    out.to_csv(out_path, index=False)
    print(f"Saved -> {out_path} shape={out.shape}")
    for c in ["anchor_age", "sex"] + FLAG_COLS:
        v = out[c].mean()
        tag = "" if c in DZHK_AVAILABLE_FLAGS or c in ("anchor_age", "sex") else "  [NaN: not in DZHK]"
        print(f"  {c:26s}: mean={'nan' if pd.isna(v) else f'{v:.3f}'}{tag}")


if __name__ == "__main__":
    main()
