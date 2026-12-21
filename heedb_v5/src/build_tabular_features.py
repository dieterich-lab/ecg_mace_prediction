#!/usr/bin/env python3
"""Build tabular features (age, sex, ICD comorbidity flags) for HEEDB MGH.

Matches the metadata CSVs produced by prep_heedb_fairseq.py, so feature rows
align 1:1 with the embeddings extracted by extract_embeddings.py.

Outputs per split:
  <out_dir>/tabular_{split}.npy  — float32 (N, 16)

Features (16 columns):
  age, sex_male, heart_failure, ckd, diabetes, hypertension, prior_mi, afib, stroke,
  hyperlipidemia, pad, valvular_heart_disease, congenital_heart_disease,
  abdominal_aortic_aneurysm, coronary_artery_disease, cancer

The 14 ICD flags mirror MIMIC's canonical definitions in
  mimic_iv/src/mace_prediction/extract_icd_features.py
so that HEEDB fusion is 768 + 16 = 784, head-to-head with MIMIC (784).

Usage:
  python heedb_v5/src/build_tabular_features.py \
    --data-dir  heedb_v5/data/heedb_fairseq \
    --cohort    heedb_v5/files/heedb_clean_cohort.csv \
    --out-dir   heedb_v5/outputs/fusion_v5_tab16 \
    --splits    train val test
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


HEEDB_ROOT = Path("/prj/acribis/heedb_v5.0/ECG")

# NOTE: keys must be identical and in the same order in both dicts.
ICD9_PATTERNS = {
    "heart_failure": ["428"],
    "ckd": ["585"],
    "diabetes": ["250"],
    "hypertension": ["401", "402", "403", "404", "405"],
    "prior_mi": ["410", "412"],
    "afib": ["4273"],
    "stroke": ["430", "431", "432", "433", "434", "435", "436", "437", "438"],
    "hyperlipidemia": ["272"],
    "pad": ["440", "443"],
    "valvular_heart_disease": ["394", "395", "396", "397", "398", "424"],
    "congenital_heart_disease": ["745", "746", "747"],
    "abdominal_aortic_aneurysm": ["441"],
    "coronary_artery_disease": ["410", "411", "412", "413", "414"],
    "cancer": [str(i) for i in range(140, 210)],
}

ICD10_PATTERNS = {
    "heart_failure": ["I50"],
    "ckd": ["N18"],
    "diabetes": ["E10", "E11", "E13"],
    "hypertension": ["I10", "I11", "I12", "I13", "I15"],
    "prior_mi": ["I21", "I22", "I252"],
    "afib": ["I48"],
    "stroke": ["I60", "I61", "I62", "I63", "I64", "I65", "I66", "I67", "I68", "I69"],
    "hyperlipidemia": ["E78"],
    "pad": ["I70", "I73"],
    "valvular_heart_disease": ["I05", "I06", "I07", "I08", "I34", "I35", "I36", "I37", "I38", "I39"],
    "congenital_heart_disease": ["Q20", "Q21", "Q22", "Q23", "Q24", "Q25", "Q26"],
    "abdominal_aortic_aneurysm": ["I71"],
    "coronary_artery_disease": ["I20", "I21", "I22", "I23", "I24", "I25"],
    "cancer": ["C"],
}

FEATURE_NAMES = ["age", "sex_male"] + list(ICD9_PATTERNS.keys())


def load_icd(site: str) -> pd.DataFrame:
    """Load ICD-9 and ICD-10 codes for a HEEDB site, return unified DataFrame with 'icd_code' and 'RECORDED_DT' columns."""
    dfs = []
    for ver, fname, code_col in [
        ("icd9",  "icd9_codes.csv",  "DIAGNOSIS_ICD9_CD"),
        ("icd10", "icd10_codes.csv", "DIAGNOSIS_ICD10_CD"),
    ]:
        p = HEEDB_ROOT / site / "ICD_codes" / fname
        if p.exists():
            df = pd.read_csv(p)
            df = df.rename(columns={code_col: "icd_code"})
            df["icd_version"] = ver
            df["RECORDED_DT"] = pd.to_datetime(df["RECORDED_DT"], errors="coerce")
            dfs.append(df[["BDSPPatientID", "icd_code", "icd_version", "RECORDED_DT"]])
    if not dfs:
        return pd.DataFrame(columns=["BDSPPatientID", "icd_code", "icd_version", "RECORDED_DT"])
    return pd.concat(dfs, ignore_index=True)


def build_comorbidity_flags(feats: pd.DataFrame, icd: pd.DataFrame) -> pd.DataFrame:
    """Add 0/1 comorbidity columns to feats based on ICD codes, PER ECG.

    flag = the earliest dated matching code falls on a calendar day strictly
    before this ECG's calendar day.  RECORDED_DT is date-only, so the strict day
    comparison excludes index-encounter codes (same rule as the HEEDB-EUH
    extractor).  Undated codes cannot be placed and are ignored.
    feats must have 'BDSPPatientID' and 'ECGAcquisitionTime' columns.

    FIXED 2026-11-18: the previous version filtered codes per ECG but then
    collapsed to a patient-level set (`isin(pids)`), so every ECG of a patient
    inherited codes recorded before that patient's LATEST ECG -- a temporal
    look-ahead affecting 25 % of ECGs (mimic_iv/src/mace_prediction/
    verify_heedb_flag_leakage.py).
    """
    ecg_day = pd.to_datetime(feats["ECGAcquisitionTime"], errors="coerce").dt.normalize()
    dated = icd[icd["RECORDED_DT"].notna()]
    # MGH codes are dotted ("427.31", "I25.2"): strip dots so 4-character patterns
    # match, as the MIMIC-IV / HEEDB-EUH / UKHD extractors do (FIXED 2026-11-18).
    code = dated["icd_code"].astype(str).str.replace(".", "", regex=False).str.upper().str.strip()

    for name in ICD9_PATTERNS:
        hit = (((dated["icd_version"] == "icd9") & code.str.startswith(tuple(ICD9_PATTERNS[name]))) |
               ((dated["icd_version"] == "icd10") & code.str.startswith(tuple(ICD10_PATTERNS[name]))))
        first = (dated.loc[hit].groupby("BDSPPatientID")["RECORDED_DT"].min()
                 .dt.normalize())
        first_day = feats["BDSPPatientID"].map(first)
        feats[name] = (first_day.notna() & ecg_day.notna() &
                       (first_day < ecg_day)).astype(int)
    return feats


def main():
    parser = argparse.ArgumentParser(description="Build tabular features for HEEDB cohort")
    parser.add_argument("--data-dir", required=True, help="fairseq data dir with {split}_metadata.csv")
    parser.add_argument("--cohort", required=True, help="heedb_clean_cohort.csv path")
    parser.add_argument("--site", default="I0001", help="HEEDB site (I0001=MGH, I0006=Emory)")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    # Load cohort (demographics) and ICD codes
    cohort = pd.read_csv(args.cohort)
    cohort_unique = cohort.drop_duplicates(subset=["BDSPPatientID", "ECGAcquisitionTime"])
    demo_map = {}
    for _, row in cohort_unique.iterrows():
        k = f"{row['BDSPPatientID']}|{row['ECGAcquisitionTime']}"
        demo_map[k] = (row["AgeAtAcquisition"], row["SexDSC"])

    icd = load_icd(args.site)

    for split in args.splits:
        meta = pd.read_csv(data_dir / f"{split}_metadata.csv")

        # Build key for lookup
        meta_key = meta["BDSPPatientID"].astype(str) + "|" + meta["ECGAcquisitionTime"].astype(str)

        # Look up age/sex from demo_map
        age_vals, sex_vals = [], []
        for k in meta_key:
            if k in demo_map:
                age_vals.append(demo_map[k][0])
                sex_vals.append(demo_map[k][1])
            else:
                age_vals.append(float("nan"))
                sex_vals.append("Unknown")

        feats = pd.DataFrame({
            "BDSPPatientID": meta["BDSPPatientID"],
            "ECGAcquisitionTime": meta["ECGAcquisitionTime"],
            "age": (np.array(age_vals, dtype=np.float64) / 365.25).astype(np.float32),
            "sex_male": (pd.Series(sex_vals).str.lower() == "male").astype(np.float32),
        })

        # Add comorbidities
        feats = build_comorbidity_flags(feats, icd)

        # Save numeric array
        tab = feats[FEATURE_NAMES].astype(np.float32)
        np.save(out_dir / f"tabular_{split}.npy", tab.values)

        print(f"  [{split}] Tabular: {len(tab):,} samples × {len(FEATURE_NAMES)} features")
        print(f"    Feature means: {dict(zip(FEATURE_NAMES, tab.mean(axis=0).round(3)))}")

    print("Done.")


if __name__ == "__main__":
    main()
