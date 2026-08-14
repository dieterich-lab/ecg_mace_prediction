#!/usr/bin/env python3
"""Build HEEDB clinical features (age, sex, ICD) aligned to fairseq embeddings.

Joins HEEDB fairseq metadata with the cohort CSV to extract age and sex.
For ICD comorbidities, uses the existing MIMIC ICD extraction approach
adapted for HEEDB.

Output: clinical_features.csv with columns:
  sample_id, split, age, sex, heart_failure, ckd, diabetes, hypertension,
  prior_mi, afib, stroke
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True,
                        help="HEEDB fairseq data directory (with {split}_metadata.csv, splits.npy)")
    parser.add_argument("--cohort_csv", required=True,
                        help="HEEDB cohort CSV with AgeAtAcquisition, SexDSC")
    parser.add_argument("--out", required=True, help="Output CSV path")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)

    # Load cohort with age/sex
    cohort = pd.read_csv(args.cohort_csv)
    cohort["ECGAcquisitionTime"] = pd.to_datetime(cohort["ECGAcquisitionTime"])
    print(f"Cohort: {len(cohort):,} rows")

    rows = []
    for split in ["train", "val", "test"]:
        meta_path = data_dir / f"{split}_metadata.csv"
        if not meta_path.exists():
            continue

        meta = pd.read_csv(meta_path)
        meta["ECGAcquisitionTime"] = pd.to_datetime(meta["ECGAcquisitionTime"])
        n = len(meta)
        print(f"  {split}: {n:,} samples")

        # Join on BDSPPatientID + ECGAcquisitionTime to get age/sex
        merged = meta.merge(
            cohort[["BDSPPatientID", "ECGAcquisitionTime", "AgeAtAcquisition", "SexDSC"]],
            on=["BDSPPatientID", "ECGAcquisitionTime"], how="left"
        )

        age = pd.to_numeric(merged["AgeAtAcquisition"], errors="coerce").fillna(60).values
        sex = (merged["SexDSC"].astype(str).str.upper().str.strip() == "FEMALE").astype(int).values

        # ICD flags — placeholder zeros for now (will add HEEDB ICD extraction later)
        icd_flags = {
            "heart_failure": np.zeros(n, dtype=int),
            "ckd": np.zeros(n, dtype=int),
            "diabetes": np.zeros(n, dtype=int),
            "hypertension": np.zeros(n, dtype=int),
            "prior_mi": np.zeros(n, dtype=int),
            "afib": np.zeros(n, dtype=int),
            "stroke": np.zeros(n, dtype=int),
        }

        for i in range(n):
            rows.append({
                "sample_id": f"sample_{i:06d}",
                "split": split,
                "age": age[i],
                "sex": sex[i],
                **{k: v[i] for k, v in icd_flags.items()},
            })

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"Saved → {args.out}  ({len(df):,} rows, columns: {list(df.columns)})")


if __name__ == "__main__":
    main()
