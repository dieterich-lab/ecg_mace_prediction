#!/usr/bin/env python3
"""Build MIMIC tabular features (age, sex, 7 ICD comorbidities).

Matches metadata from squashfs — rows align 1:1 with extracted embeddings.
Output: <out_dir>/tabular_{split}.npy  — float32 (N, 9)

Features: age, sex_male, heart_failure, ckd, diabetes, hypertension, prior_mi, afib, stroke
"""

import argparse, os
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata_dir", required=True, help="Dir with {split}_metadata.csv")
    parser.add_argument("--patients_csv", default="/prj/acribis/ecg_mace_prediction/hosp/patients.csv.gz")
    parser.add_argument("--icd_csv", required=True, help="ICD features CSV (sample_id, split, flags)")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load MIMIC patients: subject_id → anchor_age, gender
    patients = pd.read_csv(args.patients_csv, usecols=["subject_id", "anchor_age", "gender"])
    patients["sex_male"] = (patients["gender"].str.upper() == "M").astype(np.float32)
    age_map = dict(zip(patients["subject_id"], patients["anchor_age"]))
    sex_map = dict(zip(patients["subject_id"], patients["sex_male"]))

    # Load ICD features
    icd_all = pd.read_csv(args.icd_csv)
    icd_flags = ["heart_failure", "ckd", "diabetes", "hypertension", "prior_mi", "afib", "stroke"]

    for split in args.splits:
        meta = pd.read_csv(os.path.join(args.metadata_dir, f"{split}_metadata.csv"))
        n = len(meta)

        # Age and sex from MIMIC patients table via subject_id
        ages = meta["subject_id"].map(age_map).fillna(60).values.astype(np.float32)
        ages_norm = (ages - 60) / 20
        sexes = meta["subject_id"].map(sex_map).fillna(0.5).values.astype(np.float32)

        # ICD features — align by sample_id
        icd_split = icd_all[icd_all["split"] == split].set_index("sample_id")
        icd_arr = np.zeros((n, len(icd_flags)), dtype=np.float32)
        for j, flag in enumerate(icd_flags):
            icd_arr[:, j] = meta["sample_id"].map(icd_split[flag]).fillna(0).values

        tab = np.column_stack([ages_norm, sexes] + [icd_arr[:, j] for j in range(len(icd_flags))])
        np.save(out_dir / f"tabular_{split}.npy", tab.astype(np.float32))

        means = tab.mean(axis=0)
        names = ["age", "sex_male"] + icd_flags
        print(f"  [{split}] tabular: {n:,} × {len(names)}  means: {dict(zip(names, means.round(3)))}")

    print("Done.")


if __name__ == "__main__":
    main()
