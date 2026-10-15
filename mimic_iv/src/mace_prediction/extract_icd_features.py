#!/usr/bin/env python3
"""Extract binary comorbidity flags from MIMIC-IV diagnoses_icd for each ECG.

For each ECG we look at ALL hospital admissions for the same patient that were
DISCHARGED strictly before the ECG time.  This prevents temporal leakage: only
conditions that were documented in a completed admission are used.

Comorbidities extracted
-----------------------
  heart_failure   ICD-9: 428.*         ICD-10: I50.*
  ckd             ICD-9: 585.*         ICD-10: N18.*
  diabetes        ICD-9: 250.*         ICD-10: E10.*, E11.*, E13.*
  hypertension    ICD-9: 401.*-405.*   ICD-10: I10.*, I11.*, I12.*, I13.*, I15.*
  prior_mi        ICD-9: 410.*, 412.*  ICD-10: I21.*, I22.*, I25.1*
  afib            ICD-9: 427.3*        ICD-10: I48.*
  stroke          ICD-9: 430.*-438.*   ICD-10: I60.*-I69.*
  hyperlipidemia  ICD-9: 272.*         ICD-10: E78.*
  pad             ICD-9: 440.*, 443.*  ICD-10: I70.*, I73.*
  valvular_heart_disease   ICD-9: 394-398.*, 424.*   ICD-10: I05-I08, I34-I39
  congenital_heart_disease ICD-9: 745-747.*          ICD-10: Q20-Q26
  abdominal_aortic_aneurysm ICD-9: 441.*             ICD-10: I71.*
  coronary_artery_disease  ICD-9: 410-414.*          ICD-10: I20-I25.*
  cancer                   ICD-9: 140-209.*          ICD-10: C.*

All flags are binary (0/1).  Patients with no prior admission get all zeros.

Output
------
  <out_dir>/icd_features.csv
    Columns: sample_id, split, heart_failure, ckd, diabetes, hypertension,
             prior_mi, afib, stroke, hyperlipidemia, pad

Usage
-----
python mimic_iv/src/extract_icd_features.py \\
    --diagnoses_csv  hosp/diagnoses_icd.csv \\
    --admissions_csv hosp/admissions.csv \\
    --sqsh           archives/allcause_horizon_365d_data.sqsh \\
    --out_dir        outputs/xgb_multimodal_365d
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# ICD prefix patterns  (matched with str.startswith)
# ---------------------------------------------------------------------------

ICD9_PATTERNS: dict[str, list[str]] = {
    "heart_failure": ["428"],
    "ckd":           ["585"],
    "diabetes":      ["250"],
    "hypertension":  ["401", "402", "403", "404", "405"],
    "prior_mi":      ["410", "412"],
    "afib":          ["4273"],
    "stroke":        ["430", "431", "432", "433", "434", "435", "436", "437", "438"],
    "hyperlipidemia": ["272"],
    "pad":           ["440", "443"],
    "valvular_heart_disease": ["394", "395", "396", "397", "398", "424"],
    "congenital_heart_disease": ["745", "746", "747"],
    "abdominal_aortic_aneurysm": ["441"],
    "coronary_artery_disease": ["410", "411", "412", "413", "414"],
    "cancer": [str(i) for i in range(140, 210)],
}

ICD10_PATTERNS: dict[str, list[str]] = {
    "heart_failure": ["I50"],
    "ckd":           ["N18"],
    "diabetes":      ["E10", "E11", "E13"],
    "hypertension":  ["I10", "I11", "I12", "I13", "I15"],
    "prior_mi":      ["I21", "I22", "I251"],
    "afib":          ["I48"],
    "stroke":        ["I60", "I61", "I62", "I63", "I64", "I65", "I66", "I67", "I68", "I69"],
    "hyperlipidemia": ["E78"],
    "pad":           ["I70", "I73"],
    "valvular_heart_disease": ["I05", "I06", "I07", "I08", "I34", "I35",
                               "I36", "I37", "I38", "I39"],
    "congenital_heart_disease": ["Q20", "Q21", "Q22", "Q23", "Q24", "Q25", "Q26"],
    "abdominal_aortic_aneurysm": ["I71"],
    "coronary_artery_disease": ["I20", "I21", "I22", "I23", "I24", "I25"],
    "cancer": ["C"],
}

COMORBIDITIES = list(ICD9_PATTERNS.keys())


# ---------------------------------------------------------------------------
# SquashFS helpers
# ---------------------------------------------------------------------------

@contextmanager
def maybe_mount_sqsh(sqsh: Path | None, sqsh_mount: Path | None):
    if sqsh_mount is not None:
        yield sqsh_mount
        return
    if sqsh is None:
        raise ValueError("Provide either --sqsh or --sqsh_mount.")
    if not shutil.which("squashfuse"):
        raise RuntimeError("squashfuse not found. Install it or pass --sqsh_mount.")
    mount_point = Path(tempfile.mkdtemp(prefix="sqsh_mount_"))
    subprocess.run(["squashfuse", str(sqsh), str(mount_point)], check=True)
    try:
        yield mount_point
    finally:
        subprocess.run(["fusermount", "-u", str(mount_point)], check=False)
        try:
            mount_point.rmdir()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Metadata loading
# ---------------------------------------------------------------------------

def load_all_metadata(sqsh_root: Path, splits: list[str]) -> pd.DataFrame:
    dfs = []
    for split in splits:
        path = sqsh_root / f"{split}_metadata.csv"
        if not path.exists():
            raise FileNotFoundError(f"Metadata not found: {path}")
        df = pd.read_csv(path, usecols=["sample_id", "subject_id", "ecg_time"])
        df["split"] = split
        dfs.append(df)
    meta = pd.concat(dfs, ignore_index=True)
    meta["ecg_time"] = pd.to_datetime(meta["ecg_time"])
    return meta


# ---------------------------------------------------------------------------
# ICD flag computation
# ---------------------------------------------------------------------------

def icd_code_matches(codes: pd.Series, patterns: list[str]) -> pd.Series:
    """Return True where any code starts with any pattern (vectorised)."""
    # Build one regex: ^(P1|P2|...) — fast pandas str.match
    regex = "^(" + "|".join(patterns) + ")"
    return codes.str.match(regex, na=False)


def build_comorbidity_flags(
    diagnoses: pd.DataFrame,
    admissions: pd.DataFrame,
    meta: pd.DataFrame,
) -> pd.DataFrame:
    """Return a DataFrame with one row per ECG and one binary column per comorbidity.

    Temporal leakage prevention: only use diagnoses from admissions where
    dischtime < ecg_time for the same patient.
    """
    # Attach discharge time to each diagnosis
    diag_with_disch = diagnoses.merge(
        admissions[["hadm_id", "dischtime"]], on="hadm_id", how="left"
    )
    diag_with_disch["dischtime"] = pd.to_datetime(diag_with_disch["dischtime"])

    # Pre-compute per-code flags (avoid repeating for every ECG)
    # Normalise ICD codes: strip dots and upper-case
    diag_with_disch["icd_clean"] = (
        diag_with_disch["icd_code"].str.replace(".", "", regex=False).str.upper()
    )

    flag_cols: dict[str, pd.Series] = {}
    for comorb in COMORBIDITIES:
        p9  = ICD9_PATTERNS[comorb]
        p10 = ICD10_PATTERNS[comorb]
        is_icd9  = diag_with_disch["icd_version"] == 9
        is_icd10 = diag_with_disch["icd_version"] == 10
        flag_cols[comorb] = (
            (is_icd9  & icd_code_matches(diag_with_disch["icd_clean"], p9)) |
            (is_icd10 & icd_code_matches(diag_with_disch["icd_clean"], p10))
        )

    flags_df = diag_with_disch[["subject_id", "dischtime"]].copy()
    for comorb, flag in flag_cols.items():
        flags_df[comorb] = flag.astype(np.int8)

    # Keep only rows where at least one flag is set (speeds up the join)
    any_flag = flags_df[COMORBIDITIES].any(axis=1)
    flags_df = flags_df[any_flag].copy()

    # For each ECG: join on subject_id, filter to dischtime < ecg_time,
    # then OR across all prior admissions
    print("  Joining diagnoses to ECG metadata …")
    merged = meta[["sample_id", "subject_id", "ecg_time", "split"]].merge(
        flags_df, on="subject_id", how="left"
    )
    # Temporal filter: only admissions discharged strictly before this ECG
    merged = merged[
        merged["dischtime"].isna() | (merged["dischtime"] < merged["ecg_time"])
    ]

    # Aggregate: max over all prior admissions (= OR of binary flags)
    agg = (
        merged.groupby(["sample_id", "split"])[COMORBIDITIES]
        .max()
        .reset_index()
    )

    # Left-join back to meta to preserve rows with no prior admissions (all zeros)
    result = meta[["sample_id", "split"]].merge(agg, on=["sample_id", "split"], how="left")
    for comorb in COMORBIDITIES:
        result[comorb] = result[comorb].fillna(0).astype(np.int8)

    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract binary comorbidity flags from MIMIC-IV diagnoses_icd"
    )
    parser.add_argument(
        "--diagnoses_csv",
        type=Path,
        default=Path("hosp/diagnoses_icd.csv"),
        help="Path to MIMIC-IV diagnoses_icd.csv",
    )
    parser.add_argument(
        "--admissions_csv",
        type=Path,
        default=Path("hosp/admissions.csv"),
        help="Path to MIMIC-IV admissions.csv",
    )
    parser.add_argument("--sqsh", type=Path, default=None)
    parser.add_argument("--sqsh_mount", type=Path, default=None)
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=Path("outputs/xgb_multimodal_365d"),
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Metadata
    print("Loading ECG metadata …")
    with maybe_mount_sqsh(args.sqsh, args.sqsh_mount) as sqsh_root:
        meta = load_all_metadata(sqsh_root, args.splits)
    print(f"  ECG records   : {len(meta):,}")
    print(f"  Unique subjects: {meta['subject_id'].nunique():,}")

    # 2. Diagnoses + admissions
    print("Loading diagnoses_icd …")
    diagnoses = pd.read_csv(
        args.diagnoses_csv,
        usecols=["subject_id", "hadm_id", "icd_code", "icd_version"],
        dtype={"subject_id": "int32", "hadm_id": "int32",
               "icd_code": "str", "icd_version": "int8"},
    )
    # Filter to subjects in our cohort early
    target_subjects = set(meta["subject_id"].unique())
    diagnoses = diagnoses[diagnoses["subject_id"].isin(target_subjects)]
    print(f"  Diagnoses rows (cohort): {len(diagnoses):,}")

    print("Loading admissions …")
    admissions = pd.read_csv(
        args.admissions_csv,
        usecols=["hadm_id", "dischtime"],
        dtype={"hadm_id": "int32"},
    )
    print(f"  Admissions rows: {len(admissions):,}")

    # 3. Build flags
    print("Building comorbidity flags (with temporal leakage prevention) …")
    result = build_comorbidity_flags(diagnoses, admissions, meta)

    # 4. Report
    out_path = args.out_dir / "icd_features.csv"
    result.to_csv(out_path, index=False)
    print(f"\nSaved to {out_path}  (shape: {result.shape})")
    print("\nPrevalence per comorbidity:")
    for comorb in COMORBIDITIES:
        pct = 100 * result[comorb].mean()
        print(f"  {comorb:15s}: {pct:.1f}%")


if __name__ == "__main__":
    main()
