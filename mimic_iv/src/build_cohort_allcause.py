#!/usr/bin/env python3
"""Build admission-level MACE cohort where death component is all-cause mortality.

This script mirrors the existing cohort construction logic, but replaces CV-only death
with all-cause in-hospital death as a MACE component.
"""

import argparse
import os

import pandas as pd


def build_mace_cohort(
    admissions_path: str,
    diagnoses_icd_path: str,
    d_icd_diagnoses_path: str,
    output_csv: str,
) -> pd.DataFrame:
    """Build admission-level all-cause MACE cohort.

    The d_icd_diagnoses_path argument is accepted for API compatibility with
    other cohort builders, but not required by this implementation.
    """
    _ = d_icd_diagnoses_path

    print("Loading datasets...")
    diag_df = pd.read_csv(diagnoses_icd_path)
    adm_df = pd.read_csv(
        admissions_path,
        usecols=["subject_id", "hadm_id", "admittime", "dischtime", "deathtime"],
    )

    diag_df["icd_code"] = diag_df["icd_code"].astype(str).str.upper()
    adm_df["admittime"] = pd.to_datetime(adm_df["admittime"])
    adm_df["dischtime"] = pd.to_datetime(adm_df["dischtime"])
    adm_df["deathtime"] = pd.to_datetime(adm_df["deathtime"])
    adm_df["is_dead"] = adm_df["deathtime"].notna()

    df = pd.merge(diag_df, adm_df, on=["subject_id", "hadm_id"], how="inner")

    icd10_ami = (df["icd_version"] == 10) & df["icd_code"].str.startswith(("I21", "I22"))
    icd9_ami = (df["icd_version"] == 9) & df["icd_code"].str.startswith("410")
    df["is_ami"] = icd10_ami | icd9_ami

    icd10_stroke = (df["icd_version"] == 10) & df["icd_code"].str.startswith(("I60", "I61", "I62", "I63", "I64"))
    icd9_stroke_basic = (df["icd_version"] == 9) & df["icd_code"].str.startswith(("430", "431", "436"))
    icd9_stroke_complex = (
        (df["icd_version"] == 9)
        & df["icd_code"].str.startswith(("433", "434"))
        & df["icd_code"].str.endswith("1")
        & (df["icd_code"].str.len() == 5)
    )
    df["is_stroke"] = icd10_stroke | icd9_stroke_basic | icd9_stroke_complex

    # All-cause in-hospital death component.
    df["is_allcause_death"] = df["is_dead"]

    print("Aggregating to admission level...")
    # admission_labels = df.groupby(
    #     ["subject_id", "hadm_id", "admittime", "dischtime", "deathtime"],
    #     dropna=False,
    # ).agg(
    #     has_ami=("is_ami", "max"),
    #     has_stroke=("is_stroke", "max"),
    #     has_allcause_death=("is_allcause_death", "max"),
    # ).reset_index()

    admission_labels = df.groupby(['subject_id', 'hadm_id']).agg(
        # Timestamps (Take the first one since they are uniform per admission)
        admittime=('admittime', 'first'),
        dischtime=('dischtime', 'first'),
        deathtime=('deathtime', 'first'),
        
        # Boolean Flags (Take the max/True if any row is True)
        has_ami=('is_ami', 'max'),
        has_stroke=('is_stroke', 'max'),
        has_allcause_death=('is_allcause_death', 'max')
    ).reset_index()

    admission_labels["mace_label"] = (
        admission_labels["has_ami"]
        | admission_labels["has_stroke"]
        | admission_labels["has_allcause_death"]
    ).astype(int)

    admission_labels["mace_type"] = "None"
    has_any = admission_labels["mace_label"] == 1
    admission_labels.loc[has_any, "mace_type"] = admission_labels.loc[has_any].apply(
        lambda row: "|".join(
            [
                name
                for cond, name in (
                    (row["has_allcause_death"], "AllCause_Death"),
                    (row["has_ami"], "AMI"),
                    (row["has_stroke"], "Stroke"),
                )
                if cond
            ]
        ),
        axis=1,
    )

    print(f"Total Admissions processed: {len(admission_labels)}")
    print(f"Total MACE events found: {int(admission_labels['mace_label'].sum())}")
    print("\nBreakdown of MACE types:")
    print(admission_labels[admission_labels["mace_label"] == 1]["mace_type"].value_counts())

    out_dir = os.path.dirname(output_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    admission_labels.to_csv(output_csv, index=False)
    print(f"\nSaved all-cause cohort to {output_csv}")

    return admission_labels


def extract_mace_labels_allcause(icds: str, admissions: str, output_csv: str) -> None:
    """Backward-compatible wrapper for older call sites."""
    build_mace_cohort(
        admissions_path=admissions,
        diagnoses_icd_path=icds,
        d_icd_diagnoses_path="",
        output_csv=output_csv,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build all-cause MACE cohort labels from MIMIC tables")
    parser.add_argument("--icds", type=str, default="hosp/diagnoses_icd.csv", help="Path to diagnoses_icd.csv")
    parser.add_argument("--admissions", type=str, default="hosp/admissions.csv", help="Path to admissions.csv")
    parser.add_argument(
        "--output_csv",
        type=str,
        default="mimic_iv/files/mimic_mace_cohort_allcause.csv",
        help="Output CSV path for generated all-cause cohort labels",
    )
    args = parser.parse_args()

    extract_mace_labels_allcause(args.icds, args.admissions, args.output_csv)


if __name__ == "__main__":
    main()
