#!/usr/bin/env python3
"""Build admission-level MACE cohort with all-cause mortality, excluding admissions
whose primary diagnosis is a specific competing / terminal risk.

Extends build_cohort_allcause.py with a targeted exclusion filter applied before
aggregation:
  ICD-10: C77-C80 (Metastatic Cancer), A41/R652 (Severe Sepsis/Shock),
          S06/S22/S26/S27/S36/S37 (Major Trauma), N186 (ESRD),
          K703/K704/K74 (End-stage Liver Disease), Z515 (Palliative Care)
  ICD-9:  196-199 (Metastatic Cancer), 99592 (Severe Sepsis),
          850-854/860-868 (Major Trauma), 5856 (ESRD), 571 (Cirrhosis),
          V667 (Palliative Care)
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

    icd10_stroke = (df["icd_version"] == 10) & df["icd_code"].str.startswith(
        ("I60", "I61", "I62", "I63", "I64")
    )
    icd9_stroke_basic = (df["icd_version"] == 9) & df["icd_code"].str.startswith(
        ("430", "431", "436")
    )
    icd9_stroke_complex = (
        (df["icd_version"] == 9)
        & df["icd_code"].str.startswith(("433", "434"))
        & df["icd_code"].str.endswith("1")
        & (df["icd_code"].str.len() == 5)
    )
    df["is_stroke"] = icd10_stroke | icd9_stroke_basic | icd9_stroke_complex

    # All-cause in-hospital death component.
    df["is_allcause_death"] = df["is_dead"]

    # ==========================================
    # BULLETPROOF EXCLUSION FILTER: Remove Competing Risks
    # ==========================================
    print("Applying a specific competing risk exclusion filter...")

    # ICD-10 Codes to Exclude
    # C77-C80: Metastatic cancer
    # A41/R65.2: Severe Sepsis / Septic Shock
    # S06: Intracranial injury (major head trauma)
    # S22/S26/S27: Major chest trauma (ribs, heart, lung)
    # S36/S37: Major abdominal trauma
    # N18.6: End-stage renal disease (ESRD)
    # K70.3, K70.4, K74: End-stage liver disease / Cirrhosis
    # Z51.5: Palliative / Hospice care encounter
    icd10_exclude_prefixes = (
        "C77", "C78", "C79", "C80",
        "A41", "R652",
        "S06", "S22", "S26", "S27", "S36", "S37",
        "N186",
        "K703", "K704", "K74",
        "Z515",
    )

    # ICD-9 Codes to Exclude
    # 196-199: Metastatic cancer
    # 995.92: Severe Sepsis
    # 850-854: Intracranial injury (major head trauma)
    # 860-868: Major chest/abdominal trauma
    # 585.6: End-stage renal disease (ESRD)
    # 571: Chronic liver disease and cirrhosis
    # V66.7: Palliative care encounter
    icd9_exclude_prefixes = (
        "196", "197", "198", "199",
        "99592",
        "850", "851", "852", "853", "854",
        "860", "861", "862", "863", "864", "865", "866", "867", "868",
        "5856",
        "571",
        "V667",
    )

    # Identify admissions where the PRIMARY diagnosis (seq_num == 1) matches
    # any of the exclusion criteria. Parentheses ensure correct precedence.
    icd10_exclude = (df["icd_version"] == 10) & df["icd_code"].str.startswith(icd10_exclude_prefixes)
    icd9_exclude = (df["icd_version"] == 9) & df["icd_code"].str.startswith(icd9_exclude_prefixes)
    exclude_mask = (df["seq_num"] == 1) & (icd10_exclude | icd9_exclude)

    bad_admissions = df[exclude_mask]["hadm_id"].unique()
    original_admissions_count = df["hadm_id"].nunique()
    df = df[~df["hadm_id"].isin(bad_admissions)]
    final_admissions_count = df["hadm_id"].nunique()

    print(f"Excluded {len(bad_admissions)} of {original_admissions_count} admissions due to specific competing risks.")
    print(f"Remaining admissions for cohort creation: {final_admissions_count}")

    print("Aggregating to admission level...")
    admission_labels = df.groupby(["subject_id", "hadm_id"]).agg(
        admittime=("admittime", "first"),
        dischtime=("dischtime", "first"),
        deathtime=("deathtime", "first"),
        has_ami=("is_ami", "max"),
        has_stroke=("is_stroke", "max"),
        has_allcause_death=("is_allcause_death", "max"),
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

    print(f"Total admissions after exclusion: {len(admission_labels)}")
    print(f"Total MACE events found: {int(admission_labels['mace_label'].sum())}")
    print("\nBreakdown of MACE types:")
    print(admission_labels[admission_labels["mace_label"] == 1]["mace_type"].value_counts())

    out_dir = os.path.dirname(output_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    admission_labels.to_csv(output_csv, index=False)
    print(f"\nSaved filtered all-cause cohort to {output_csv}")

    return admission_labels


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build filtered all-cause MACE cohort (excludes terminal non-cardiac admissions)"
    )
    parser.add_argument("--icds", type=str, default="hosp/diagnoses_icd.csv")
    parser.add_argument("--admissions", type=str, default="hosp/admissions.csv")
    parser.add_argument(
        "--output_csv",
        type=str,
        default="mimic_iv/files/mimic_mace_cohort_allcause_filtered.csv",
    )
    args = parser.parse_args()

    build_mace_cohort(
        admissions_path=args.admissions,
        diagnoses_icd_path=args.icds,
        d_icd_diagnoses_path="",
        output_csv=args.output_csv,
    )


if __name__ == "__main__":
    main()
