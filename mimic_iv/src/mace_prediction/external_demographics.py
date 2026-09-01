#!/usr/bin/env python3
"""external_demographics.py — attach demographics (age, sex_binary) to the three
external cohorts (DZHK, Heidelberg, Emory) so subgroup fairness analysis can be
computed for them too.

Convention (consistent with MIMIC-side results_dfs):
  age        : float years
  sex_binary : int 1 = Male, 0 = Female

Each function returns (age, sex_binary, n_missing) aligned 1:1 with the cohort's
eval logits (outputs/eval_*_gpu4 targets_test.npy order, i.e. the test_metadata.csv
row order).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path("/prj/acribis/ecg_mace_prediction")


def _to_years(days: pd.Series) -> pd.Series:
    return pd.to_numeric(days, errors="coerce") / 365.25


def emory_demographics() -> tuple[np.ndarray, np.ndarray, int]:
    """Emory: row-aligned with the raw eval metadata. The raw prep (--no-zscore,
    --test-only) had 0 failures, so sample_id == cohort CSV row index (same order).
    AgeAtAcquisition is in days (MIMIC-IV style); SexDSC is MALE/FEMALE."""
    cohort = pd.read_csv(
        ROOT / "heedb_v5" / "files" / "heedb_emory_cohort.csv",
        usecols=["AgeAtAcquisition", "SexDSC"],
    )
    meta = pd.read_csv(
        ROOT / "data" / "emory_external_eval_raw" / "test_metadata.csv",
        usecols=["sample_id"],
    )
    # sample_id is 'sample_000000' -> integer row index; cohort CSV is in the same order
    idx = meta["sample_id"].str.extract(r"(\d+)$", expand=False).astype(int).to_numpy()
    cohort_idx = cohort.iloc[idx]
    age = _to_years(cohort_idx["AgeAtAcquisition"]).to_numpy(dtype=np.float64)
    sex = (cohort_idx["SexDSC"].astype(str).str.upper().str.startswith("M")
           .fillna(False).to_numpy(dtype=np.int8))
    n_missing = int(np.isnan(age).sum())
    return age, sex, n_missing


def dzhk_demographics() -> tuple[np.ndarray, np.ndarray, int]:
    """DZHK (strict eval used dzhk_mace_cohort_old.csv): join on
    (export_id, studien_id, zentrum_id, baseline_date). Sex = basis_geschlecht
    (maennlich/weiblich), age = baseline_date - basis_gebdatum."""
    cohort = pd.read_csv(
        "/beegfs/homes/shegde/dzhk_acribis/dzhk_mace_cohort_old.csv", sep=";",
        usecols=["export", "StudienID", "ZentrumsID", "baseline_date",
                 "basis_geschlecht", "basis_gebdatum"],
    ).rename(columns={"export": "export_id", "StudienID": "studien_id", "ZentrumsID": "zentrum_id"})
    meta = pd.read_csv(
        ROOT / "data" / "dzhk_external_eval" / "metadata.csv",
        usecols=["export_id", "studien_id", "zentrum_id", "baseline_date"],
    )
    # Normalise the join key to a canonical date string
    for df in (meta, cohort):
        df["baseline_date"] = pd.to_datetime(df["baseline_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    m = meta.merge(cohort, on=["export_id", "studien_id", "zentrum_id", "baseline_date"], how="left")
    sex = m["basis_geschlecht"].astype(str).str.lower().str.startswith("m").astype("Int64")
    bd = pd.to_datetime(m["basis_gebdatum"], errors="coerce")
    base = pd.to_datetime(m["baseline_date"], errors="coerce")
    age = (base - bd).dt.days / 365.25
    n_missing = int(age.isna().sum() + sex.isna().sum())
    return (age.to_numpy(dtype=np.float64), sex.fillna(0).to_numpy(dtype=np.int8), n_missing)


def heidelberg_demographics() -> tuple[np.ndarray, np.ndarray, int]:
    """Heidelberg: join on pid (metadata pid is unpadded; broad_consent registry is
    10-digit zero-padded, comma-separated). Covers 100% of the eval cohort.
    Sex = gender (M/F), age = ecg_date - birthdate."""
    demo = pd.read_csv(
        "/prj/acribis/Study/exports/all_heidelberg_cardio/broad_consent_acribis/02-Demografie.csv",
        usecols=["pid", "gender", "birthdate"],
    )
    meta = pd.read_csv(
        ROOT / "data" / "heidelberg_external_eval" / "metadata.csv",
        usecols=["pid", "ecg_date"],
    )
    for df in (meta, demo):
        df["pid"] = df["pid"].astype(str).str.zfill(10)
    demo = demo.drop_duplicates(subset="pid")  # registry has one row per encounter
    m = meta.merge(demo, on="pid", how="left")
    sex = m["gender"].astype(str).str.upper().eq("M").astype("Int64")
    bd = pd.to_datetime(m["birthdate"], errors="coerce")
    ecg = pd.to_datetime(m["ecg_date"], errors="coerce")
    age = (ecg - bd).dt.days / 365.25
    n_missing = int(age.isna().sum() + sex.isna().sum())
    return (age.to_numpy(dtype=np.float64), sex.fillna(0).to_numpy(dtype=np.int8), n_missing)


_DEMO = {
    "DZHK": dzhk_demographics,
    "Heidelberg": heidelberg_demographics,
    "Emory": emory_demographics,
}


def get_demographics(cohort: str) -> tuple[np.ndarray, np.ndarray, int]:
    return _DEMO[cohort]()
