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


# ---------------------------------------------------------------------------
# Emory is joined directly to the raw HEEDB Emory metadata via record_stem /
# FileName (which is 1:1 and order-preserving), NOT via the cohort CSV — the
# cohort CSV size differs across build versions (651,460 with / 650,339
# without the flat-lead check), while the eval predictions are for 651,460.
# ---------------------------------------------------------------------------
_EMORY_RAW_META = Path("/prj/acribis/heedb_v5.0/ECG/I0006/metadata/metadata.csv")
_EMORY_PREFIX = "/prj/acribis/heedb_v5.0/ECG/I0006/"


def emory_demographics() -> tuple[np.ndarray, np.ndarray, int]:
    """Emory: join eval metadata (record_stem) to raw HEEDB Emory metadata
    (FileName) for AgeAtAcquisition / Sex. Row-aligned with eval logits order;
    ~99.6% age coverage (matches the original validated coverage)."""
    raw = pd.read_csv(_EMORY_RAW_META, low_memory=False,
                      usecols=["FileName", "AgeAtAcquisition", "Sex"])
    raw = raw.drop_duplicates("FileName").set_index("FileName")
    meta = pd.read_csv(ROOT / "data" / "emory_external_eval_raw" / "test_metadata.csv",
                       usecols=["record_stem"])
    fn = meta["record_stem"].str.replace(_EMORY_PREFIX, "", regex=False)
    matched = raw.reindex(fn.to_numpy())
    age = (pd.to_numeric(matched["AgeAtAcquisition"], errors="coerce")
           .to_numpy(dtype=np.float64) / 365.25)
    sex = (matched["Sex"].astype(str).str.upper().str.startswith("M")
           .fillna(False).to_numpy(dtype=np.int8))
    n_missing = int(np.isnan(age).sum() + matched["Sex"].isna().sum())
    return age, sex, n_missing


_DEMO = {
    "DZHK": dzhk_demographics,
    "Heidelberg": heidelberg_demographics,
    "Emory": emory_demographics,
}


def get_demographics(cohort: str) -> tuple[np.ndarray, np.ndarray, int]:
    return _DEMO[cohort]()


def emory_time_to_event() -> np.ndarray:
    """Real days-to-event for the 651,460 Emory eval samples, computed directly
    from raw metadata + ICD events (same anchor logic as build_emory_cohort.py:
    mace_anchor = min(earliest ICD event, death date); days = anchor - ECG time).
    Row-aligned with the eval logits order via record_stem."""
    import sys
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from heedb_v5.src.build_emory_cohort import load_mace_icd_events
    raw = pd.read_csv(_EMORY_RAW_META, low_memory=False,
                      usecols=["BDSPPatientID", "ECGAcquisitionTime", "DateOfDeath"])
    raw["BDSPPatientID"] = raw["BDSPPatientID"].astype(str).str.split(".").str[0].str.strip()
    raw["ECGAcquisitionTime"] = pd.to_datetime(raw["ECGAcquisitionTime"], errors="coerce")
    raw["DateOfDeath"] = pd.to_datetime(raw["DateOfDeath"], errors="coerce")

    death = raw.dropna(subset=["DateOfDeath"]).groupby("BDSPPatientID")["DateOfDeath"].min()
    icd = load_mace_icd_events(set(raw["BDSPPatientID"].unique()))
    icd_anchor = (icd.groupby("BDSPPatientID")["recorded_dt"].min()
                  if len(icd) else pd.Series(dtype="datetime64[ns]"))
    anchors = pd.DataFrame(index=raw["BDSPPatientID"].unique())
    anchors["icd"] = icd_anchor
    anchors["death"] = death
    anchors["mace_anchor"] = anchors[["icd", "death"]].min(axis=1)
    anchor_map = anchors["mace_anchor"].to_dict()

    ev = pd.read_csv(ROOT / "data" / "emory_external_eval_raw" / "test_metadata.csv",
                     usecols=["BDSPPatientID", "ECGAcquisitionTime"])
    ev["BDSPPatientID"] = ev["BDSPPatientID"].astype(str).str.split(".").str[0].str.strip()
    ecg = pd.to_datetime(ev["ECGAcquisitionTime"], errors="coerce")
    tte = np.full(len(ev), 365.0, dtype=np.float64)
    for i, p in enumerate(ev["BDSPPatientID"].to_numpy()):
        a = anchor_map.get(p)
        if pd.notna(a) and pd.notna(ecg.iloc[i]):
            d = (a - ecg.iloc[i]).total_seconds() / 86_400.0
            if 0 <= d <= 365.0:
                tte[i] = d
    return tte


# ---------------------------------------------------------------------------
# Time-to-event (days) for survival metrics (C-index / time-dependent AUROC).
# Each returns a float array aligned 1:1 with the cohort's eval logits order.
# Values are clipped to [0, 365]; the event indicator is the existing y_true.
# ---------------------------------------------------------------------------

def dzhk_time_to_event() -> np.ndarray:
    m = pd.read_csv(ROOT / "data" / "dzhk_external_eval" / "metadata.csv",
                    usecols=["time_to_event_days"])
    return np.clip(m["time_to_event_days"].fillna(365.0).to_numpy(dtype=np.float64), 0, 365.0)


def heidelberg_time_to_event() -> np.ndarray:
    m = pd.read_csv(ROOT / "data" / "heidelberg_external_eval" / "metadata.csv",
                    usecols=["time_to_event_days"])
    return np.clip(m["time_to_event_days"].fillna(365.0).to_numpy(dtype=np.float64), 0, 365.0)


_TTE = {
    "DZHK": dzhk_time_to_event,
    "Heidelberg": heidelberg_time_to_event,
    "Emory": emory_time_to_event,
}


def get_time_to_event(cohort: str) -> np.ndarray:
    return _TTE[cohort]()
