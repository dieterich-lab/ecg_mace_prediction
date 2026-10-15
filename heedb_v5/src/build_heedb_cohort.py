#!/usr/bin/env python3
"""build_heedb_cohort.py

Constructs a rigorous, leak-free 1-year MACE prediction cohort from the HEEDB
dataset (Mass General Hospital + Emory), sampling 200,000 unique patients.

Pipeline:
  1. Load metadata for both institutions, normalise schema differences.
  2. Sample 200,000 unique patients (reproducible, seeded).
  3. Extract MACE anchors from ICD codes + death dates (chunked loading to handle
     large files without exhausting RAM).
  4. Per-ECG: compute Days_to_Event, apply strict exclusion criteria, assign label.
  5. WFDB .hea integrity check (all 12 standard leads must be present).
  6. Save heedb_clean_cohort.csv with label, demographics, and hospital site.

MACE definition
---------------
  - Acute MI   : ICD-9 410.x  |  ICD-10 I21.x, I22.x
  - Stroke     : ICD-10 I60–I64  |  ICD-9 430, 431, 436, and 433/434 with 5th
                 digit = 1 (cerebral infarction subtype)
  - Death      : DateOfDeath or DateOfDeathMARegistryData (earliest)

Exclusion rules (no leakage)
-----------------------------
  a) ECGs where Days_to_Event < 0  (MACE already happened before the ECG).
  b) Negative-class ECGs where Days_Followed < 365 AND patient did NOT die
     (cannot confirm true Label-0).

Usage
-----
  python build_heedb_cohort.py [--out heedb_clean_cohort.csv] [--workers 32]
"""

import argparse
import logging
import re
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from tqdm import tqdm

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# ──────────────────────────────────── CONFIG ────────────────────────────────────

ECG_ROOT = Path("/prj/acribis/heedb_v5.0/ECG")

# Mapping of directory name → human-readable hospital site name.
# I0001 README says "BDSPPatientID - patient ID for MGH source" (Massachusetts General Hospital)
# I0006 (Emory) is reserved for external validation — excluded from cohort building.
INSTITUTIONS: dict[str, str] = {
    "I0001": "MGH",
}

N_PATIENTS       = 200_000   # Number of unique patients to sample
RANDOM_SEED      = 42
MACE_WINDOW_DAYS = 365       # Prediction horizon (days)
ICD_CHUNK_SIZE   = 500_000   # Rows per chunk when reading large ICD files

REQUIRED_LEADS = frozenset(
    ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
)

OUTPUT_COLS = [
    "BDSPPatientID",
    "FileName",
    "ECGAcquisitionTime",
    "AgeAtAcquisition",
    "SexDSC",
    "hospital_site",
    "mace_1yr",
]

# ─────────────────────────────── MACE CLASSIFIERS ───────────────────────────────

def _is_ami_icd9(s: pd.Series) -> pd.Series:
    """ICD-9 Acute MI: 410.x"""
    return s.str.startswith("410")


def _is_ami_icd10(s: pd.Series) -> pd.Series:
    """ICD-10 Acute MI: I21.x, I22.x"""
    u = s.str.upper()
    return u.str.startswith("I21") | u.str.startswith("I22")


def _is_stroke_icd9(s: pd.Series) -> pd.Series:
    """ICD-9 Stroke:
      - 430.x  subarachnoid haemorrhage
      - 431.x  intracerebral haemorrhage
      - 436.x  acute ill-defined cerebrovascular disease
      - 433.x1 / 434.x1  occlusion with cerebral infarction (5th digit = 1)
    """
    simple = (
        s.str.startswith("430")
        | s.str.startswith("431")
        | s.str.startswith("436")
    )
    # Remove decimal and check 433/434 codes ending in '1' (5th digit = 1)
    no_dot = s.str.replace(".", "", regex=False)
    infarct = no_dot.str.match(r"^43[34]\d*1$", na=False)
    return simple | infarct


def _is_stroke_icd10(s: pd.Series) -> pd.Series:
    """ICD-10 Stroke: I60–I64"""
    return s.str.upper().str.match(r"^I6[0-4]", na=False)


def _flag_mace_rows(df: pd.DataFrame, code_col: str, icd_ver: int) -> pd.Series:
    """Return a boolean mask for rows that represent a MACE-related diagnosis."""
    codes = df[code_col].astype(str).str.strip()
    if icd_ver == 9:
        return _is_ami_icd9(codes) | _is_stroke_icd9(codes)
    else:
        return _is_ami_icd10(codes) | _is_stroke_icd10(codes)


# ─────────────────────────────── DATA LOADING ───────────────────────────────────

def load_metadata(inst_id: str) -> pd.DataFrame:
    """Load and normalise metadata for one institution.

    Handles schema differences between MGH (I0001) and Emory (I0006):
      - Sex column is named 'SexDSC' in MGH and 'Sex' in Emory.
      - MGH has an additional 'DateOfDeathMARegistryData' column.
      - Emory stores BDSPPatientID as float (e.g. 179020000.0).
    """
    path = ECG_ROOT / inst_id / "metadata" / "metadata.csv"
    log.info(f"[{inst_id}] Loading metadata: {path}")
    df = pd.read_csv(path, low_memory=False)

    # ── Normalise sex column to 'SexDSC' ──
    if "Sex" in df.columns and "SexDSC" not in df.columns:
        df["SexDSC"] = df["Sex"]

    # ── Normalise death date: take earliest of both sources when available ──
    df["DateOfDeath"] = pd.to_datetime(df.get("DateOfDeath"), errors="coerce")
    if "DateOfDeathMARegistryData" in df.columns:
        ma = pd.to_datetime(df["DateOfDeathMARegistryData"], errors="coerce")
        # .min(axis=1) on two Series → element-wise minimum, NaT-aware
        df["DateOfDeath"] = pd.concat(
            [df["DateOfDeath"], ma], axis=1
        ).min(axis=1)

    # ── Parse timestamps ──
    for col in ("ECGAcquisitionTime", "LastKnownVisitDate"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    # ── Normalise patient IDs to plain integer strings (Emory IDs arrive as
    #    floats like 179020000.0, MGH IDs are already integers) ──
    df["BDSPPatientID"] = (
        df["BDSPPatientID"].astype(str).str.split(".").str[0].str.strip()
    )

    df["institution"] = inst_id
    df["hospital_site"] = INSTITUTIONS[inst_id]
    return df


def _load_icd_chunked(
    path: Path,
    code_col: str,
    icd_ver: int,
    patient_set: set[str],
) -> pd.DataFrame:
    """Read a large ICD CSV in chunks, retaining only MACE rows for sampled patients.

    Returns a DataFrame with columns ['BDSPPatientID', 'recorded_dt'].
    """
    frames: list[pd.DataFrame] = []
    for chunk in pd.read_csv(path, chunksize=ICD_CHUNK_SIZE, low_memory=False):
        # Normalise patient IDs (Emory IDs may be floats in ICD files too)
        chunk["BDSPPatientID"] = (
            chunk["BDSPPatientID"].astype(str).str.split(".").str[0].str.strip()
        )
        # Filter to sampled patients first (cheap)
        chunk = chunk[chunk["BDSPPatientID"].isin(patient_set)]
        if chunk.empty:
            continue
        # Keep only MACE-relevant codes
        mace_mask = _flag_mace_rows(chunk, code_col, icd_ver)
        chunk = chunk.loc[mace_mask].copy()
        if chunk.empty:
            continue
        chunk["recorded_dt"] = pd.to_datetime(chunk["RECORDED_DT"], errors="coerce")
        frames.append(
            chunk[["BDSPPatientID", "recorded_dt"]].dropna(subset=["recorded_dt"])
        )
    if frames:
        return pd.concat(frames, ignore_index=True)
    return pd.DataFrame(columns=["BDSPPatientID", "recorded_dt"])


def load_mace_icd_events(inst_id: str, patient_set: set[str]) -> pd.DataFrame:
    """Load all MACE-relevant ICD-9 and ICD-10 events for the sampled patients."""
    base = ECG_ROOT / inst_id / "ICD_codes"
    specs = [
        ("icd9_codes.csv",  "DIAGNOSIS_ICD9_CD",  9),
        ("icd10_codes.csv", "DIAGNOSIS_ICD10_CD", 10),
    ]
    frames: list[pd.DataFrame] = []
    for fname, code_col, ver in specs:
        log.info(f"[{inst_id}] Loading ICD-{ver} MACE events (chunked): {fname}")
        df = _load_icd_chunked(base / fname, code_col, ver, patient_set)
        log.info(f"[{inst_id}] ICD-{ver} MACE rows found: {len(df):,}")
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


# ─────────────────────────────── WFDB UTILITIES ─────────────────────────────────

def _wfdb_hea_path(inst_id: str, filename: str) -> Path:
    """Construct the absolute path to the WFDB .hea file.

    MGH (I0001) FileName format : /S0001/2013/05/de_xxx
      → ECG_ROOT/I0001/WFDB/S0001/2013/05/de_xxx.hea

    Emory (I0006) FileName format: WFDB/2010/MUSE_xxx
      → ECG_ROOT/I0006/WFDB/2010/MUSE_xxx.hea
    """
    if inst_id == "I0001":
        rel = filename.lstrip("/")           # strip leading slash
        return ECG_ROOT / inst_id / "WFDB" / rel
    else:
        return ECG_ROOT / inst_id / filename


def _check_12_leads(args: tuple[int, Path]) -> tuple[int, bool]:
    """Check that a WFDB record contains all 12 standard leads.

    Uses wfdb.rdheader() which reads only the .hea file (fast, no signal data).
    ``record_path`` is the path WITHOUT the .hea extension; wfdb appends it.
    Returns (original_index, is_valid).
    """
    idx, record_path = args
    try:
        hdr = wfdb.rdheader(str(record_path))
        return idx, REQUIRED_LEADS.issubset(set(hdr.sig_name))
    except Exception:
        return idx, False


def _check_no_flat_leads(args: tuple[int, Path]) -> tuple[int, bool]:
    """Check that an ECG has no flat leads (range < 0.001 mV) in its first 5 seconds.

    Loads the full WFDB signal, crops to first 2500 samples (5s at 500 Hz),
    and checks each lead has range >= 0.001 mV.
    Returns (original_index, is_valid).
    """
    idx, record_path = args
    try:
        signal, fields = wfdb.rdsamp(str(record_path))
        ecg = np.asarray(signal, dtype=np.float32).T  # (n_leads, n_samples)

        # Crop to first 5 seconds (2500 samples at 500 Hz)
        target_samples = 2500
        fs = int(round(float(fields.get("fs", 500))))
        if fs != 500:
            n_target = int(round(ecg.shape[1] * (500.0 / fs)))
            ecg = ecg[:, :n_target] if n_target <= ecg.shape[1] else ecg
        else:
            ecg = ecg[:, :target_samples] if ecg.shape[1] >= target_samples else ecg

        # Check no lead is flat
        for i in range(min(ecg.shape[0], 12)):
            if ecg[i].max() - ecg[i].min() < 0.001:
                return idx, False
        return idx, True
    except Exception:
        return idx, False


# ──────────────────────────────────── MAIN ──────────────────────────────────────

def main(out_path: str, n_workers: int, n_patients: int | None = None) -> None:

    # ── Step 1: Load and merge metadata ─────────────────────────────────────────
    meta = pd.concat(
        [load_metadata(inst_id) for inst_id in INSTITUTIONS],
        ignore_index=True,
    )
    log.info(
        f"Combined metadata: {len(meta):,} ECG recordings  |  "
        f"{meta['BDSPPatientID'].nunique():,} unique patients"
    )

    # ── Step 2: Sample 200,000 unique patients ───────────────────────────────────
    rng = np.random.default_rng(RANDOM_SEED)
    all_patients = meta["BDSPPatientID"].unique()
    # `n_patients=None` reproduces the published cohort exactly (N_PATIENTS,
    # seed 42). Pass -1 (or 0) to take the entire MGH pool instead.
    if n_patients is None:
        target = N_PATIENTS
    elif n_patients <= 0:
        target = len(all_patients)   # -1/0 => whole cohort
    else:
        target = n_patients
    n_sample = min(target, len(all_patients))
    sampled_patients = set(
        rng.choice(all_patients, size=n_sample, replace=False).tolist()
    )
    meta = meta[meta["BDSPPatientID"].isin(sampled_patients)].copy()
    log.info(
        f"Sampled {n_sample:,} unique patients → {len(meta):,} ECG recordings"
    )

    # ── Step 3: Load MACE ICD events (chunked, MACE rows only) ──────────────────
    icd_frames: list[pd.DataFrame] = []
    for inst_id in INSTITUTIONS:
        inst_patients = set(
            meta.loc[meta["institution"] == inst_id, "BDSPPatientID"]
            .unique()
            .tolist()
        )
        if inst_patients:
            icd_frames.append(load_mace_icd_events(inst_id, inst_patients))

    icd_mace = pd.concat(icd_frames, ignore_index=True)

    # Earliest MACE ICD event per patient
    earliest_icd = (
        icd_mace.groupby("BDSPPatientID")["recorded_dt"]
        .min()
        .rename("mace_icd_anchor")
    )

    # ── Step 4: Compute MACE anchor = min(ICD event, death) ─────────────────────
    death_anchor = (
        meta.dropna(subset=["DateOfDeath"])
        .groupby("BDSPPatientID")["DateOfDeath"]
        .min()
        .rename("mace_death_anchor")
    )

    anchors = (
        pd.DataFrame(index=pd.Index(list(sampled_patients), name="BDSPPatientID"))
        .join(earliest_icd, how="left")
        .join(death_anchor, how="left")
    )
    anchors["mace_anchor"] = anchors[
        ["mace_icd_anchor", "mace_death_anchor"]
    ].min(axis=1)  # NaT-safe minimum

    log.info(
        f"Patients with a MACE anchor (ICD or death): "
        f"{anchors['mace_anchor'].notna().sum():,}"
    )

    # ── Step 5: Join anchor onto ECG rows, compute Days_to_Event ────────────────
    meta = meta.join(anchors[["mace_anchor"]], on="BDSPPatientID", how="left")
    meta["Days_to_Event"] = (
        (meta["mace_anchor"] - meta["ECGAcquisitionTime"]).dt.total_seconds()
        / 86_400.0
    )

    # ── Step 6a: Exclude ECGs where MACE already occurred (Days_to_Event < 0) ───
    n0 = len(meta)
    meta = meta[~(meta["Days_to_Event"] < 0)].copy()
    log.info(
        f"[6a] Removed ECGs with pre-existing MACE (Days_to_Event < 0): "
        f"-{n0 - len(meta):,}  →  {len(meta):,} remaining"
    )

    # ── Step 6b: Exclude under-followed negative-class ECGs ─────────────────────
    # Negative class = no MACE within [0, 365] days from ECG date.
    # If a patient was NOT followed for ≥ 365 days AND did NOT die, we cannot
    # confirm they are a true Label-0 and must exclude them.
    has_mace_within_1yr = meta["Days_to_Event"].between(
        0, MACE_WINDOW_DAYS, inclusive="both"
    )
    meta["Days_Followed"] = (
        (meta["LastKnownVisitDate"] - meta["ECGAcquisitionTime"]).dt.total_seconds()
        / 86_400.0
    )
    patient_died = meta["DateOfDeath"].notna()

    insufficient_followup = (
        ~has_mace_within_1yr                          # not a positive label
        & (meta["Days_Followed"] < MACE_WINDOW_DAYS)  # short observation window
        & ~patient_died                               # no definitive death endpoint
    )
    n1 = len(meta)
    meta = meta[~insufficient_followup].copy()
    log.info(
        f"[6b] Removed under-followed negative-class ECGs: "
        f"-{n1 - len(meta):,}  →  {len(meta):,} remaining"
    )

    # ── Step 7: Assign labels ────────────────────────────────────────────────────
    meta["mace_1yr"] = (
        meta["Days_to_Event"].between(0, MACE_WINDOW_DAYS, inclusive="both")
    ).astype(int)
    log.info(
        f"Label distribution before WFDB check:\n"
        f"{meta['mace_1yr'].value_counts().to_string()}"
    )

    # ── Step 8: Build WFDB record paths (no .hea extension; wfdb appends it) ─────
    log.info("Building WFDB record paths ...")
    meta["wfdb_record"] = [
        _wfdb_hea_path(row.institution, row.FileName)
        for row in meta[["institution", "FileName"]].itertuples(index=False)
    ]

    # ── Step 9: Parallel WFDB 12-lead integrity check ───────────────────────────
    n2 = len(meta)
    log.info(
        f"[9] Checking 12-lead completeness for {n2:,} recordings "
        f"using {n_workers} parallel workers ..."
    )
    tasks = list(zip(meta.index.tolist(), meta["wfdb_record"].tolist()))
    valid_indices: set[int] = set()

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futures = {pool.submit(_check_12_leads, t): t[0] for t in tasks}
        for fut in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="WFDB 12-lead check",
            unit="ECG",
        ):
            idx, ok = fut.result()
            if ok:
                valid_indices.add(idx)

    meta = meta.loc[sorted(valid_indices)].copy()
    log.info(
        f"[9] After 12-lead WFDB check: {len(meta):,}  (-{n2 - len(meta):,} removed)"
    )

    # ── Step 9b: Flat-lead check (exclude ECGs with any dead channel) ──────────
    n2b = len(meta)
    log.info(
        f"[9b] Checking flat leads for {n2b:,} recordings "
        f"using {n_workers} parallel workers (loading full signals) ..."
    )
    tasks_flat = list(zip(meta.index.tolist(), meta["wfdb_record"].tolist()))
    valid_flat: set[int] = set()

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futures_flat = {pool.submit(_check_no_flat_leads, t): t[0] for t in tasks_flat}
        for fut in tqdm(
            as_completed(futures_flat),
            total=len(futures_flat),
            desc="Flat-lead check",
            unit="ECG",
        ):
            idx, ok = fut.result()
            if ok:
                valid_flat.add(idx)

    meta = meta.loc[sorted(valid_flat)].copy()
    log.info(
        f"[9b] After flat-lead check: {len(meta):,}  (-{n2b - len(meta):,} removed)"
    )

    # ── Step 10: Save output ─────────────────────────────────────────────────────
    present_cols = [c for c in OUTPUT_COLS if c in meta.columns]
    result = meta[present_cols].reset_index(drop=True)
    result.to_csv(out_path, index=False)

    total = len(result)
    pos   = int((result["mace_1yr"] == 1).sum())
    neg   = total - pos

    log.info(f"\n{'=' * 60}")
    log.info("FINAL COHORT SUMMARY")
    log.info(f"{'=' * 60}")
    log.info(f"  Total ECG recordings : {total:,}")
    log.info(f"  MACE positive (1yr)  : {pos:,}  ({100 * pos / total:.2f}%)")
    log.info(f"  MACE negative        : {neg:,}  ({100 * neg / total:.2f}%)")
    log.info(f"  Prevalence           : {100 * pos / total:.2f}%")
    if "hospital_site" in result.columns:
        site_dist = result["hospital_site"].value_counts().to_string()
        log.info(f"\n  Site distribution:\n{site_dist}")
    log.info(f"\n  Output saved → {out_path}")
    log.info(f"{'=' * 60}")


# ────────────────────────────────── ENTRY POINT ─────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build HEEDB clean cohort for 1-year MACE prediction"
    )
    parser.add_argument(
        "--out",
        default="heedb_clean_cohort.csv",
        help="Output CSV path (default: heedb_clean_cohort.csv)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=32,
        help="Number of parallel workers for WFDB 12-lead check (default: 32)",
    )
    parser.add_argument(
        "--n_patients",
        type=int,
        default=None,
        help=(
            "Number of unique patients to sample. Default (unset) = N_PATIENTS "
            "(200000, seed 42) i.e. the published cohort. Pass -1 for the "
            "entire pool."
        ),
    )
    args = parser.parse_args()
    main(args.out, args.workers, args.n_patients)
