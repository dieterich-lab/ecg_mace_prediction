#!/usr/bin/env python3
"""build_emory_cohort.py

Constructs a 1-year MACE prediction cohort from the HEEDB Emory dataset
(I0006) using ALL available patients (~349 K).  Intended as an external
validation set, kept completely separate from the MGH training cohort.

MACE definition (identical to build_heedb_cohort.py)
------------------------------------------------------
  - Acute MI  : ICD-9 410.x  |  ICD-10 I21.x, I22.x
  - Stroke    : ICD-10 I60–I64  |  ICD-9 430, 431, 436, and 433/434 with
                5th digit = 1
  - Death     : DateOfDeath (no additional state death-registry data for Emory)

Exclusion rules
---------------
  a) Days_to_Event < 0  (MACE already occurred before the ECG).
  b) Negative-class ECGs where Days_Followed < 365 AND patient is alive.

WFDB check
----------
  All 12 standard leads must be present (.hea integrity check, parallel).

Usage
-----
  python build_emory_cohort.py [--out heedb_emory_cohort.csv] [--workers 32]
"""

import argparse
import logging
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

ECG_ROOT    = Path("/prj/acribis/heedb_v5.0/ECG")
INST_ID     = "I0006"
HOSPITAL    = "Emory"

MACE_WINDOW_DAYS = 365
ICD_CHUNK_SIZE   = 500_000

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
    # Days from ECG to the nearest future MACE anchor (min of earliest ICD
    # event and death date), in days. Required for survival analysis
    # (C-index / time-dependent AUROC). Capped at 0 for non-events.
    "Days_to_Event",
    "Days_Followed",
]

# ─────────────────────────────── MACE CLASSIFIERS ───────────────────────────────

def _is_ami_icd9(s: pd.Series) -> pd.Series:
    return s.str.startswith("410")

def _is_ami_icd10(s: pd.Series) -> pd.Series:
    u = s.str.upper()
    return u.str.startswith("I21") | u.str.startswith("I22")

def _is_stroke_icd9(s: pd.Series) -> pd.Series:
    simple = (
        s.str.startswith("430")
        | s.str.startswith("431")
        | s.str.startswith("436")
    )
    no_dot = s.str.replace(".", "", regex=False)
    infarct = no_dot.str.match(r"^43[34]\d*1$", na=False)
    return simple | infarct

def _is_stroke_icd10(s: pd.Series) -> pd.Series:
    return s.str.upper().str.match(r"^I6[0-4]", na=False)

def _flag_mace_rows(df: pd.DataFrame, code_col: str, icd_ver: int) -> pd.Series:
    codes = df[code_col].astype(str).str.strip()
    if icd_ver == 9:
        return _is_ami_icd9(codes) | _is_stroke_icd9(codes)
    return _is_ami_icd10(codes) | _is_stroke_icd10(codes)

# ──────────────────────────────── DATA LOADING ──────────────────────────────────

def load_metadata() -> pd.DataFrame:
    path = ECG_ROOT / INST_ID / "metadata" / "metadata.csv"
    log.info(f"Loading Emory metadata: {path}")
    df = pd.read_csv(path, low_memory=False)

    # Emory uses 'Sex'; normalise to 'SexDSC' for consistency
    if "Sex" in df.columns and "SexDSC" not in df.columns:
        df["SexDSC"] = df["Sex"]

    df["DateOfDeath"] = pd.to_datetime(df["DateOfDeath"], errors="coerce")
    df["ECGAcquisitionTime"] = pd.to_datetime(df["ECGAcquisitionTime"], errors="coerce")
    df["LastKnownVisitDate"] = pd.to_datetime(df["LastKnownVisitDate"], errors="coerce")

    # Emory BDSPPatientID stored as float (e.g. 179020000.0) — normalise to str
    df["BDSPPatientID"] = (
        df["BDSPPatientID"].astype(str).str.split(".").str[0].str.strip()
    )
    df["hospital_site"] = HOSPITAL
    return df


def _load_icd_chunked(
    path: Path,
    code_col: str,
    icd_ver: int,
    patient_set: set[str],
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for chunk in pd.read_csv(path, chunksize=ICD_CHUNK_SIZE, low_memory=False):
        chunk["BDSPPatientID"] = (
            chunk["BDSPPatientID"].astype(str).str.split(".").str[0].str.strip()
        )
        chunk = chunk[chunk["BDSPPatientID"].isin(patient_set)]
        if chunk.empty:
            continue
        mace_mask = _flag_mace_rows(chunk, code_col, icd_ver)
        chunk = chunk.loc[mace_mask].copy()
        if chunk.empty:
            continue
        chunk["recorded_dt"] = pd.to_datetime(chunk["RECORDED_DT"], errors="coerce")
        frames.append(
            chunk[["BDSPPatientID", "recorded_dt"]].dropna(subset=["recorded_dt"])
        )
    return (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=["BDSPPatientID", "recorded_dt"])
    )


def load_mace_icd_events(patient_set: set[str]) -> pd.DataFrame:
    base = ECG_ROOT / INST_ID / "ICD_codes"
    specs = [
        ("icd9_codes.csv",  "DIAGNOSIS_ICD9_CD",  9),
        ("icd10_codes.csv", "DIAGNOSIS_ICD10_CD", 10),
    ]
    frames: list[pd.DataFrame] = []
    for fname, code_col, ver in specs:
        log.info(f"Loading ICD-{ver} MACE events (chunked): {fname}")
        df = _load_icd_chunked(base / fname, code_col, ver, patient_set)
        log.info(f"ICD-{ver} MACE rows found: {len(df):,}")
        frames.append(df)
    return pd.concat(frames, ignore_index=True)

# ─────────────────────────────── WFDB UTILITIES ─────────────────────────────────

def _wfdb_record_path(filename: str) -> Path:
    """Emory FileName: 'WFDB/2010/MUSE_xxx' → ECG_ROOT/I0006/WFDB/2010/MUSE_xxx"""
    return ECG_ROOT / INST_ID / filename


def _check_12_leads(args: tuple[int, Path]) -> tuple[int, bool]:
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

def main(out_path: str, n_workers: int) -> None:

    # ── Step 1: Load metadata ────────────────────────────────────────────────────
    meta = load_metadata()
    log.info(
        f"Emory metadata: {len(meta):,} ECG recordings  |  "
        f"{meta['BDSPPatientID'].nunique():,} unique patients"
    )

    # ── Step 2: Load MACE ICD events (all patients) ──────────────────────────────
    all_patients: set[str] = set(meta["BDSPPatientID"].unique().tolist())
    icd_mace = load_mace_icd_events(all_patients)

    earliest_icd = (
        icd_mace.groupby("BDSPPatientID")["recorded_dt"]
        .min()
        .rename("mace_icd_anchor")
    )

    # ── Step 3: MACE anchor = min(earliest ICD event, death date) ───────────────
    death_anchor = (
        meta.dropna(subset=["DateOfDeath"])
        .groupby("BDSPPatientID")["DateOfDeath"]
        .min()
        .rename("mace_death_anchor")
    )
    anchors = (
        pd.DataFrame(
            index=pd.Index(list(all_patients), name="BDSPPatientID")
        )
        .join(earliest_icd, how="left")
        .join(death_anchor, how="left")
    )
    anchors["mace_anchor"] = anchors[
        ["mace_icd_anchor", "mace_death_anchor"]
    ].min(axis=1)
    log.info(
        f"Patients with a MACE anchor: {anchors['mace_anchor'].notna().sum():,}"
    )

    # ── Step 4: Per-ECG Days_to_Event ────────────────────────────────────────────
    meta = meta.join(anchors[["mace_anchor"]], on="BDSPPatientID", how="left")
    meta["Days_to_Event"] = (
        (meta["mace_anchor"] - meta["ECGAcquisitionTime"]).dt.total_seconds()
        / 86_400.0
    )

    # ── Step 5a: Drop ECGs where MACE already occurred ───────────────────────────
    n0 = len(meta)
    meta = meta[~(meta["Days_to_Event"] < 0)].copy()
    log.info(
        f"[5a] Dropped pre-existing MACE ECGs: -{n0 - len(meta):,}  →  {len(meta):,}"
    )

    # ── Step 5b: Drop under-followed negatives ───────────────────────────────────
    has_mace_1yr = meta["Days_to_Event"].between(0, MACE_WINDOW_DAYS, inclusive="both")
    meta["Days_Followed"] = (
        (meta["LastKnownVisitDate"] - meta["ECGAcquisitionTime"])
        .dt.total_seconds() / 86_400.0
    )
    patient_died = meta["DateOfDeath"].notna()
    insufficient = ~has_mace_1yr & (meta["Days_Followed"] < MACE_WINDOW_DAYS) & ~patient_died

    n1 = len(meta)
    meta = meta[~insufficient].copy()
    log.info(
        f"[5b] Dropped under-followed negatives: -{n1 - len(meta):,}  →  {len(meta):,}"
    )

    # ── Step 6: Assign labels ────────────────────────────────────────────────────
    meta["mace_1yr"] = (
        meta["Days_to_Event"].between(0, MACE_WINDOW_DAYS, inclusive="both")
    ).astype(int)

    # ── Step 7: WFDB 12-lead integrity check (parallel, I/O bound) ───────────────
    log.info(f"Running WFDB 12-lead check on {len(meta):,} records ({n_workers} threads) …")
    tasks = [
        (i, _wfdb_record_path(fn))
        for i, fn in zip(meta.index, meta["FileName"])
    ]
    valid_mask: dict[int, bool] = {}
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = {pool.submit(_check_12_leads, t): t[0] for t in tasks}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="WFDB check"):
            idx, ok = fut.result()
            valid_mask[idx] = ok

    valid_series = pd.Series(valid_mask)
    n2 = len(meta)
    meta = meta[meta.index.map(valid_series)].copy()
    log.info(
        f"[7] Removed invalid/non-12-lead records: -{n2 - len(meta):,}  →  {len(meta):,}"
    )

    # ── Step 7b: Flat-lead check (exclude ECGs with any dead channel) ──────────
    n2b = len(meta)
    log.info(
        f"[7b] Checking flat leads for {n2b:,} recordings ({n_workers} threads) …"
    )
    tasks_flat = [
        (i, _wfdb_record_path(fn))
        for i, fn in zip(meta.index, meta["FileName"])
    ]
    valid_flat: dict[int, bool] = {}
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs_flat = {pool.submit(_check_no_flat_leads, t): t[0] for t in tasks_flat}
        for fut in tqdm(as_completed(futs_flat), total=len(futs_flat), desc="Flat-lead"):
            idx, ok = fut.result()
            valid_flat[idx] = ok

    valid_flat_series = pd.Series(valid_flat)
    meta = meta[meta.index.map(valid_flat_series)].copy()
    log.info(
        f"[7b] After flat-lead check: {len(meta):,}  (-{n2b - len(meta):,} removed)"
    )

    # ── Step 8: Save ─────────────────────────────────────────────────────────────
    present_cols = [c for c in OUTPUT_COLS if c in meta.columns]
    result = meta[present_cols].reset_index(drop=True)
    result.to_csv(out_path, index=False)

    total = len(result)
    pos   = int((result["mace_1yr"] == 1).sum())
    neg   = total - pos

    log.info(f"\n{'=' * 60}")
    log.info("EMORY COHORT SUMMARY")
    log.info(f"{'=' * 60}")
    log.info(f"  Total ECG recordings  : {total:,}")
    log.info(f"  Unique patients       : {result['BDSPPatientID'].nunique():,}")
    log.info(f"  MACE positive (1yr)   : {pos:,}  ({100*pos/total:.2f}%)")
    log.info(f"  MACE negative         : {neg:,}  ({100*neg/total:.2f}%)")
    log.info(f"  Output saved → {out_path}")
    log.info(f"{'=' * 60}")

    print(f"\n{'=' * 60}")
    print(f"  Total ECGs        : {total:,}")
    print(f"  Unique patients   : {result['BDSPPatientID'].nunique():,}")
    print(f"  MACE prevalence   : {100*pos/total:.2f}%  ({pos:,} / {total:,})")
    print(f"{'=' * 60}")


# ────────────────────────────────── ENTRY POINT ─────────────────────────────────

if __name__ == "__main__":
    _default_out = str(Path(__file__).parent / "heedb_emory_cohort.csv")

    parser = argparse.ArgumentParser(
        description="Build HEEDB Emory external validation cohort (1-year MACE)"
    )
    parser.add_argument(
        "--out",
        default=_default_out,
        help="Output CSV path (default: heedb_v5/heedb_emory_cohort.csv)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=32,
        help="Threads for parallel WFDB header check (default: 32)",
    )
    args = parser.parse_args()
    main(args.out, args.workers)
