#!/usr/bin/env python3
"""Prepare Heidelberg Cardiology cohort for external validation of the
365-day all-cause MACE model.

Sources
-------
- EKGs/              DICOM .dcm files
                     filename pattern: {pid:010d}_{YYYYMMDDHHMMSS}_{UID}.dcm
- 01-Faelle.csv      pid, fnr  (case/encounter mapping — used for completeness check)
- 02-Demografie.csv  pid, fnr, gender, birthdate, deathdate_day, deathdate_time,
                     firstvisitdate, age-at-firstvisit
- 04-Diagnosen.csv   pid, fnr, icd10_code, ..., sicherheit, sicherheit_text,
                     datum, zeit  (diagnosis dates)

MACE definition  (matches training cohort — build_cohort_allcause.py)
----------------------------------------------------------------------
  AMI            ICD-10  I21.x, I22.x
  Stroke         ICD-10  I60.x, I61.x, I62.x, I63.x, I64.x
  All-cause death  deathdate_day from 02-Demografie.csv

Diagnosis certainty filter
--------------------------
Exclude rows where sicherheit ∈ {'A', 'AV', 'VA'}
  (Ausschlussdiagnose = excluded diagnosis, never happened)
Keep NULL, 'SI' (confirmed), 'DD' (differential), 'Z' (history) — all plausible events.

ECG selection strategy
----------------------
--ecg_selection earliest (default) -> ONE ECG per patient, the chronologically
   earliest in the dataset. This mirrors the DZHK baseline-ECG approach.
--ecg_selection all               -> EVERY ECG (ECG level), matching the unit of
   analysis of MIMIC (5.41 ECG/pt), HEEDB (5.67) and Emory (2.80). REQUIRES
   patient-clustered inference downstream.

Labeling for 365-day horizon — HEEDB/Emory parity (DEFAULT)
-----------------------------------------------------------
`--label_rule heedb` ports the single rule shared by the OTHER EXTERNAL cohorts,
`heedb_v5/src/build_heedb_cohort.py` and `build_emory_cohort.py`:

  anchor        = min(earliest AMI/stroke datetime, death datetime)
                  -- ONE anchor per patient: the FIRST event ever
  Days_to_Event = anchor − ecg_datetime                 (days)
  [5a] drop ECGs with Days_to_Event < 0                 (MACE already happened)
  has_mace_1yr  = 0 <= Days_to_Event <= 365             (INCLUSIVE of 0)
  [5b] drop if not has_mace_1yr AND Days_Followed < 365 AND not died
  label         = has_mace_1yr

  Anchors are FULL DATETIMES: (datum + zeit) and (deathdate_day + deathdate_time)
  compared against ecg_datetime — NOT dates alone. HEEDB/Emory measure
  Days_Followed from LastKnownVisitDate; the closest Heidelberg equivalent is
  min(death_date, DATA_CUTOFF = 2026-03-30).

  Deliberately reproduced: because the anchor is the patient's FIRST event, an
  ECG taken after it is dropped outright, so only the pre-event period of a
  patient survives. There is NO blind spot — an anchor at delta 0 IS a positive.

  --quality_gate heedb (default) applies the HEEDB/Emory flat-lead check
  (per-lead range >= 0.001 mV), matching how the other external cohorts were
  filtered. --quality_gate mimic applies MIMIC's _clean_ecg instead.

  --label_rule mimic  = the INTERNAL MIMIC convention (24 h blind spot, no
    follow-up requirement). Not used for this cohort; kept for MIMIC-side arms.
  --label_rule strict = the ORIGINAL published Heidelberg rule, which reproduces
    dataset_summary.json (2,464 / 417) exactly. Kept for reproducibility.

ECG processing
--------------
DICOM → raw int16 × sensitivity(µV) × correction_factor → ÷1000 → mV
→ resampled to 500 Hz (Heidelberg devices record at 1000 Hz)
→ first 2500 samples (5 s @ 500 Hz) → float32 .npy
Lead order: I, II, III, aVR, aVL, aVF, V1–V6  (12 leads)
Lead name normalisation: strip leading "Lead " and trailing parenthetical (e.g. "(Einthoven)")

Output  (fairseq-signals format — identical to DZHK/MIMIC pipeline)
--------------------------------------------------------------------
<output_dir>/
    test_manifest/          .npy ECG arrays  (12 × 2500, float32, mV)
    test.tsv                manifest TSV  (manifest_dir header + name<TAB>size)
    test_labels/
        y.npy               float32 binary labels
        pos_weight.txt      neg/pos ratio
        label_def.csv
    metadata.csv            per-sample metadata for downstream analysis
    dataset_summary.json
"""

import argparse
import json
import os
import re
import sys
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pydicom
import scipy.signal


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
EXPECTED_LEAD_ORDER = ["I", "II", "III", "aVR", "aVL", "aVF",
                       "V1", "V2", "V3", "V4", "V5", "V6"]
TARGET_SR = 500
TARGET_DURATION_S = 5
TARGET_SAMPLES = TARGET_SR * TARGET_DURATION_S  # 2500

# Data export cut-off: last known date for the Heidelberg dataset
DATA_CUTOFF = date(2026, 3, 30)

# ICD-10 prefixes defining MACE  (same as build_cohort_allcause.py)
MACE_ICD_PREFIXES = ("I21", "I22",          # AMI
                     "I60", "I61", "I62",    # Haemorrhagic stroke
                     "I63", "I64")           # Ischaemic stroke / unspecified

# sicherheit codes that mean "this diagnosis was explicitly EXCLUDED"
EXCLUDED_SICHERHEIT = {"A", "AV", "VA"}

# ── MIMIC parity constants ───────────────────────────────────────────────────
# prepare_mimic_mace_data.py::label_record excludes any ECG whose nearest future
# MACE anchor is closer than `exclude_hours_around_mace` (default 24 h). The ECG
# immediately preceding a diagnosed AMI often already shows the evolving event,
# so MIMIC drops it rather than calling it a positive. Default must match MIMIC.
EXCLUDE_HOURS_AROUND_MACE = 24.0

# MIMIC's ECG quality gate (prepare_mimic_mace_data.py::_clean_ecg).
MAX_ABS_MV = 5.0
MIN_STD_MV = 1e-4


# ---------------------------------------------------------------------------
# ECG reading
# ---------------------------------------------------------------------------

def _normalise_lead_name(name: str) -> str:
    """Normalise DICOM CodeMeaning to the bare lead label.

    Handles:
      "Lead I (Einthoven)"  →  "I"
      "Lead II"             →  "II"
      "Lead aVR"            →  "aVR"
      "Lead V1"             →  "V1"
      "I"                   →  "I"     (already bare)
    """
    name = name.strip()
    # Strip leading "Lead " prefix (case-insensitive)
    if name.lower().startswith("lead "):
        name = name[5:].strip()
    # Strip trailing parenthetical suffix, e.g. " (Einthoven)"
    name = re.sub(r"\s*\(.*\)\s*$", "", name).strip()
    return name


def _read_dicom_ecg(dcm_path: str) -> np.ndarray:
    """Read a DICOM ECG and return a (12, 2500) float32 array in mV.

    Raises ValueError for missing / incompatible data.
    """
    dcm = pydicom.dcmread(dcm_path)
    ws = dcm.WaveformSequence[0]

    fs = int(float(ws.SamplingFrequency))
    n_channels = int(ws.NumberOfWaveformChannels)
    n_samples = int(ws.NumberOfWaveformSamples)

    if n_channels < 12:
        raise ValueError(f"Expected ≥12 channels, got {n_channels}: {dcm_path}")

    # Raw int16 → (n_channels, n_samples)
    raw = np.frombuffer(ws.WaveformData, dtype=np.int16).reshape(n_samples, n_channels)
    raw = raw.T.astype(np.float32)

    # Apply per-channel sensitivity (µV/digit) and correction factor
    cds = ws.ChannelDefinitionSequence
    sensitivities = np.array(
        [float(ch.ChannelSensitivity) *
         float(getattr(ch, "ChannelSensitivityCorrectionFactor", 1.0))
         for ch in cds[:n_channels]],
        dtype=np.float32,
    )
    raw = raw * sensitivities[:, None]  # → µV

    # µV → mV
    raw = raw / 1000.0

    # Map leads to canonical order
    ch_labels = [
        _normalise_lead_name(ch.ChannelSourceSequence[0].get("CodeMeaning", ""))
        for ch in cds[:n_channels]
    ]
    label_to_idx = {lbl: i for i, lbl in enumerate(ch_labels)}
    missing = [l for l in EXPECTED_LEAD_ORDER if l not in label_to_idx]
    if missing:
        raise ValueError(
            f"Missing leads {missing} in {dcm_path}. "
            f"Available (normalised): {ch_labels}"
        )
    reorder = [label_to_idx[l] for l in EXPECTED_LEAD_ORDER]
    raw = raw[reorder, :]  # (12, n_samples)

    # Resample to TARGET_SR if necessary (Heidelberg devices use 1000 Hz)
    if fs != TARGET_SR:
        n_target = int(round(raw.shape[1] * TARGET_SR / fs))
        raw = scipy.signal.resample(raw, n_target, axis=1).astype(np.float32)

    # Trim to TARGET_SAMPLES; pad with zeros if shorter than 5 s
    if raw.shape[1] >= TARGET_SAMPLES:
        raw = raw[:, :TARGET_SAMPLES]
    else:
        pad = TARGET_SAMPLES - raw.shape[1]
        raw = np.pad(raw, ((0, 0), (0, pad)), mode="constant", constant_values=0.0)

    return raw.astype(np.float32)


def _clean_ecg(ecg: np.ndarray) -> bool:
    """MIMIC parity quality gate (prepare_mimic_mace_data.py::_clean_ecg).

    Rejects all-zero, constant (std < 1e-4) and extreme-value (|x| > 5 mV)
    recordings so a padded / flat / saturated ECG never enters the cohort.

    This matters far more at ECG level than at baseline level: the recordings
    added beyond the earliest one per patient are disproportionately emergency
    and low-quality, and MIMIC applies this gate to EVERY record it emits.
    """
    if ecg is None or ecg.size == 0:
        return False
    if np.all(ecg == 0):
        return False
    if float(ecg.std()) < MIN_STD_MV:
        return False
    if np.any(np.abs(ecg) > MAX_ABS_MV):
        return False
    return True


def _clean_ecg_heedb(ecg: np.ndarray, min_range_mv: float = 0.001) -> bool:
    """HEEDB/Emory quality gate (build_heedb_cohort.py::_check_no_flat_leads).

    Requires every one of the 12 leads to be non-flat: per-lead peak-to-peak
    range >= 0.001 mV over the recording. `_read_dicom_ecg` already raises when
    a lead is missing, so the 12-lead half of the HEEDB check holds by
    construction; this adds the flat-lead half.

    Used for `--quality_gate heedb` so this external cohort is filtered the same
    way as the other external cohorts (Emory, DZHK).
    """
    if ecg is None or ecg.size == 0:
        return False
    if ecg.shape[0] < len(EXPECTED_LEAD_ORDER):
        return False
    lead_range = ecg.max(axis=1) - ecg.min(axis=1)
    return bool(np.all(lead_range >= min_range_mv))


# ---------------------------------------------------------------------------
# Cohort construction
# ---------------------------------------------------------------------------

def _parse_ecg_filename(fname: str):
    """Parse ECG filename → (pid_int, ecg_datetime).

    filename format: {pid:010d}_{YYYYMMDDHHMMSS}_{UID}.dcm
    Returns None for files that do not match the expected pattern.
    """
    m = re.match(r"^(\d{10})_(\d{14})_", os.path.basename(fname))
    if m is None:
        return None
    pid_int = int(m.group(1))
    dt_str = m.group(2)
    try:
        ecg_dt = datetime.strptime(dt_str, "%Y%m%d%H%M%S")
    except ValueError:
        return None
    return pid_int, ecg_dt


def _to_datetime(days: pd.Series, times: pd.Series,
                 default_time: str = "00:00:00") -> pd.Series:
    """Combine a date column and an optional HH:MM:SS column into datetimes.

    MIMIC's label_record compares FULL DATETIMES
    (`(event_time - ecg_time).total_seconds()`), and Heidelberg stores the date
    and time of an event in two separate columns.

    When the time part is missing we fall back to 00:00:00, the start of the
    day. That can only make an event look EARLIER than it was, i.e. more likely
    to be treated as a pre-ECG (past) anchor and excluded. It can never turn a
    past event into a future one, so the fallback cannot create a false positive.
    """
    d = days.astype(str).str.strip()
    t = times.astype(str).str.strip()
    t = t.where(~t.isin(["", "nan", "NaT", "None", "NaN"]), default_time)
    combined = d + " " + t
    # Explicit format first: much faster and deterministic than per-element
    # inference. Any row that does not match (rare) falls back to dateutil.
    out = pd.to_datetime(combined, format="%Y-%m-%d %H:%M:%S", errors="coerce")
    if out.isna().any():
        out = out.where(out.notna(), pd.to_datetime(combined, errors="coerce"))
    return out


def _build_mace_events(diagnosen_csv: str, demografie_csv: str) -> pd.DataFrame:
    """Return DataFrame of (pid, mace_datetime, mace_date, mace_type) per event.

    One row per (patient, event). `mace_datetime` is the authoritative anchor
    and is what the label rule compares against the ECG's `ecg_datetime`;
    `mace_date` is kept for reporting only.
    """
    rows = []

    # --- AMI / Stroke from 04-Diagnosen.csv ---
    print("  Loading 04-Diagnosen.csv ...")
    diag = pd.read_csv(
        diagnosen_csv,
        usecols=["pid", "icd10_code", "sicherheit", "datum", "zeit"],
        dtype={"pid": int, "icd10_code": str, "sicherheit": str,
               "datum": str, "zeit": str},
    )
    # Drop explicit exclusion diagnoses
    diag = diag[~diag["sicherheit"].isin(EXCLUDED_SICHERHEIT)].copy()
    # Keep only MACE codes with a valid date
    mace_mask = diag["icd10_code"].notna() & diag["icd10_code"].str.startswith(MACE_ICD_PREFIXES)
    diag_mace = diag[mace_mask & diag["datum"].notna()].copy()
    # MIMIC compares FULL DATETIMES, so combine datum + zeit. Comparing dates
    # alone made a diagnosis recorded earlier the same day as the ECG count as a
    # future anchor at tte = 0, i.e. a guaranteed positive.
    diag_mace["mace_datetime"] = _to_datetime(diag_mace["datum"], diag_mace["zeit"])
    diag_mace = diag_mace[diag_mace["mace_datetime"].notna()].copy()
    diag_mace["mace_date"] = diag_mace["mace_datetime"].dt.date

    # Classify event type
    def _classify(code: str) -> str:
        if code.startswith(("I21", "I22")):
            return "AMI"
        return "Stroke"

    diag_mace["mace_type"] = diag_mace["icd10_code"].apply(_classify)
    for _, row in diag_mace[["pid", "mace_datetime", "mace_date", "mace_type"]].iterrows():
        rows.append({"pid": row["pid"],
                     "mace_datetime": row["mace_datetime"],
                     "mace_date": row["mace_date"],
                     "mace_type": row["mace_type"]})

    print(f"    MACE diagnoses (AMI/Stroke): {len(diag_mace)}")

    # --- All-cause death from 02-Demografie.csv ---
    print("  Loading 02-Demografie.csv ...")
    demo = pd.read_csv(
        demografie_csv,
        usecols=["pid", "deathdate_day", "deathdate_time"],
        dtype={"pid": int, "deathdate_day": str, "deathdate_time": str},
    )
    demo = demo[demo["deathdate_day"].notna() & (demo["deathdate_day"] != "")].copy()
    # MIMIC uses `deathtime` (a datetime), so combine day + time here too.
    demo["mace_datetime"] = _to_datetime(demo["deathdate_day"], demo["deathdate_time"])
    demo = demo[demo["mace_datetime"].notna()].drop_duplicates(subset="pid")
    demo["mace_date"] = demo["mace_datetime"].dt.date
    for _, row in demo[["pid", "mace_datetime", "mace_date"]].iterrows():
        rows.append({"pid": row["pid"],
                     "mace_datetime": row["mace_datetime"],
                     "mace_date": row["mace_date"],
                     "mace_type": "AllCause_Death"})

    print(f"    Death records: {len(demo)}")

    mace_df = pd.DataFrame(rows)
    print(f"  Total MACE event records: {len(mace_df)}")
    return mace_df


def _compute_label(
    ecg_datetime: datetime,
    anchors: list,
    label_rule: str = "heedb",
    exclude_hours: float = EXCLUDE_HOURS_AROUND_MACE,
    follow_up_end: date | None = None,
    died: bool = False,
) -> tuple[int | None, float | None, str | None]:
    """Compute the 365-day MACE label for a single ECG.

    `anchors` is the patient's full list of `(mace_datetime, mace_type)` pairs.

    `label_rule="heedb"` (DEFAULT) ports the rule shared by
    `heedb_v5/src/build_heedb_cohort.py` (MGH) and `build_emory_cohort.py`, so
    that this external cohort is labelled EXACTLY like the other external
    cohorts (Emory, DZHK). See the branch below.

    `label_rule="mimic"` is a line-by-line port of
    `prepare_mimic_mace_data.py::label_record`:

        deltas = [(anchor_dt - ecg_dt).total_seconds() / 86400 for anchor ...]
        if not deltas:                 return 0    # no MACE ever
        future = [d for d in deltas if d >= 0]
        if not future:                 return -1   # post-event ECG
        days = min(future)
        if days * 86400 < 24 * 3600:   return -1   # 24 h blind spot
        if days <= 365:                return 1
        return 0

    Note the two distinct exclusions: an ECG taken AFTER the patient's event, and
    an ECG taken inside the blind spot just BEFORE it. Both are 'return -1' in
    MIMIC, i.e. dropped rather than labelled.

    `label_rule="strict"` reproduces the ORIGINAL published Heidelberg rule: a
    date-level comparison, post-event ECGs labelled 0, negatives requiring
    >= 365 d follow-up, and no blind spot. Retained only for archaeology.

    Returns (label, time_to_event_days, mace_type_or_None); label=None means the
    sample is excluded.
    """
    ecg_date = ecg_datetime.date()

    # ---- HEEDB / Emory rule (DEFAULT) ---------------------------------------
    # Port of heedb_v5/src/build_heedb_cohort.py and build_emory_cohort.py, which
    # share one rule:
    #
    #   anchor        = min(earliest AMI/stroke datetime, death datetime)
    #                   -- ONE anchor per patient: the FIRST event ever
    #   Days_to_Event = anchor - ecg_datetime            (days)
    #   [5a] drop ECGs with Days_to_Event < 0            (MACE already happened)
    #   has_mace_1yr  = 0 <= Days_to_Event <= 365        (INCLUSIVE of 0)
    #   [5b] drop if not has_mace_1yr and Days_Followed < 365 and not died
    #   label         = has_mace_1yr
    #
    # Two properties are what make the external cohorts comparable:
    #   * NO blind spot -- an anchor at delta 0, or any delta < 24 h, IS a positive.
    #   * Negatives REQUIRE >= 365 d of known follow-up.
    # HEEDB/Emory measure `Days_Followed` from LastKnownVisitDate; the closest
    # Heidelberg equivalent is min(death_date, DATA_CUTOFF).
    #
    # NOTE: because the anchor is the patient's FIRST event, an ECG taken after
    # it is dropped outright -- so only the pre-event period of a patient is ever
    # retained. That is the HEEDB/Emory behaviour, deliberately reproduced.
    if label_rule == "heedb":
        dated = [(dt, ty) for dt, ty in anchors
                 if dt is not None and not pd.isna(dt)]
        if not dated:
            anchor_dt, mace_type, tte = None, None, None
        else:
            anchor_dt, mace_type = min(dated, key=lambda x: x[0])
            tte = (anchor_dt - ecg_datetime).total_seconds() / 86400.0

        # [5a] an ECG taken after the patient's first MACE is dropped
        if tte is not None and tte < 0:
            return None, None, None

        has_mace_1yr = tte is not None and 0.0 <= tte <= 365.0

        # [5b] an under-followed negative cannot be confirmed as a true 0
        days_followed = ((follow_up_end or DATA_CUTOFF) - ecg_date).days
        if not has_mace_1yr and days_followed < 365 and not died:
            return None, None, None

        return (1 if has_mace_1yr else 0), (
            None if tte is None else float(tte)), mace_type

    # ---- legacy Heidelberg rule: reproduce the published cohort exactly ------
    # Verified to reproduce dataset_summary.json (2,464 included / 417 positive)
    # EXACTLY on the current source data. Note the comparison is "strictly after"
    # (>) and NOT MIMIC's `>=`: an anchor falling ON the ECG date is not a future
    # event under this rule. ECGs left with no future anchor are labelled 0 when
    # follow-up permits, rather than excluded. Kept for reproducibility only.
    if label_rule == "strict":
        future = [(dt, ty) for dt, ty in anchors
                  if dt is not None and not pd.isna(dt) and dt.date() > ecg_date]
        if future:
            ev_dt, mace_type = min(future, key=lambda x: x[0])
            tte = (ev_dt.date() - ecg_date).days
            return (1 if tte <= 365 else 0), float(tte), mace_type
        if ((follow_up_end or DATA_CUTOFF) - ecg_date).days >= 365:
            return 0, None, None
        return None, None, None

    # ---- MIMIC rule ----------------------------------------------------------
    # NOT used for this external cohort (this is the internal MIMIC convention).
    # Retained so the MIMIC-trained arms can still be evaluated under their own
    # convention if required.
    deltas = [
        ((dt - ecg_datetime).total_seconds() / 86400.0, ty)
        for dt, ty in anchors
        if dt is not None and not pd.isna(dt)
    ]
    if not deltas:
        # Patient has no MACE anchor at all -> MIMIC labels 0 immediately, with
        # NO follow-up requirement.
        return 0, None, None

    future = [(d, ty) for d, ty in deltas if d >= 0]
    if not future:
        # Every anchor lies in the past: this ECG was taken AFTER the patient's
        # event. MIMIC returns -1. The training cohort contains no such record,
        # so it must not enter as a negative either.
        return None, None, None

    days_to_mace, mace_type = min(future, key=lambda x: x[0])

    # MIMIC's blind spot: an ECG taken within `exclude_hours` of a MACE anchor is
    # dropped, never labelled positive. The ECG immediately preceding an AMI
    # frequently already shows the evolving event.
    if days_to_mace * 86400.0 < max(0.0, float(exclude_hours)) * 3600.0:
        return None, None, None

    if days_to_mace <= 365.0:
        return 1, float(days_to_mace), mace_type
    return 0, float(days_to_mace), mace_type


# ---------------------------------------------------------------------------
# Main preparation function
# ---------------------------------------------------------------------------

def prepare_heidelberg_external_eval(
    data_dir: str,
    output_dir: str,
    ecg_selection: str = "earliest",
    label_rule: str = "heedb",
    exclude_hours_around_mace: float = EXCLUDE_HOURS_AROUND_MACE,
    quality_gate: str = "heedb",
) -> None:
    ecg_dir = os.path.join(data_dir, "EKGs")
    diagnosen_csv = os.path.join(data_dir, "04-Diagnosen.csv")
    demografie_csv = os.path.join(data_dir, "02-Demografie.csv")

    os.makedirs(output_dir, exist_ok=True)
    manifest_dir = os.path.join(output_dir, "test_manifest")
    labels_dir = os.path.join(output_dir, "test_labels")
    os.makedirs(manifest_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Parse all ECG filenames → select EARLIEST ECG per patient
    # ------------------------------------------------------------------
    print("Scanning ECG directory ...")
    all_dcm = [f for f in os.listdir(ecg_dir) if f.endswith(".dcm")]
    print(f"  Total DICOM files: {len(all_dcm)}")

    records = []
    for fname in all_dcm:
        parsed = _parse_ecg_filename(fname)
        if parsed is None:
            print(f"  WARNING: cannot parse filename: {fname}")
            continue
        pid_int, ecg_dt = parsed
        records.append({
            "pid": pid_int,
            "ecg_datetime": ecg_dt,
            "ecg_date": ecg_dt.date(),
            "dcm_path": os.path.join(ecg_dir, fname),
        })

    ecg_df = pd.DataFrame(records)
    print(f"  Parsed: {len(ecg_df)} records, {ecg_df['pid'].nunique()} unique patients")

    # ECG selection. The label rule below is already per-ECG (each ECG gets its
    # own 365-day window), so switching to ECG level needs only this change.
    #
    #   "earliest" (default) — one baseline ECG per patient. The published cohort;
    #                          kept as the default so nothing changes silently.
    #   "all"                — every ECG, matching how MIMIC (5.41 ECGs/patient),
    #                          HEEDB (5.67) and Emory (2.80) are built. A patient
    #                          can then contribute both positive and negative
    #                          samples at different ECG dates, which is correct for
    #                          an ECG-level analysis but REQUIRES patient-clustered
    #                          inference (resample patients, not rows).
    ecg_df = ecg_df.sort_values("ecg_datetime")
    if ecg_selection == "all":
        baseline = ecg_df.reset_index(drop=True)
        print(f"  ECGs kept (ECG-level, ALL per patient): {len(baseline)} "
              f"from {baseline['pid'].nunique()} patients "
              f"({len(baseline)/baseline['pid'].nunique():.2f} ECGs/patient)")
    else:
        baseline = ecg_df.groupby("pid", sort=False).first().reset_index()
        print(f"  Baseline ECGs (1 per patient): {len(baseline)}")

    # ------------------------------------------------------------------
    # 2. Build MACE event table
    # ------------------------------------------------------------------
    print("\nBuilding MACE event table ...")
    mace_events = _build_mace_events(diagnosen_csv, demografie_csv)

    # Patient-level death datetime lookup (MIMIC uses `deathtime`, a datetime)
    demo_full = pd.read_csv(
        demografie_csv,
        usecols=["pid", "deathdate_day", "deathdate_time"],
        dtype={"pid": int, "deathdate_day": str, "deathdate_time": str},
    )
    demo_full["death_datetime"] = _to_datetime(
        demo_full["deathdate_day"], demo_full["deathdate_time"]
    )
    death_lookup = (
        demo_full[demo_full["death_datetime"].notna()]
        .drop_duplicates(subset="pid")
        .set_index("pid")["death_datetime"]
        .to_dict()
    )
    print(f"  Patients with known death date: {len(death_lookup)}")

    # ------------------------------------------------------------------
    # 3. Compute labels for all baseline ECGs
    # ------------------------------------------------------------------
    # Per-patient set of MACE anchor dates (AMI / stroke / all-cause death), used to
    # reproduce MIMIC's "post-event ECG" exclusion. MIMIC builds `event_deltas_days`
    # from EVERY anchor and returns -1 when none is in the future, i.e. an ECG taken
    # after the patient's event is dropped rather than called negative.
    _ev = mace_events.dropna(subset=["mace_datetime"])
    events_by_pid: dict = {}
    for _p, _g in _ev.groupby("pid"):
        events_by_pid[_p] = list(zip(_g["mace_datetime"].tolist(),
                                     _g["mace_type"].tolist()))
    for _p, _d in death_lookup.items():
        if _d is not None:
            events_by_pid.setdefault(_p, []).append((_d, "AllCause_Death"))
    print(f"  Patients with >=1 MACE anchor: {len(events_by_pid)}")

    print("\nComputing 365-day MACE labels ...")
    baseline["label"] = None
    baseline["time_to_event_days"] = None
    baseline["mace_type"] = None

    n_excl_after_event = 0
    n_excl_followup = 0
    n_excl_blindspot = 0
    for idx, row in baseline.iterrows():
        pid = row["pid"]
        ecg_dt = row["ecg_datetime"]
        patient_anchors = events_by_pid.get(pid, [])
        death_dt = death_lookup.get(pid)
        died = death_dt is not None
        follow_up_end = (min(death_dt.date(), DATA_CUTOFF) if died
                         else DATA_CUTOFF)
        label, tte, mtype = _compute_label(
            ecg_dt, patient_anchors,
            label_rule=label_rule,
            exclude_hours=exclude_hours_around_mace,
            follow_up_end=follow_up_end,
            died=died,
        )
        if label is None:
            # Split the two exclusion reasons apart, for the log only.
            dated = [a for a, _ in patient_anchors
                     if a is not None and not pd.isna(a)]
            if label_rule == "heedb":
                if dated and min(dated) < ecg_dt:
                    n_excl_after_event += 1
                else:
                    n_excl_followup += 1
            else:
                if any((a - ecg_dt).total_seconds() / 86400.0 >= 0 for a in dated):
                    n_excl_blindspot += 1
                else:
                    n_excl_after_event += 1
        baseline.at[idx, "label"] = label
        baseline.at[idx, "time_to_event_days"] = tte
        baseline.at[idx, "mace_type"] = mtype
    print(f"  Excluded: ECG after the patient's first MACE : {n_excl_after_event}")
    print(f"  Excluded: under-followed negative (<365 d)   : {n_excl_followup}")
    if label_rule != "heedb":
        print(f"  Excluded: inside the {exclude_hours_around_mace:g}h blind spot "
              f"(MIMIC only): {n_excl_blindspot}")

    n_total = len(baseline)
    n_excluded = baseline["label"].isna().sum()
    eligible = baseline[baseline["label"].notna()].copy()
    eligible["label"] = eligible["label"].astype(int)

    n_pos = int((eligible["label"] == 1).sum())
    n_neg = int((eligible["label"] == 0).sum())

    print(f"  Total baseline ECGs:  {n_total}")
    print(f"  Excluded (insufficient follow-up, no MACE): {n_excluded}")
    print(f"  Included: {len(eligible)}  (positive={n_pos}, negative={n_neg})")
    print(f"  Positive rate: {n_pos / len(eligible) * 100:.2f}%")

    mace_type_counts = eligible[eligible["label"] == 1]["mace_type"].value_counts()
    print(f"\n  MACE event type breakdown (positives):\n{mace_type_counts.to_string()}")

    # ------------------------------------------------------------------
    # 4. Process ECGs
    # ------------------------------------------------------------------
    print("\nProcessing ECG DICOMs ...")
    manifest_lines = []
    metadata_rows = []
    labels = []
    n_failed = 0
    n_rejected_quality = 0
    # HEEDB/Emory by default, so this cohort is filtered like the other external
    # cohorts; MIMIC's gate is available for the MIMIC-side arms.
    _gate = _clean_ecg_heedb if quality_gate == "heedb" else _clean_ecg

    for idx, (_, row) in enumerate(eligible.iterrows()):
        if idx % 200 == 0:
            print(f"  {idx}/{len(eligible)} ...")

        dcm_path = row["dcm_path"]
        try:
            ecg = _read_dicom_ecg(dcm_path)
        except Exception as exc:
            n_failed += 1
            if n_failed <= 20:
                print(f"  WARNING: failed {dcm_path}: {exc}")
            continue

        # Quality gate: HEEDB/Emory flat-lead check by default, MIMIC's if asked.
        if not _gate(ecg):
            n_rejected_quality += 1
            if n_rejected_quality <= 20:
                print(f"  REJECTED ({quality_gate} quality gate): {dcm_path}")
            continue

        sample_name = f"sample_{idx:06d}.npy"
        sample_path = os.path.join(manifest_dir, sample_name)
        np.save(sample_path, ecg)

        fsize = os.path.getsize(sample_path)
        manifest_lines.append(f"{sample_name}\t{fsize}")
        labels.append(row["label"])
        metadata_rows.append({
            "sample_id": f"sample_{idx:06d}",
            "pid": row["pid"],
            "ecg_datetime": pd.Timestamp(row["ecg_datetime"]).isoformat(),
            "ecg_date": row["ecg_date"].isoformat(),
            "label": row["label"],
            "time_to_event_days": row["time_to_event_days"],
            "mace_type": row["mace_type"],
            "dcm_path": dcm_path,
        })

    if n_failed > 0:
        print(f"  Total failed ECG reads: {n_failed}")
    print(f"  Rejected by {quality_gate} quality gate: {n_rejected_quality}")

    # ------------------------------------------------------------------
    # 5. Write outputs
    # ------------------------------------------------------------------
    manifest_tsv = os.path.join(output_dir, "test.tsv")
    with open(manifest_tsv, "w") as f:
        f.write(manifest_dir + "\n")
        for line in manifest_lines:
            f.write(line + "\n")

    labels_array = np.array(labels, dtype=np.float32)
    np.save(os.path.join(labels_dir, "y.npy"), labels_array)

    n_pos_final = int(labels_array.sum())
    n_neg_final = int(len(labels_array) - n_pos_final)
    pos_weight = n_neg_final / (n_pos_final + 1e-8)
    with open(os.path.join(labels_dir, "pos_weight.txt"), "w") as f:
        f.write(str(pos_weight))
    pd.DataFrame({"name": ["MACE"], "idx": [0]}).to_csv(
        os.path.join(labels_dir, "label_def.csv"), index=False
    )

    pd.DataFrame(metadata_rows).to_csv(
        os.path.join(output_dir, "metadata.csv"), index=False
    )

    summary = {
        "data_dir": data_dir,
        "output_dir": output_dir,
        "generated_at": datetime.now().isoformat(),
        "data_cutoff": DATA_CUTOFF.isoformat(),
        "target_sr": TARGET_SR,
        "duration_s": TARGET_DURATION_S,
        "prediction_window_days": 365,
        "death_component": "all_cause",
        "ecg_selection": ("all_ecgs_per_patient" if ecg_selection == "all"
                          else "earliest_per_patient"),
        "label_rule": label_rule,
        "exclude_hours_around_mace": float(exclude_hours_around_mace),
        "datetime_resolution": (
            "full datetimes: (datum+zeit) and (deathdate_day+deathdate_time) "
            "compared against ecg_datetime"
        ),
        "quality_gate": (
            "HEEDB/Emory _check_no_flat_leads: require every lead range "
            ">= 0.001 mV"
            if quality_gate == "heedb" else
            f"MIMIC _clean_ecg: reject all-zero, std<{MIN_STD_MV:g}, "
            f"|x|>{MAX_ABS_MV:g} mV"
        ),
        "quality_gate_rule": quality_gate,
        "num_rejected_quality_gate": int(n_rejected_quality),
        "num_excluded_after_first_mace": int(n_excl_after_event),
        "num_excluded_insufficient_followup": int(n_excl_followup),
        "num_excluded_blind_spot": int(n_excl_blindspot),
        "ecg_format": "DICOM 1000Hz → resample 500Hz → mV (÷1000) → first 5s → float32 npy",
        "mace_icd_prefixes": list(MACE_ICD_PREFIXES),
        "excluded_sicherheit_codes": list(EXCLUDED_SICHERHEIT),
        "labeling_note": (
            "HEEDB/Emory parity (build_heedb_cohort.py / build_emory_cohort.py). "
            "anchor = min(earliest AMI/stroke, death) -> ONE anchor per patient "
            "(the FIRST event). EXCLUDED: ECGs after that anchor "
            "(Days_to_Event < 0) and under-followed negatives (Days_Followed "
            "< 365 with no death). label=1 if 0 <= Days_to_Event <= 365 "
            "(INCLUSIVE of 0, NO blind spot); else 0."
        ),
        "num_total_ecgs_in_dir": len(all_dcm),
        "num_patients_with_ecg": int(ecg_df["pid"].nunique()),
        "num_excluded_total": int(n_excluded),
        "num_samples": int(len(labels_array)),
        "num_positive": n_pos_final,
        "num_negative": n_neg_final,
        "positive_ratio": float(n_pos_final / len(labels_array)) if len(labels_array) else 0.0,
        "pos_weight": float(pos_weight),
        "num_failed_ecg_reads": n_failed,
    }
    with open(os.path.join(output_dir, "dataset_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nDone. Output: {output_dir}")
    print(f"  Samples written: {len(labels_array)}  (pos={n_pos_final}, neg={n_neg_final})")
    print(f"  Failed ECG reads: {n_failed}")
    print(f"  Rejected by quality gate ({quality_gate}): {n_rejected_quality}")
    print(f"  pos_weight: {pos_weight:.4f}")
    print(f"  manifest: {manifest_tsv}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare Heidelberg Cardiology cohort for external MACE validation"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="/prj/acribis/Study/exports/all_heidelberg_cardio/broad_consent_acribis",
        help="Root of Heidelberg export (contains EKGs/, 01-Faelle.csv, etc.)",
    )
    parser.add_argument(
        "--label_rule",
        type=str,
        choices=["heedb", "mimic", "strict"],
        default="heedb",
        help="'heedb' (DEFAULT) = the rule shared by build_heedb_cohort.py and "
             "build_emory_cohort.py, so this external cohort is labelled "
             "identically to the other external cohorts: one anchor per patient "
             "(the FIRST AMI/stroke/death), drop ECGs after it, label 1 if "
             "0 <= Days_to_Event <= 365 (inclusive of 0, NO blind spot), and "
             "drop under-followed negatives (<365 d). 'mimic' = the INTERNAL "
             "MIMIC convention (24 h blind spot, no follow-up requirement); "
             "kept only for MIMIC-side arms. 'strict' = the original published "
             "Heidelberg rule, for reproducibility.",
    )
    parser.add_argument(
        "--quality_gate",
        type=str,
        choices=["heedb", "mimic"],
        default="heedb",
        help="'heedb' (DEFAULT) = HEEDB/Emory flat-lead check (per-lead range "
             ">= 0.001 mV), matching the other external cohorts. 'mimic' = "
             "MIMIC's _clean_ecg (all-zero, std < 1e-4, |x| > 5 mV).",
    )
    parser.add_argument(
        "--ecg_selection",
        type=str,
        choices=["earliest", "all"],
        default="earliest",
        help="'earliest' (default) = one baseline ECG per patient, the published "
             "cohort. 'all' = every ECG (ECG-level, the unit of analysis used by "
             "MIMIC/HEEDB/Emory); this REQUIRES patient-clustered inference "
             "downstream.",
    )
    parser.add_argument(
        "--exclude_hours_around_mace",
        type=float,
        default=EXCLUDE_HOURS_AROUND_MACE,
        help="MIMIC-only: exclude ECGs within this many hours before a MACE "
             "anchor. Ignored unless --label_rule mimic, because the HEEDB/Emory "
             "rule has NO blind spot.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/prj/acribis/ecg_mace_prediction/data/heidelberg_external_eval",
        help="Output directory for fairseq-signals formatted dataset",
    )
    args = parser.parse_args()
    prepare_heidelberg_external_eval(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        ecg_selection=args.ecg_selection,
        label_rule=args.label_rule,
        exclude_hours_around_mace=args.exclude_hours_around_mace,
        quality_gate=args.quality_gate,
    )


if __name__ == "__main__":
    main()
