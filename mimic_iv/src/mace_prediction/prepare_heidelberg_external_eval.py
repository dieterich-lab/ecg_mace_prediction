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
ONE ECG per patient: the chronologically EARLIEST ECG in the dataset.
This mirrors the DZHK baseline-ECG approach.

Labeling for 365-day horizon
-----------------------------
  follow_up_end  = min(death_date, DATA_CUTOFF)        [DATA_CUTOFF = 2026-03-30]
  time_to_event  = earliest MACE date strictly after ecg_date − ecg_date (days)

  label = 1    if time_to_event ≤ 365 days
  label = 0    if time_to_event > 365 days              (event outside window)
               OR (no MACE AND follow_up_end − ecg_date ≥ 365 days)
  label = None (exclude)  otherwise  (insufficient follow-up AND no MACE)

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


def _build_mace_events(diagnosen_csv: str, demografie_csv: str) -> pd.DataFrame:
    """Return DataFrame of (pid, mace_date, mace_type) for all known MACE events.

    One row per (patient, event).
    """
    rows = []

    # --- AMI / Stroke from 04-Diagnosen.csv ---
    print("  Loading 04-Diagnosen.csv ...")
    diag = pd.read_csv(
        diagnosen_csv,
        usecols=["pid", "icd10_code", "sicherheit", "datum"],
        dtype={"pid": int, "icd10_code": str, "sicherheit": str, "datum": str},
    )
    # Drop explicit exclusion diagnoses
    diag = diag[~diag["sicherheit"].isin(EXCLUDED_SICHERHEIT)].copy()
    # Keep only MACE codes with a valid date
    mace_mask = diag["icd10_code"].notna() & diag["icd10_code"].str.startswith(MACE_ICD_PREFIXES)
    diag_mace = diag[mace_mask & diag["datum"].notna()].copy()
    diag_mace["mace_date"] = pd.to_datetime(diag_mace["datum"], errors="coerce").dt.date
    diag_mace = diag_mace[diag_mace["mace_date"].notna()].copy()

    # Classify event type
    def _classify(code: str) -> str:
        if code.startswith(("I21", "I22")):
            return "AMI"
        return "Stroke"

    diag_mace["mace_type"] = diag_mace["icd10_code"].apply(_classify)
    for _, row in diag_mace[["pid", "mace_date", "mace_type"]].iterrows():
        rows.append({"pid": row["pid"], "mace_date": row["mace_date"],
                     "mace_type": row["mace_type"]})

    print(f"    MACE diagnoses (AMI/Stroke): {len(diag_mace)}")

    # --- All-cause death from 02-Demografie.csv ---
    print("  Loading 02-Demografie.csv ...")
    demo = pd.read_csv(
        demografie_csv,
        usecols=["pid", "deathdate_day"],
        dtype={"pid": int, "deathdate_day": str},
    )
    demo = demo[demo["deathdate_day"].notna() & (demo["deathdate_day"] != "")].copy()
    demo["mace_date"] = pd.to_datetime(demo["deathdate_day"], errors="coerce").dt.date
    demo = demo[demo["mace_date"].notna()].drop_duplicates(subset="pid")
    for _, row in demo[["pid", "mace_date"]].iterrows():
        rows.append({"pid": row["pid"], "mace_date": row["mace_date"],
                     "mace_type": "AllCause_Death"})

    print(f"    Death records: {len(demo)}")

    mace_df = pd.DataFrame(rows)
    print(f"  Total MACE event records: {len(mace_df)}")
    return mace_df


def _compute_label(
    ecg_date: date,
    pid: int,
    mace_events: pd.DataFrame,
    death_date: date | None,
) -> tuple[int | None, float | None, str | None]:
    """Compute 365-day MACE label for a single ECG.

    Returns (label, time_to_event_days, mace_type_or_None).
    label=None means exclude this sample.
    """
    follow_up_end = min(death_date, DATA_CUTOFF) if death_date else DATA_CUTOFF
    follow_up_days = (follow_up_end - ecg_date).days

    # Events for this patient STRICTLY AFTER the ECG date
    pid_events = mace_events[
        (mace_events["pid"] == pid) & (mace_events["mace_date"] > ecg_date)
    ]

    if len(pid_events) > 0:
        earliest_idx = pid_events["mace_date"].idxmin()
        earliest_event = pid_events.loc[earliest_idx]
        tte = (earliest_event["mace_date"] - ecg_date).days
        mace_type = earliest_event["mace_type"]
        if tte <= 365:
            return 1, float(tte), mace_type
        else:
            # Event after the window → confirmed event-free for 365d
            return 0, float(tte), mace_type
    else:
        # No MACE event after ECG date
        if follow_up_days >= 365:
            return 0, None, None
        else:
            # Not enough follow-up to confirm event-free status
            return None, None, None


# ---------------------------------------------------------------------------
# Main preparation function
# ---------------------------------------------------------------------------

def prepare_heidelberg_external_eval(
    data_dir: str,
    output_dir: str,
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

    # Earliest ECG per patient
    ecg_df = ecg_df.sort_values("ecg_datetime")
    baseline = ecg_df.groupby("pid", sort=False).first().reset_index()
    print(f"  Baseline ECGs (1 per patient): {len(baseline)}")

    # ------------------------------------------------------------------
    # 2. Build MACE event table
    # ------------------------------------------------------------------
    print("\nBuilding MACE event table ...")
    mace_events = _build_mace_events(diagnosen_csv, demografie_csv)

    # Patient-level death date lookup
    demo_full = pd.read_csv(
        demografie_csv,
        usecols=["pid", "deathdate_day"],
        dtype={"pid": int, "deathdate_day": str},
    )
    demo_full["death_date"] = pd.to_datetime(
        demo_full["deathdate_day"], errors="coerce"
    ).dt.date
    death_lookup = (
        demo_full[demo_full["death_date"].notna()]
        .drop_duplicates(subset="pid")
        .set_index("pid")["death_date"]
        .to_dict()
    )
    print(f"  Patients with known death date: {len(death_lookup)}")

    # ------------------------------------------------------------------
    # 3. Compute labels for all baseline ECGs
    # ------------------------------------------------------------------
    print("\nComputing 365-day MACE labels ...")
    baseline["label"] = None
    baseline["time_to_event_days"] = None
    baseline["mace_type"] = None

    for idx, row in baseline.iterrows():
        pid = row["pid"]
        ecg_date = row["ecg_date"]
        death_date = death_lookup.get(pid, None)
        label, tte, mtype = _compute_label(ecg_date, pid, mace_events, death_date)
        baseline.at[idx, "label"] = label
        baseline.at[idx, "time_to_event_days"] = tte
        baseline.at[idx, "mace_type"] = mtype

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

    for idx, (_, row) in enumerate(eligible.iterrows()):
        if idx % 200 == 0:
            print(f"  {idx}/{len(eligible)} ...")

        dcm_path = row["dcm_path"]
        try:
            ecg = _read_dicom_ecg(dcm_path)
            sample_name = f"sample_{idx:06d}.npy"
            sample_path = os.path.join(manifest_dir, sample_name)
            np.save(sample_path, ecg)

            fsize = os.path.getsize(sample_path)
            manifest_lines.append(f"{sample_name}\t{fsize}")
            labels.append(row["label"])
            metadata_rows.append({
                "sample_id": f"sample_{idx:06d}",
                "pid": row["pid"],
                "ecg_datetime": row["ecg_datetime"].isoformat(),
                "ecg_date": row["ecg_date"].isoformat(),
                "label": row["label"],
                "time_to_event_days": row["time_to_event_days"],
                "mace_type": row["mace_type"],
                "dcm_path": dcm_path,
            })
        except Exception as exc:
            n_failed += 1
            if n_failed <= 20:
                print(f"  WARNING: failed {dcm_path}: {exc}")

    if n_failed > 0:
        print(f"  Total failed ECG reads: {n_failed}")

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
        "ecg_selection": "earliest_per_patient",
        "ecg_format": "DICOM 1000Hz → resample 500Hz → mV (÷1000) → first 5s → float32 npy",
        "mace_icd_prefixes": list(MACE_ICD_PREFIXES),
        "excluded_sicherheit_codes": list(EXCLUDED_SICHERHEIT),
        "labeling_note": (
            "label=1: MACE event within 365d of ECG; "
            "label=0: MACE event after 365d OR (no MACE AND follow_up>=365d); "
            "excluded: no MACE AND follow_up<365d. "
            "follow_up_end = min(death_date, DATA_CUTOFF)."
        ),
        "num_total_ecgs_in_dir": len(all_dcm),
        "num_patients_with_ecg": int(ecg_df["pid"].nunique()),
        "num_patients_excluded_insufficient_followup": int(n_excluded),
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
        default="/prj/acribis/Study/exports/all_heidelberg_cardio/Teillieferung1",
        help="Root of Heidelberg export (contains EKGs/, 01-Faelle.csv, etc.)",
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
    )


if __name__ == "__main__":
    main()
