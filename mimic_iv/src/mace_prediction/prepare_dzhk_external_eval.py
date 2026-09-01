#!/usr/bin/env python3
"""Prepare DZHK cohort for external validation of the 365-day all-cause MACE model.

Input
-----
- dzhk_mace_cohort.csv  : cohort file with ECG paths, MACE labels, follow-up info
- DICOM .dcm files       : one per subject at ecg_baseline_paths

Output (fairseq-signals format, same as MIMIC pipeline)
--------------------------------------------------------
<output_dir>/
    test_manifest/           .npy ECG arrays  (12 leads x 2500 samples, float32, mV)
    test.tsv                 manifest TSV (manifest_dir header + filename<TAB>filesize)
    test_labels/
        y.npy                float32 binary labels
        pos_weight.txt       neg/pos ratio
        label_def.csv
    metadata.csv             per-sample metadata for downstream analysis
    dataset_summary.json

Labeling rules for 365d horizon (select with --labeling, default: strict)
--------------------------------------------------------------------------
STRICT (default — reproduces the abstract/published external-validation numbers):
  label=1  : mace_365 == 1
  label=0  : mace_365 == 0
             OR (mace_event==True AND time_to_event_days > 365)   ← event after window
  excluded : mace_365 NaN and not the above (censored <365d, no MACE)
             OR negative time_to_event_days (pre-baseline MACE)
             OR MACE event with unknown/ambiguous timing
  ⇒ negatives require ≥365d known follow-up (DZHK → N≈995, Heidelberg → N≈2464).

DZHK-STYLE (--labeling dzhk_style):
  Same as strict except: no MACE event recorded → label 0 regardless of
  follow-up duration (mirrors MIMIC training-cohort logic; no minimum window).
  ⇒ DZHK → N≈1651, Heidelberg → N≈3060.

ECG processing
--------------
DICOM → raw int16 × sensitivity(µV) → ÷1000 → mV → first 2500 samples (5 s @ 500 Hz) → float32
No per-sample normalisation applied here; the fairseq-signals task handles it at runtime
using the MIMIC training stats (mean_path / std_path in the config).
"""

import argparse
import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import pydicom
import scipy.signal


EXPECTED_LEAD_ORDER = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
TARGET_SR = 500
TARGET_DURATION_S = 5
TARGET_SAMPLES = TARGET_SR * TARGET_DURATION_S  # 2500


def _read_dicom_ecg(dcm_path: str) -> np.ndarray:
    """Read a DICOM ECG file and return (12, 2500) float32 array in mV.

    Raises ValueError on missing/incompatible data.
    """
    dcm = pydicom.dcmread(dcm_path)
    ws = dcm.WaveformSequence[0]

    fs = int(float(ws.SamplingFrequency))
    n_channels = int(ws.NumberOfWaveformChannels)
    n_samples = int(ws.NumberOfWaveformSamples)

    if n_channels < 12:
        raise ValueError(f"Expected ≥12 channels, got {n_channels}: {dcm_path}")

    # Raw int16 waveform → (n_samples, n_channels)
    raw = np.frombuffer(ws.WaveformData, dtype=np.int16).reshape(n_samples, n_channels)
    raw = raw.T.astype(np.float32)  # (n_channels, n_samples)

    # Apply per-channel sensitivity to get µV
    sensitivities = np.array(
        [float(ch.ChannelSensitivity) for ch in ws.ChannelDefinitionSequence[:n_channels]],
        dtype=np.float32,
    )
    raw = raw * sensitivities[:, None]  # → µV

    # Convert µV → mV
    raw = raw / 1000.0

    # Reorder to expected lead order
    # CodeMeaning may be "Lead I" or "I" depending on device — normalise by
    # stripping a leading "Lead " prefix (case-insensitive) so both work.
    def _normalise_lead_name(name: str) -> str:
        name = name.strip()
        if name.lower().startswith("lead "):
            name = name[5:].strip()
        return name

    ch_labels = [
        _normalise_lead_name(ch.ChannelSourceSequence[0].get("CodeMeaning", ""))
        for ch in ws.ChannelDefinitionSequence[:n_channels]
    ]
    label_to_idx = {lbl: i for i, lbl in enumerate(ch_labels)}
    missing = [l for l in EXPECTED_LEAD_ORDER if l not in label_to_idx]
    if missing:
        raise ValueError(f"Missing leads {missing} in {dcm_path}. Available: {ch_labels}")
    reorder = [label_to_idx[l] for l in EXPECTED_LEAD_ORDER]
    raw = raw[reorder, :]  # (12, n_samples)

    # Resample if necessary (should already be 500 Hz for DZHK, but be safe)
    if fs != TARGET_SR:
        n_target = int(round(raw.shape[1] * TARGET_SR / fs))
        raw = scipy.signal.resample(raw, n_target, axis=1).astype(np.float32)

    # Trim to TARGET_SAMPLES (first 5 s); pad with zeros if shorter
    if raw.shape[1] >= TARGET_SAMPLES:
        raw = raw[:, :TARGET_SAMPLES]
    else:
        pad = TARGET_SAMPLES - raw.shape[1]
        raw = np.pad(raw, ((0, 0), (0, pad)), mode="constant", constant_values=0.0)

    return raw.astype(np.float32)


def _derive_label_strict(row: pd.Series) -> int | None:
    """Return 0, 1, or None (exclude) using STRICT labeling.

    Negatives require ≥365 days of known follow-up. This is the rule used for
    the abstract/published external-validation numbers (DZHK N=995, 47 pos;
    Heidelberg N=2464, 417 pos):

      label=1  : earliest future MACE event within 365 days of the ECG
      label=0  : MACE event confirmed to be > 365 days away
                 OR no MACE event AND follow-up known for ≥365 days
      exclude  : censored before 365 days with no MACE event (ambiguous)
                 OR pre-baseline MACE (negative time_to_event)
                 OR MACE event with unknown/ambiguous timing
    """
    # Exclude pre-baseline MACE (negative time_to_event)
    tte = row.get("time_to_event_days")
    if pd.notna(tte) and float(tte) < 0:
        return None

    mace_365 = row.get("mace_365")
    if pd.notna(mace_365):
        return int(mace_365)

    # mace_365 is NaN — try to recover a definitive label.
    mace_event = bool(row.get("mace_event", False))

    if mace_event:
        if pd.notna(tte) and float(tte) > 365:
            return 0  # event confirmed outside the window → negative
        # Event detected but timing is unknown/ambiguous → cannot assign label
        return None

    # No MACE event and no definitive mace_365 → censored before 365d → exclude.
    return None


def _derive_label_dzhk_style(row: pd.Series) -> int | None:
    """Return 0, 1, or None (exclude) using DZHK-style labeling.

    Identical to strict except that a subject with no recorded MACE event is
    labeled 0 regardless of observed follow-up duration (mirrors the MIMIC
    training-cohort logic, which requires no minimum observation window).
    """
    # Exclude pre-baseline MACE (negative time_to_event)
    tte = row.get("time_to_event_days")
    if pd.notna(tte) and float(tte) < 0:
        return None

    mace_365 = row.get("mace_365")
    if pd.notna(mace_365):
        return int(mace_365)

    # mace_365 is NaN — try to recover a definitive label.
    mace_event = bool(row.get("mace_event", False))

    if mace_event:
        if pd.notna(tte) and float(tte) > 365:
            return 0  # event confirmed outside the window → negative
        # Event detected but timing is unknown/ambiguous → cannot assign label
        return None

    # No MACE event detected at all → label=0 (no minimum follow-up required).
    return 0


def prepare_dzhk_external_eval(
    cohort_csv: str,
    output_dir: str,
    labeling: str = "strict",
) -> None:
    if labeling == "strict":
        derive = _derive_label_strict
    elif labeling == "dzhk_style":
        derive = _derive_label_dzhk_style
    else:
        raise ValueError(f"Unknown labeling rule: {labeling!r} (choose 'strict' or 'dzhk_style')")

    # Normalise to an absolute path so the manifest header in test.tsv is
    # absolute. fairseq/hydra changes the working directory at runtime, and a
    # relative manifest path would then fail with FileNotFoundError.
    output_dir = os.path.abspath(output_dir)

    os.makedirs(output_dir, exist_ok=True)
    manifest_dir = os.path.join(output_dir, "test_manifest")
    labels_dir = os.path.join(output_dir, "test_labels")
    os.makedirs(manifest_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)

    print(f"Loading DZHK cohort: {cohort_csv}")
    df = pd.read_csv(cohort_csv, sep=";")
    print(f"  Total records: {len(df)}")

    # Keep only records with an available ECG file
    eligible = df[
        (df["ecg_baseline_available"] == True) &
        df["ecg_baseline_paths"].notna() &
        (df["ecg_baseline_paths"] != "")
    ].copy()
    print(f"  ECG available: {len(eligible)}")

    # Derive labels and mark exclusions
    eligible["_label"] = eligible.apply(derive, axis=1)
    excluded = eligible["_label"].isna()
    print(f"  Excluded (censored / pre-baseline MACE): {excluded.sum()}")
    eligible = eligible[~excluded].copy()
    eligible["_label"] = eligible["_label"].astype(int)

    n_pos = int((eligible["_label"] == 1).sum())
    n_neg = int((eligible["_label"] == 0).sum())
    print(f"  Included: {len(eligible)}  (positive={n_pos}, negative={n_neg})")
    print(f"  Positive rate: {n_pos/len(eligible)*100:.2f}%")

    # Process ECGs
    manifest_lines = []
    metadata_rows = []
    labels = []
    n_failed = 0

    for idx, (_, row) in enumerate(eligible.iterrows()):
        if idx % 100 == 0:
            print(f"  Processing {idx}/{len(eligible)}...")

        # Some entries list multiple paths separated by ";"; take the first.
        raw_path = str(row["ecg_baseline_paths"]).strip()
        dcm_path = raw_path.split(";")[0].strip()
        try:
            ecg = _read_dicom_ecg(dcm_path)
            sample_name = f"sample_{idx:06d}.npy"
            sample_path = os.path.join(manifest_dir, sample_name)
            np.save(sample_path, ecg)

            fsize = os.path.getsize(sample_path)
            manifest_lines.append(f"{sample_name}\t{fsize}")
            labels.append(row["_label"])
            metadata_rows.append({
                "sample_id": f"sample_{idx:06d}",
                "export_id": row["export"],
                "studien_id": row["StudienID"],
                "zentrum_id": row["ZentrumsID"],
                "baseline_date": row["baseline_date"],
                "mace_365": row.get("mace_365"),
                "mace_event": row.get("mace_event"),
                "mace_type": row.get("mace_type"),
                "time_to_event_days": row.get("time_to_event_days"),
                "label": row["_label"],
                "dcm_path": dcm_path,
            })
        except Exception as exc:
            n_failed += 1
            if n_failed <= 10:
                print(f"  WARNING: failed {dcm_path}: {exc}")
            labels_placeholder = None  # will be skipped

    if n_failed > 0:
        print(f"  Total failed ECGs: {n_failed}")

    # Write manifest TSV
    manifest_tsv = os.path.join(output_dir, "test.tsv")
    with open(manifest_tsv, "w") as f:
        f.write(manifest_dir + "\n")
        for line in manifest_lines:
            f.write(line + "\n")

    # Write labels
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

    # Write metadata
    pd.DataFrame(metadata_rows).to_csv(
        os.path.join(output_dir, "metadata.csv"), index=False
    )

    # Write dataset summary
    summary = {
        "cohort_csv": cohort_csv,
        "output_dir": output_dir,
        "generated_at": datetime.now().isoformat(),
        "target_sr": TARGET_SR,
        "duration_s": TARGET_DURATION_S,
        "prediction_window_days": 365,
        "death_component": "all_cause",
        "ecg_format": "DICOM → mV (÷1000) → first 5s → float32 npy",
        "labeling": labeling,
        "note": (
            "Normalization applied at runtime using MIMIC training stats. "
            "Labeling rule: "
            + ("strict — negatives require >=365d known follow-up"
               if labeling == "strict" else
               "dzhk_style — no minimum follow-up for negatives")
        ),
        "num_samples": int(len(labels_array)),
        "num_positive": n_pos_final,
        "num_negative": n_neg_final,
        "positive_ratio": float(n_pos_final / len(labels_array)) if len(labels_array) else 0.0,
        "pos_weight": float(pos_weight),
        "num_failed_ecg": n_failed,
    }
    with open(os.path.join(output_dir, "dataset_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nDone. Output: {output_dir}")
    print(f"  Samples: {len(labels_array)}  (pos={n_pos_final}, neg={n_neg_final})")
    print(f"  pos_weight: {pos_weight:.4f}")
    print(f"  manifest: {manifest_tsv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare DZHK cohort for external MACE validation")
    parser.add_argument(
        "--cohort_csv",
        type=str,
        default="/beegfs/homes/shegde/dzhk_acribis/dzhk_mace_cohort_old.csv",
        help="Path to DZHK cohort CSV (semicolon-separated). "
             "The *_old.csv file is the abstract cohort (strict → N=995, 47 pos).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/prj/acribis/ecg_mace_prediction/data/dzhk_external_eval",
        help="Output directory for fairseq-signals formatted data",
    )
    parser.add_argument(
        "--labeling",
        type=str,
        choices=["strict", "dzhk_style"],
        default="strict",
        help="Labeling rule: 'strict' (default, reproduces abstract; negatives "
             "require >=365d follow-up) or 'dzhk_style' (no minimum follow-up).",
    )
    args = parser.parse_args()
    prepare_dzhk_external_eval(
        cohort_csv=args.cohort_csv,
        output_dir=args.output_dir,
        labeling=args.labeling,
    )


if __name__ == "__main__":
    main()
