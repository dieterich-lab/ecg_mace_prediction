#!/usr/bin/env python3
"""
Prepare labeled MIMIC-IV ECG data for fairseq-signals finetuning.

This script:
1. Loads admission-level MACE labels from mimic_iv/mimic_mace_cohort.csv
2. Converts them to subject-level labels (max mace_label per subject)
3. Loads MIMIC ECG records from record_list.csv
4. Keeps only records whose subject_id exists in the cohort labels
5. Performs stratified train/val/test split
6. Reads WFDB ECG signals from .dat/.hea, normalizes length/sample-rate, and saves .npy
7. Writes fairseq-signals manifests and label files
"""

import os
import sys
import json
import argparse
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import scipy.signal
import wfdb
from sklearn.model_selection import train_test_split


EXPECTED_LEAD_ORDER = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def _resolve_record_stem(files_root: str, path_value: str, file_name: str) -> str:
    """Resolve WFDB record stem path (without extension) from record_list values."""
    if pd.notna(path_value):
        rel_path = str(path_value).strip()
        if rel_path.startswith("files/"):
            rel_path = rel_path[len("files/") :]
        return os.path.join(files_root, rel_path)

    return os.path.join(files_root, str(file_name))


def _load_and_standardize_ecg(record_stem: str, target_sr: int, duration: int) -> np.ndarray:
    """Read WFDB record and return ECG array with shape (num_leads, target_sr * duration)."""
    signal, fields = wfdb.rdsamp(record_stem)
    if signal is None:
        raise ValueError(f"Empty ECG signal for record: {record_stem}")

    # WFDB returns (num_samples, num_leads). Convert to (num_leads, num_samples).
    ecg = np.asarray(signal, dtype=np.float32).T
    ecg = np.nan_to_num(ecg, nan=0.0, posinf=0.0, neginf=0.0)

    sig_names = fields.get("sig_name", [])
    if not sig_names:
        raise ValueError(f"Missing sig_name metadata for record: {record_stem}")

    lead_to_idx = {str(name): idx for idx, name in enumerate(sig_names)}
    missing_leads = [lead for lead in EXPECTED_LEAD_ORDER if lead not in lead_to_idx]
    if missing_leads:
        raise ValueError(f"Record missing expected leads {missing_leads}: {record_stem}")

    reorder_idx = [lead_to_idx[lead] for lead in EXPECTED_LEAD_ORDER]
    ecg = ecg[reorder_idx, :]

    fs = int(round(float(fields.get("fs", target_sr))))
    if fs != target_sr:
        num_target = int(round(ecg.shape[1] * (target_sr / fs)))
        ecg = scipy.signal.resample(ecg, num_target, axis=1).astype(np.float32)

    num_samples_needed = target_sr * duration
    if ecg.shape[1] > num_samples_needed:
        ecg = ecg[:, :num_samples_needed]
    elif ecg.shape[1] < num_samples_needed:
        pad_size = num_samples_needed - ecg.shape[1]
        ecg = np.pad(ecg, ((0, 0), (0, pad_size)), mode="constant", constant_values=0)

    return ecg.astype(np.float32)


def _clean_ecg(ecg: np.ndarray) -> bool:
    """Clean ECG signal by removing all-zero, constant, and extreme-value signals."""
    if ecg is None or ecg.size == 0:
        return False

    # Remove all-zero signals
    if np.all(ecg == 0):
        return False

    # Remove constant signals (std < 1e-4)
    if ecg.std() < 1e-4:
        return False

    # Remove signals with |value| > 5 mV (likely artifact)
    if np.any(np.abs(ecg) > 5):
        return False

    return True


def create_split_artifacts(
    split_df: pd.DataFrame,
    split: str,
    output_dir: str,
    files_root: str,
    target_sr: int,
    duration: int,
) -> Dict:
    """Create manifest, labels, and metadata for one split."""
    print(f"\nProcessing {split} split...")
    print(f"Input records: {len(split_df)}")

    manifest_dir = os.path.join(output_dir, f"{split}_manifest")
    labels_dir = os.path.join(output_dir, f"{split}_labels")
    os.makedirs(manifest_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)

    manifest_file = os.path.join(output_dir, f"{split}.tsv")
    metadata_file = os.path.join(output_dir, f"{split}_metadata.csv")

    manifest_lines = []
    metadata_rows = []
    labels = []
    num_failed = 0
    sample_idx = 0

    for i, row in enumerate(split_df.itertuples(index=False)):
        if i % 1000 == 0:
            print(f"  Processing sample {i}/{len(split_df)}")

        try:
            record_stem = _resolve_record_stem(files_root, getattr(row, "path", None), row.file_name)
            ecg = _load_and_standardize_ecg(record_stem, target_sr=target_sr, duration=duration)

            # =====================
            # Basic ECG cleaning (documented):
            #   - Remove all-zero signals
            #   - Remove constant signals (std < 1e-4)
            #   - Remove signals with |value| > 5 mV (likely artifact)
            # =====================
            if not _clean_ecg(ecg):
                num_failed += 1
                if num_failed <= 10:
                    print(f"  Skipped (cleaning): study_id={row.study_id}, file={record_stem}")
                continue

            sample_filename = f"sample_{sample_idx:06d}.npy"
            sample_path = os.path.join(manifest_dir, sample_filename)
            np.save(sample_path, ecg)

            manifest_lines.append(f"{sample_filename}\t{os.path.getsize(sample_path)}")
            labels.append(int(row.mace))
            metadata_rows.append(
                {
                    "sample_id": f"sample_{sample_idx:06d}",
                    "subject_id": int(row.subject_id),
                    "study_id": int(row.study_id),
                    "ecg_time": str(row.ecg_time),
                    "record_stem": record_stem,
                    "mace": int(row.mace),
                }
            )
            sample_idx += 1
        except Exception as exc:
            num_failed += 1
            if num_failed <= 10:
                print(f"  Warning: failed record study_id={row.study_id}: {exc}")

    with open(manifest_file, "w") as f:
        f.write(manifest_dir + "\n")
        for line in manifest_lines:
            f.write(line + "\n")

    labels_array = np.array(labels, dtype=np.float32)
    label_file = os.path.join(labels_dir, "y.npy")
    np.save(label_file, labels_array)

    label_def_file = os.path.join(labels_dir, "label_def.csv")
    pd.DataFrame({"name": ["MACE"], "idx": [0]}).to_csv(label_def_file, index=False)

    num_pos = int(np.sum(labels_array))
    num_neg = int(len(labels_array) - num_pos)
    pos_weight = num_neg / (num_pos + 1e-8)
    pos_weight_file = os.path.join(labels_dir, "pos_weight.txt")
    with open(pos_weight_file, "w") as f:
        f.write(str(pos_weight))

    pd.DataFrame(metadata_rows).to_csv(metadata_file, index=False)

    print(f"Created {len(labels_array)} samples for {split} split (failed: {num_failed})")

    return {
        "split": split,
        "num_samples": int(len(labels_array)),
        "num_positive": num_pos,
        "num_negative": num_neg,
        "positive_ratio": float(num_pos / len(labels_array)) if len(labels_array) else 0.0,
        "num_failed": int(num_failed),
        "manifest_file": manifest_file,
        "labels_dir": labels_dir,
        "metadata_file": metadata_file,
    }


def _build_subject_level_splits(
    labeled_records: pd.DataFrame,
    random_state: int,
    split_trials: int,
) -> Tuple[pd.Series, pd.Series, pd.Series, Dict]:
    """Build subject-level splits and pick the seed with closest ECG-level prevalence across splits."""
    unique_subjects = (
        labeled_records.groupby("subject_id", as_index=False)["mace"].max().rename(columns={"mace": "subject_mace"})
    )
    subject_indices = np.arange(len(unique_subjects))
    subject_labels = unique_subjects["subject_mace"].values
    target_ratio = float(labeled_records["mace"].mean())

    best = None
    split_trials = max(1, int(split_trials))

    for offset in range(split_trials):
        seed = int(random_state + offset)
        try:
            train_subj_idx, temp_subj_idx = train_test_split(
                subject_indices,
                test_size=0.3,
                random_state=seed,
                stratify=subject_labels,
            )
            val_subj_idx, test_subj_idx = train_test_split(
                temp_subj_idx,
                test_size=0.5,
                random_state=seed,
                stratify=subject_labels[temp_subj_idx],
            )
        except ValueError:
            continue

        train_subjects = unique_subjects.iloc[train_subj_idx]["subject_id"]
        val_subjects = unique_subjects.iloc[val_subj_idx]["subject_id"]
        test_subjects = unique_subjects.iloc[test_subj_idx]["subject_id"]

        split_frames = {
            "train": labeled_records[labeled_records["subject_id"].isin(train_subjects)],
            "val": labeled_records[labeled_records["subject_id"].isin(val_subjects)],
            "test": labeled_records[labeled_records["subject_id"].isin(test_subjects)],
        }

        split_ratios = {k: float(v["mace"].mean()) if len(v) else 0.0 for k, v in split_frames.items()}
        max_abs_dev = max(abs(r - target_ratio) for r in split_ratios.values())
        spread = max(split_ratios.values()) - min(split_ratios.values())

        candidate = {
            "seed": seed,
            "train_subjects": train_subjects,
            "val_subjects": val_subjects,
            "test_subjects": test_subjects,
            "split_ratios": split_ratios,
            "target_ratio": target_ratio,
            "max_abs_dev": float(max_abs_dev),
            "ratio_spread": float(spread),
        }

        if best is None:
            best = candidate
        else:
            if (candidate["max_abs_dev"], candidate["ratio_spread"]) < (best["max_abs_dev"], best["ratio_spread"]):
                best = candidate

    if best is None:
        raise RuntimeError("Could not build stratified subject-level split. Check class counts per subject.")

    diagnostics = {
        "selected_seed": best["seed"],
        "target_ecg_positive_ratio": best["target_ratio"],
        "split_ecg_positive_ratios": best["split_ratios"],
        "max_abs_deviation_from_target": best["max_abs_dev"],
        "ratio_spread": best["ratio_spread"],
        "trials_attempted": split_trials,
    }

    return best["train_subjects"], best["val_subjects"], best["test_subjects"], diagnostics


def prepare_mimic_mace_data(
    cohort_csv: str,
    record_list_csv: str,
    files_root: str,
    output_dir: str,
    target_sr: int,
    duration: int,
    random_state: int,
    max_records: int,
    split_trials: int,
    prediction_window_days: float = 365.0,
    exclude_hours_around_mace: float = 24.0,
    death_component: str = "cv",
) -> Dict:
    """Main entry point for preparing labeled MIMIC ECG data."""
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(cohort_csv):
        print(f"Error: cohort CSV not found: {cohort_csv}")
        sys.exit(1)
    if not os.path.exists(record_list_csv):
        print(f"Error: record_list CSV not found: {record_list_csv}")
        sys.exit(1)
    if not os.path.exists(files_root):
        print(f"Error: files root not found: {files_root}")
        sys.exit(1)

    print("Loading admission-level MACE cohort...")
    cohort_df = pd.read_csv(cohort_csv)
    # Require admission windows and event typing from the cohort.
    required_cohort_cols = {"subject_id", "mace_label", "admittime", "dischtime", "deathtime", "mace_type"}
    if not required_cohort_cols.issubset(cohort_df.columns):
        print(f"Error: cohort CSV must contain columns: {required_cohort_cols}")
        sys.exit(1)

    cohort_df["subject_id"] = cohort_df["subject_id"].astype(int)
    cohort_df["mace_label"] = cohort_df["mace_label"].astype(int)
    # Convert dates
    cohort_df["admittime"] = pd.to_datetime(cohort_df["admittime"], errors="coerce")
    cohort_df["dischtime"] = pd.to_datetime(cohort_df["dischtime"], errors="coerce")
    cohort_df["deathtime"] = pd.to_datetime(cohort_df["deathtime"], errors="coerce")

    death_component = str(death_component).strip().lower()
    if death_component not in {"cv", "all_cause"}:
        raise ValueError("death_component must be one of: cv, all_cause")

    def get_subject_events(df):
        events = []
        for _, row in df.iterrows():
            mace_types = set(str(row["mace_type"]).split("|"))

            # Add one event per MACE type so multi-type admissions preserve all anchors.
            if death_component == "cv" and "CV_Death" in mace_types:
                # CV_Death must use deathtime only (no fallback).
                events.append((row["deathtime"], row["admittime"], row["dischtime"]))
            if death_component == "all_cause" and "AllCause_Death" in mace_types:
                events.append((row["deathtime"], row["admittime"], row["dischtime"]))
            if "AMI" in mace_types or "Stroke" in mace_types:
                events.append((row["admittime"], row["admittime"], row["dischtime"]))
        return events

    # Build subject event map
    mace_positive = cohort_df[cohort_df["mace_label"] == 1]
    subject_event_map = mace_positive.groupby("subject_id").apply(get_subject_events).to_dict()

    print("Loading MIMIC ECG record list...")
    records_df = pd.read_csv(record_list_csv)
    required_record_cols = {"subject_id", "study_id", "file_name", "ecg_time"}
    if not required_record_cols.issubset(records_df.columns):
        print(f"Error: record_list CSV must contain columns: {required_record_cols}")
        sys.exit(1)

    records_df["subject_id"] = records_df["subject_id"].astype(int)
    records_df["study_id"] = records_df["study_id"].astype(int)
    records_df["ecg_time"] = pd.to_datetime(records_df["ecg_time"], errors="coerce")

    exclusion_window_seconds = max(0.0, float(exclude_hours_around_mace)) * 3600.0
    prediction_window_days = float(prediction_window_days)

    def label_record(row):
        sid = row["subject_id"]
        ecg_t = row["ecg_time"]
        if pd.isna(ecg_t):
            return 0

        events = subject_event_map.get(sid, [])
        event_deltas_days = []
        for event_time, _, _ in events:
            if pd.isna(event_time):
                continue
            event_deltas_days.append((event_time - ecg_t).total_seconds() / 86400.0)

        if not event_deltas_days:
            return 0

        future_deltas_days = [d for d in event_deltas_days if d >= 0]
        if not future_deltas_days:
            # No future MACE anchor for this ECG: past-event sample is excluded.
            return -1

        days_to_mace = min(future_deltas_days)
        if days_to_mace * 86400.0 < exclusion_window_seconds:
            # Blind spot before event (e.g., 24h) is excluded.
            return -1

        if days_to_mace <= prediction_window_days:
            return 1

        return 0

    records_df["mace"] = records_df.apply(label_record, axis=1)
    excluded_records = int((records_df["mace"] == -1).sum())
    if excluded_records > 0:
        print(
            f"Excluded {excluded_records} ECG records within {exclude_hours_around_mace:g}h "
            "before a MACE anchor"
        )
    records_df = records_df[records_df["mace"] != -1].copy()
    records_df["mace"] = records_df["mace"].astype(int)
    
    # Keep only records belonging to cohort subjects (Positive or Negative history)
    labeled_records = records_df[records_df["subject_id"].isin(cohort_df["subject_id"])].copy()
    labeled_records = labeled_records.sort_values(["subject_id", "ecg_time", "study_id"]).reset_index(drop=True)

    if max_records > 0:
        labeled_records = labeled_records.head(max_records).reset_index(drop=True)

    if labeled_records.empty:
        print("Error: No ECG records matched to cohort subject labels.")
        sys.exit(1)

    print(f"Matched ECG records: {len(labeled_records)}")
    print(f"Unique subjects matched: {labeled_records['subject_id'].nunique()}")
    print(f"Positive ECG records: {int(labeled_records['mace'].sum())}")

    train_subjects, val_subjects, test_subjects, split_diagnostics = _build_subject_level_splits(
        labeled_records=labeled_records,
        random_state=random_state,
        split_trials=split_trials,
    )

    print("Selected split seed:", split_diagnostics["selected_seed"])
    print(
        "ECG positive ratios "
        f"(train/val/test): {split_diagnostics['split_ecg_positive_ratios']['train']:.4f}/"
        f"{split_diagnostics['split_ecg_positive_ratios']['val']:.4f}/"
        f"{split_diagnostics['split_ecg_positive_ratios']['test']:.4f}"
    )

    split_frames = {
        "train": labeled_records[labeled_records["subject_id"].isin(train_subjects)].reset_index(drop=True),
        "val": labeled_records[labeled_records["subject_id"].isin(val_subjects)].reset_index(drop=True),
        "test": labeled_records[labeled_records["subject_id"].isin(test_subjects)].reset_index(drop=True),
    }

    dataset_info = {}
    for split, split_df in split_frames.items():
        dataset_info[split] = create_split_artifacts(
            split_df=split_df,
            split=split,
            output_dir=output_dir,
            files_root=files_root,
            target_sr=target_sr,
            duration=duration,
        )

    summary = {
        "cohort_csv": cohort_csv,
        "record_list_csv": record_list_csv,
        "files_root": files_root,
        "output_dir": output_dir,
        "target_sr": target_sr,
        "duration": duration,
        "max_records": max_records,
        "prediction_window_days": prediction_window_days,
        "exclude_hours_around_mace": float(exclude_hours_around_mace),
        "excluded_records_within_window": excluded_records,
        "death_component": death_component,
        "split_diagnostics": split_diagnostics,
        "labeling_note": (
            "days_to_mace is computed to the nearest future MACE anchor "
            f"(deathtime for {'CV_Death' if death_component == 'cv' else 'AllCause_Death'}, admittime for AMI/Stroke). "
            "Labeling: exclude if no future anchor (past-event ECG), "
            "exclude if within exclusion window before anchor, "
            f"positive if days_to_mace <= {prediction_window_days:g}, else negative."
        ),
        "splits": dataset_info,
    }

    summary_file = os.path.join(output_dir, "dataset_summary.json")
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("MIMIC MACE DATA PREPARATION SUMMARY")
    print("=" * 60)
    for split, info in dataset_info.items():
        print(f"\n{split.upper()} split")
        print(f"  Samples: {info['num_samples']}")
        print(f"  Positive: {info['num_positive']}")
        print(f"  Negative: {info['num_negative']}")
        print(f"  Positive ratio: {info['positive_ratio']:.4f}")
        print(f"  Failed reads: {info['num_failed']}")
    print("\nSaved summary:", summary_file)

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare MACE-labeled MIMIC ECG data for fairseq-signals")
    parser.add_argument(
        "--cohort_csv",
        type=str,
        default="./mimic_iv/mimic_mace_cohort.csv",
        help="Path to admission-level cohort labels CSV",
    )
    parser.add_argument(
        "--record_list_csv",
        type=str,
        default="/biodb/mimic-iv/mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0/record_list.csv",
        help="Path to MIMIC ECG record_list.csv",
    )
    parser.add_argument(
        "--files_root",
        type=str,
        default="/biodb/mimic-iv/mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0/files",
        help="Root directory containing MIMIC ECG WFDB files",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./data/mimic_mace_prepared",
        help="Output directory for manifests, labels, and ECG arrays",
    )
    parser.add_argument("--target_sr", type=int, default=500, help="Target sample rate in Hz")
    parser.add_argument("--duration", type=int, default=5, help="Target ECG duration in seconds")
    parser.add_argument("--random_state", type=int, default=42, help="Random seed for data splitting")
    parser.add_argument(
        "--split_trials",
        type=int,
        default=30,
        help="Number of random seeds to try when searching for best stratified subject-level split",
    )
    parser.add_argument(
        "--max_records",
        type=int,
        default=0,
        help="Optional cap on matched ECG records before split (0 means no cap)",
    )
    parser.add_argument(
        "--prediction_window_days",
        type=float,
        default=365.0,
        help="Prediction horizon in days (single-run mode)",
    )
    parser.add_argument(
        "--exclude_hours_around_mace",
        type=float,
        default=24.0,
        help="Exclude ECGs within this many hours before nearest future MACE anchor",
    )
    parser.add_argument(
        "--death_component",
        type=str,
        choices=["cv", "all_cause"],
        default="cv",
        help="Death component to use for death anchors",
    )
    parser.add_argument(
        "--horizons_days",
        type=str,
        default="",
        help="Optional comma-separated horizons (e.g. 30,90,365). If set, runs all horizons.",
    )
    args = parser.parse_args()

    horizons = [int(x.strip()) for x in str(args.horizons_days).split(",") if x.strip()]

    if not horizons:
        prepare_mimic_mace_data(
            cohort_csv=args.cohort_csv,
            record_list_csv=args.record_list_csv,
            files_root=args.files_root,
            output_dir=args.output_dir,
            target_sr=args.target_sr,
            duration=args.duration,
            random_state=args.random_state,
            max_records=args.max_records,
            split_trials=args.split_trials,
            prediction_window_days=args.prediction_window_days,
            exclude_hours_around_mace=args.exclude_hours_around_mace,
            death_component=args.death_component,
        )
    else:
        run_summary = {
            "horizons_days": horizons,
            "death_component": args.death_component,
            "results": {},
        }
        os.makedirs(args.output_dir, exist_ok=True)
        for h in horizons:
            h_dir = os.path.join(args.output_dir, f"h{h}")
            summary = prepare_mimic_mace_data(
                cohort_csv=args.cohort_csv,
                record_list_csv=args.record_list_csv,
                files_root=args.files_root,
                output_dir=h_dir,
                target_sr=args.target_sr,
                duration=args.duration,
                random_state=args.random_state,
                max_records=args.max_records,
                split_trials=args.split_trials,
                prediction_window_days=float(h),
                exclude_hours_around_mace=args.exclude_hours_around_mace,
                death_component=args.death_component,
            )
            run_summary["results"][str(h)] = {
                "output_dir": h_dir,
                "split_diagnostics": summary.get("split_diagnostics", {}),
                "splits": summary.get("splits", {}),
            }

        run_summary_file = os.path.join(args.output_dir, "horizons_run_summary.json")
        with open(run_summary_file, "w") as f:
            json.dump(run_summary, f, indent=2)
        print(f"Saved horizons run summary: {run_summary_file}")
