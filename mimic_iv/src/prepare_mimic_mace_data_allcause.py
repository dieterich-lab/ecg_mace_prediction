#!/usr/bin/env python3
"""Prepare all-cause MACE-labeled MIMIC ECG data.

Thin wrapper around prepare_mimic_mace_data.py with:
- death component fixed to all-cause
- default exclusion window disabled
- optional dynamic horizon generation
"""

import argparse
import json
import os
from datetime import datetime

from build_cohort_allcause import build_mace_cohort
from prepare_mimic_mace_data import prepare_mimic_mace_data


def _parse_horizons(raw: str) -> list[int]:
    return [int(x.strip()) for x in str(raw).split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare all-cause MACE-labeled MIMIC ECG data")

    # Option A: provide a prebuilt cohort CSV.
    parser.add_argument("--cohort_csv", type=str, default="", help="Path to admission-level all-cause cohort CSV")

    # Option B: build cohort on the fly when cohort_csv is not provided.
    parser.add_argument("--admissions_path", type=str, default="hosp/admissions.csv", help="Path to admissions.csv")
    parser.add_argument("--diagnoses_icd_path", type=str, default="hosp/diagnoses_icd.csv", help="Path to diagnoses_icd.csv")
    parser.add_argument(
        "--d_icd_diagnoses_path",
        type=str,
        default="hosp/d_icd_diagnoses.csv",
        help="Path to d_icd_diagnoses.csv",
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
        "--output_root",
        type=str,
        default="data/mimic_mace_prepared_allcause",
        help="Output root directory",
    )
    parser.add_argument(
        "--horizons_days",
        type=str,
        default="365",
        help="Comma-separated horizons in days, e.g. 30,90,365,730,1095",
    )
    parser.add_argument("--target_sr", type=int, default=500, help="Target sample rate in Hz")
    parser.add_argument("--duration", type=int, default=5, help="Target ECG duration in seconds")
    parser.add_argument("--random_state", type=int, default=42, help="Random seed for data splitting")
    parser.add_argument("--split_trials", type=int, default=30, help="Number of split seeds to evaluate")
    parser.add_argument(
        "--exclude_hours_around_mace",
        type=float,
        default=0.0,
        help="Exclude ECGs within this many hours before nearest future MACE anchor",
    )
    parser.add_argument("--max_records", type=int, default=0, help="Optional cap on matched ECG records")
    args = parser.parse_args()

    horizons = _parse_horizons(args.horizons_days)
    if not horizons:
        raise ValueError("--horizons_days produced an empty horizon list")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_root = os.path.join(args.output_root, f"allcause_horizon_run_{timestamp}")
    os.makedirs(run_root, exist_ok=True)

    summary = {
        "run_root": run_root,
        "horizons_days": horizons,
        "death_component": "all_cause",
        "exclude_hours_around_mace": float(args.exclude_hours_around_mace),
        "results": {},
    }

    # Build cohort once unless provided.
    if args.cohort_csv:
        cohort_csv = args.cohort_csv
    else:
        cohort_csv = os.path.join(run_root, "cohort", "mimic_iv_mace_allcause_cohort.csv")
        os.makedirs(os.path.dirname(cohort_csv), exist_ok=True)
        build_mace_cohort(
            admissions_path=args.admissions_path,
            diagnoses_icd_path=args.diagnoses_icd_path,
            d_icd_diagnoses_path=args.d_icd_diagnoses_path,
            output_csv=cohort_csv,
        )

    for h in horizons:
        h_dir = os.path.join(run_root, f"horizon_{h}d")
        data_dir = os.path.join(h_dir, "data")
        cohort_dir = os.path.join(h_dir, "cohort")
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(cohort_dir, exist_ok=True)

        horizon_cohort_csv = os.path.join(cohort_dir, f"mimic_iv_mace_allcause_cohort_{h}d.csv")
        if os.path.abspath(horizon_cohort_csv) != os.path.abspath(cohort_csv):
            # Lightweight copy for compatibility with prior folder layout.
            with open(cohort_csv, "r") as src, open(horizon_cohort_csv, "w") as dst:
                dst.write(src.read())

        prep_summary = prepare_mimic_mace_data(
            cohort_csv=horizon_cohort_csv,
            record_list_csv=args.record_list_csv,
            files_root=args.files_root,
            output_dir=data_dir,
            target_sr=args.target_sr,
            duration=args.duration,
            random_state=args.random_state,
            max_records=args.max_records,
            split_trials=args.split_trials,
            prediction_window_days=float(h),
            exclude_hours_around_mace=args.exclude_hours_around_mace,
            death_component="all_cause",
        )

        summary["results"][str(h)] = {
            "cohort_csv": horizon_cohort_csv,
            "data_dir": data_dir,
            "splits": prep_summary.get("splits", {}),
            "split_diagnostics": prep_summary.get("split_diagnostics", {}),
        }

    summary_file = os.path.join(run_root, "run_summary.json")
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)

    print("=" * 80)
    print("ALL-CAUSE PREPARATION COMPLETE")
    print("=" * 80)
    print(f"Run root: {run_root}")
    print(f"Run summary: {summary_file}")


if __name__ == "__main__":
    main()
