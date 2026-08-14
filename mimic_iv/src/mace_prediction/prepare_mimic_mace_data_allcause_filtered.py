#!/usr/bin/env python3
"""Prepare all-cause MACE-labeled MIMIC ECG data with competing-risk exclusion.

Identical to prepare_mimic_mace_data_allcause.py but uses
build_cohort_allcause_filtered.build_mace_cohort, which drops admissions
whose primary diagnosis is a specific terminal / non-cardiac competing risk
before aggregating labels.
"""

import argparse
import json
import os
from datetime import datetime

from build_cohort_allcause_filtered import build_mace_cohort
from prepare_mimic_mace_data import prepare_mimic_mace_data


def _parse_horizons(raw: str) -> list[int]:
    return [int(x.strip()) for x in str(raw).split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare filtered all-cause MACE-labeled MIMIC ECG data"
    )

    parser.add_argument("--cohort_csv", type=str, default="")
    parser.add_argument("--admissions_path", type=str, default="hosp/admissions.csv")
    parser.add_argument("--diagnoses_icd_path", type=str, default="hosp/diagnoses_icd.csv")
    parser.add_argument("--d_icd_diagnoses_path", type=str, default="hosp/d_icd_diagnoses.csv")
    parser.add_argument(
        "--record_list_csv",
        type=str,
        default="/biodb/mimic-iv/mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0/record_list.csv",
    )
    parser.add_argument(
        "--files_root",
        type=str,
        default="/biodb/mimic-iv/mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0/files",
    )
    parser.add_argument("--output_root", type=str, default="data/mimic_mace_prepared_allcause_filtered")
    parser.add_argument("--horizons_days", type=str, default="365")
    parser.add_argument("--exclude_hours_around_mace", type=int, default=0)
    parser.add_argument("--split_trials", type=int, default=30)
    parser.add_argument("--target_sr", type=int, default=500)
    parser.add_argument("--duration", type=int, default=5)
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--max_records", type=int, default=0)
    args = parser.parse_args()

    horizons = _parse_horizons(args.horizons_days)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_root = os.path.join(args.output_root, f"allcause_filtered_run_{timestamp}")
    os.makedirs(run_root, exist_ok=True)

    summary = {
        "run_root": run_root,
        "horizons_days": horizons,
        "death_component": "all_cause",
        "competing_risk_filter": "enabled",
        "exclude_hours_around_mace": float(args.exclude_hours_around_mace),
        "results": {},
    }

    # ------------------------------------------------------------------ cohort
    if args.cohort_csv:
        cohort_csv = args.cohort_csv
        print(f"Using prebuilt cohort CSV: {cohort_csv}")
    else:
        cohort_csv = os.path.join(run_root, "cohort", "mimic_iv_mace_allcause_filtered_cohort.csv")
        os.makedirs(os.path.dirname(cohort_csv), exist_ok=True)
        build_mace_cohort(
            admissions_path=args.admissions_path,
            diagnoses_icd_path=args.diagnoses_icd_path,
            d_icd_diagnoses_path=args.d_icd_diagnoses_path,
            output_csv=cohort_csv,
        )

    # --------------------------------------------------------------- horizons
    for h in horizons:
        h_dir = os.path.join(run_root, f"horizon_{h}d")
        data_dir = os.path.join(h_dir, "data")
        cohort_dir = os.path.join(h_dir, "cohort")
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(cohort_dir, exist_ok=True)
        horizon_cohort_csv = os.path.join(
            cohort_dir, f"mimic_iv_mace_allcause_filtered_cohort_{h}d.csv"
        )

        with open(os.path.join(h_dir, "run_info.json"), "w") as f:
            json.dump({
                "run_root": run_root,
                "horizon_days": h,
                "cohort_csv": cohort_csv,
                "exclude_hours_around_mace": args.exclude_hours_around_mace,
                "split_trials": args.split_trials,
                "target_sr": args.target_sr,
                "duration": args.duration,
                "random_state": args.random_state,
                "max_records": args.max_records,
            }, f, indent=2)

        print(f"\n{'='*60}")
        print(f"Processing horizon: {h}d")
        print(f"{'='*60}")

        # Lightweight copy so folder layout matches the original pipeline.
        if os.path.abspath(horizon_cohort_csv) != os.path.abspath(cohort_csv):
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
            exclude_hours_around_mace=float(args.exclude_hours_around_mace),
            death_component="all_cause",
        )

        summary["results"][str(h)] = {
            "cohort_csv": horizon_cohort_csv,
            "data_dir": data_dir,
            "splits": prep_summary.get("splits", {}),
            "split_diagnostics": prep_summary.get("split_diagnostics", {}),
        }

    summary_path = os.path.join(run_root, "run_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\nFiltered all-cause multi-horizon preparation completed.")
    print(f"Run root: {run_root}")


if __name__ == "__main__":
    main()
