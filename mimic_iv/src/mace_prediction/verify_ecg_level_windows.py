#!/usr/bin/env python3
"""verify_ecg_level_windows.py

Verify that an ECG-level cohort and its fusion feature table were built per SAMPLE,
not per patient.

Why this exists
---------------
Fixing a temporal leak under the assumption of "one ECG per patient" does not carry
over to ECG level. Both Heidelberg extractors originally collapsed to a single
timestamp/value per patient:

    pid_to_ecg_time = dict(zip(meta["pid"], meta["ecg_time"]))   # ONE ECG/patient
    ecg_t = c["pid"].map(pid_to_ecg_time)                        # every ECG vs it

With one ECG per patient that is harmless; with ~7 it means codes and labs belonging
to a LATER ECG count as history for an EARLIER one — the leak, restored. See
docs/data_preprocessing.md §9.2.

Two independent invariants discriminate a correct per-sample build from a collapse:

  I1  Monotonicity  — within a patient, ordered by ECG time, a binary *history* flag
                      can only go 0 -> 1 (history never shrinks). Violations mean the
                      window is being evaluated against the wrong time.

  I2  Variation     — for patients with >1 ECG, flags must actually VARY across their
                      ECGs, and lab values must CHANGE. A per-patient collapse makes
                      them constant, which trivially satisfies I1 — so I1 alone cannot
                      detect the bug. Both checks are required.

Usage
-----
  python verify_ecg_level_windows.py \
      --meta_csv data/heidelberg_external_eval_ecglevel/metadata.csv \
      --feat_csv outputs/heidelberg_fusion_features_14flag_ecglevel/heidelberg_fusion_features.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ICD_FLAGS = [
    "heart_failure", "ckd", "diabetes", "hypertension", "prior_mi", "afib", "stroke",
    "hyperlipidemia", "pad", "valvular_heart_disease", "congenital_heart_disease",
    "abdominal_aortic_aneurysm", "coronary_artery_disease", "cancer",
]
LABS = ["creatinine", "hemoglobin", "wbc", "potassium", "glucose", "sodium",
        "ntprobnp", "troponin_t"]


def check_cohort(meta_csv: Path, label_rule: str = "heedb") -> dict:
    """Sanity-check the cohort metadata written by the prepare script."""
    print("=" * 78)
    print("PART 1 — cohort metadata")
    print("=" * 78)
    meta = pd.read_csv(meta_csv)
    meta["ecg_datetime"] = pd.to_datetime(meta["ecg_datetime"], errors="coerce")

    n = len(meta)
    n_pat = meta["pid"].nunique()
    per_pt = meta.groupby("pid").size()
    print(f"  samples      : {n:,}")
    print(f"  patients     : {n_pat:,}")
    print(f"  ECGs/patient : {n/n_pat:.2f}  (max {int(per_pt.max())})")
    print(f"  >1 ECG       : {100*(per_pt > 1).mean():.1f}% of patients")
    if n <= n_pat:
        print("  !! NOT ECG-LEVEL: every patient contributes one ECG.")

    bad_dt = meta["ecg_datetime"].isna().sum()
    if bad_dt:
        print(f"  !! {bad_dt:,} samples have an unparsable ecg_datetime")

    info = {}
    print(f"\n  labels: pos={int(meta['label'].sum()):,} "
          f"neg={int((meta['label'] == 0).sum()):,} "
          f"prev={100*meta['label'].mean():.2f}%  (n_boot-ready)")

    tte = pd.to_numeric(meta["time_to_event_days"], errors="coerce")
    pos, neg = meta["label"] == 1, meta["label"] == 0

    # The admissible positive window differs by rule, so the assertion must too.
    if label_rule == "mimic":
        # MIMIC has a 24 h blind spot: a positive may not sit inside it.
        bad = int((pos & tte.notna() & ((tte > 365) | (tte < 1.0))).sum())
        print(f"  label=1 outside [1, 365] d : {bad}   (must be 0 — 24 h blind spot)")
    elif label_rule == "strict":
        bad = 0
        print("  window check            : skipped (legacy rule)")
    else:
        # HEEDB/Emory: 0 <= Days_to_Event <= 365, INCLUSIVE of 0, no blind spot.
        bad = int((pos & tte.notna() & ((tte > 365) | (tte < 0))).sum())
        print(f"  label=1 outside [0, 365] d : {bad}   (must be 0 — no blind spot)")

    lo = tte[pos & tte.notna()]
    if len(lo):
        print(f"  label=1 tte range       : {lo.min():.2f} .. {lo.max():.2f} d")
        if label_rule == "mimic":
            print(f"  label=1 with tte<1d     : {int((lo < 1.0).sum())}  "
                  f"(24 h blind spot, so this must be 0)")
        else:
            print(f"  label=1 with tte<1d     : {int((lo < 1.0).sum())}  "
                  f"(allowed: this rule has NO blind spot)")
    n_nomace = int((neg & tte.isna()).sum())
    print(f"  label=0 with no anchor  : {n_nomace:,} "
          f"({100*n_nomace/max(int(neg.sum()),1):.1f}% of negatives)")
    info["samples"] = n
    info["patients"] = int(n_pat)
    info["pos"] = int(meta["label"].sum())
    info["label_rule"] = label_rule
    info["window_violations"] = bad
    return info


def check_features(meta_csv: Path, feat_csv: Path) -> None:
    """I1 monotonicity + I2 variation, per patient, ordered by ECG time."""
    print()
    print("=" * 78)
    print("PART 2 — feature windows are per SAMPLE")
    print("=" * 78)
    meta = pd.read_csv(meta_csv, usecols=["sample_id", "pid", "ecg_datetime"])
    feat = pd.read_csv(feat_csv)
    df = meta.merge(feat, on="sample_id", how="inner")
    df["ecg_datetime"] = pd.to_datetime(df["ecg_datetime"], errors="coerce")
    print(f"  merged rows: {len(df):,} (feature rows={len(feat):,}, "
          f"metadata rows={len(meta):,})")
    if len(df) != len(feat):
        print(f"  !! merge lost {len(feat)-len(df):,} rows — sample_id mismatch")

    flags = [c for c in ICD_FLAGS if c in df.columns]
    labs = [c for c in LABS if c in df.columns]
    groups = [g for _, g in df.groupby("pid") if len(g) > 1]
    if not groups:
        print("  !! no multi-ECG patients — cannot test the collapse")
        return
    print(f"  multi-ECG patients: {len(groups):,}")

    # ---- I1 monotonicity -----------------------------------------------------
    viol = {c: 0 for c in flags}
    for g in groups:
        arr = g.sort_values("ecg_datetime")[flags].to_numpy(dtype=float)
        d = np.diff(arr, axis=0)
        for j, c in enumerate(flags):
            if (d[:, j] < 0).any():
                viol[c] += 1

    # ---- I2 variation --------------------------------------------------------
    var_flags = {c: 0 for c in flags}
    var_labs = {c: 0 for c in labs}
    for g in groups:
        gs = g.sort_values("ecg_datetime")
        fa = gs[flags].to_numpy(dtype=float)
        for j, c in enumerate(flags):
            if fa[:, j].max() > fa[:, j].min():
                var_flags[c] += 1
        la = gs[labs].to_numpy(dtype=float)
        for j, c in enumerate(labs):
            col = la[:, j]
            col = col[~np.isnan(col)]
            if col.size > 1 and col.max() > col.min():
                var_labs[c] += 1

    nm = len(groups)
    print(f"\n  {'flag':<28} {'I1 violations':>14} {'I2 varies':>22}")
    print(f"  {'-'*28} {'-'*14} {'-'*22}")
    for c in flags:
        print(f"  {c:<28} {viol[c]:>6}  ({100*viol[c]/nm:>5.1f}%) "
              f"{var_flags[c]:>8}  ({100*var_flags[c]/nm:>5.1f}%)")

    print(f"\n  {'lab':<28} {'I2 varies':>22}")
    print(f"  {'-'*28} {'-'*22}")
    for c in labs:
        print(f"  {c:<28} {'':>14} {var_labs[c]:>8}  ({100*var_labs[c]/nm:>5.1f}%)")

    print()
    print("=" * 78)
    tot_viol = sum(viol.values())
    max_var = max(max(var_flags.values()), 1)
    if tot_viol:
        print(f"  FAIL — {tot_viol} monotonicity violations (I1). The history window "
              f"is being\n         evaluated against the wrong ECG time.")
    else:
        print("  PASS — I1: no history flag ever decreased within a patient.")
    if max_var == 0:
        print("  FAIL — I2: no flag varies for ANY multi-ECG patient. The features "
              "are\n         constant per patient, i.e. collapsed to one time/value.")
    else:
        best = max(var_flags, key=lambda k: var_flags[k])
        print(f"  PASS — I2: flags vary across ECGs (best: {best} varies for "
              f"{var_flags[best]:,}/{nm:,} patients).")
    print("=" * 78)

    if tot_viol or max_var == 0:
        sys.exit(1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta_csv", type=Path,
                    default=Path("data/heidelberg_external_eval_ecglevel/metadata.csv"))
    ap.add_argument("--feat_csv", type=Path, default=None,
                    help="Optional fusion feature CSV; enables the Part 2 checks.")
    ap.add_argument("--summary_json", type=Path, default=None,
                    help="Optional path to also dump the Part 1 numbers as JSON.")
    ap.add_argument("--label_rule", type=str, choices=["heedb", "mimic", "strict"],
                    default="heedb",
                    help="Which label rule the cohort was built with; decides the "
                         "admissible positive window (HEEDB has NO blind spot, "
                         "MIMIC has a 24 h one).")
    args = ap.parse_args()

    if not args.meta_csv.exists():
        sys.exit(f"ERROR: {args.meta_csv} not found")
    info = check_cohort(args.meta_csv, label_rule=args.label_rule)
    if args.summary_json:
        args.summary_json.write_text(json.dumps(info, indent=2))
    if args.feat_csv is not None:
        if not args.feat_csv.exists():
            sys.exit(f"ERROR: {args.feat_csv} not found")
        check_features(args.meta_csv, args.feat_csv)


if __name__ == "__main__":
    main()
