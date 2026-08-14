#!/usr/bin/env python3
"""Scan all MGH splits for ECGs with flat/dead leads in the first 5 seconds.

Output: <out_dir>/flat_lead_report.json — counts and sample IDs per split.
"""

import json
from pathlib import Path

import numpy as np


def main():
    data_dir = Path("heedb_v5/data/heedb_fairseq")
    out_dir = Path("heedb_v5/outputs/flat_lead_scan")
    out_dir.mkdir(parents=True, exist_ok=True)

    thresholds = [0.001, 0.01, 0.1]  # mV range below which a lead is "flat"
    report = {}

    for split in ["train", "val", "test"]:
        manifest_dir = data_dir / f"{split}_manifest"
        npy_files = sorted(manifest_dir.glob("*.npy"))
        n_total = len(npy_files)

        # Counters
        any_flat = {t: 0 for t in thresholds}       # ≥1 flat lead
        v4v6_flat = {t: 0 for t in thresholds}       # V4, V5, V6 all flat
        precordial_flat = {t: 0 for t in thresholds}  # V1-V6 all flat
        flat_samples = {t: [] for t in thresholds}    # sample indices (first 50)

        lead_names = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]

        for i, p in enumerate(npy_files):
            ecg = np.load(p)  # (12, 2500)
            lead_ranges = np.max(ecg, axis=1) - np.min(ecg, axis=1)

            for thr in thresholds:
                flat_mask = lead_ranges < thr
                n_flat = flat_mask.sum()

                if n_flat > 0:
                    any_flat[thr] += 1
                    if len(flat_samples[thr]) < 50:
                        flat_samples[thr].append({
                            "idx": i, "file": p.name,
                            "flat_leads": [lead_names[j] for j in range(12) if flat_mask[j]],
                            "n_flat": int(n_flat),
                        })

                # V4(9), V5(10), V6(11) all flat
                if flat_mask[9] and flat_mask[10] and flat_mask[11]:
                    v4v6_flat[thr] += 1

                # All precordial V1-V6 flat
                if flat_mask[6:12].all():
                    precordial_flat[thr] += 1

            if i % 50000 == 0:
                print(f"  [{split}] {i}/{n_total} ({100*i/n_total:.1f}%)")

        report[split] = {
            "n_total": n_total,
            "any_flat": {str(t): any_flat[t] for t in thresholds},
            "v4v6_all_flat": {str(t): v4v6_flat[t] for t in thresholds},
            "all_precordial_flat": {str(t): precordial_flat[t] for t in thresholds},
        }
        print(f"  [{split}] Done: {n_total} ECGs")
        print(f"    Any flat lead (<0.001mV): {any_flat[0.001]}/{n_total} ({100*any_flat[0.001]/n_total:.2f}%)")
        print(f"    V4-V6 all flat (<0.001mV): {v4v6_flat[0.001]}/{n_total} ({100*v4v6_flat[0.001]/n_total:.2f}%)")
        print(f"    All precordial flat (<0.001mV): {precordial_flat[0.001]}/{n_total} ({100*precordial_flat[0.001]/n_total:.2f}%)")

    # Save report
    report_path = out_dir / "flat_lead_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nReport saved: {report_path}")

    # Also save the flat sample list (first 50 per split at threshold 0.001)
    samples_path = out_dir / "flat_lead_samples.json"
    samples = {split: flat_samples[0.001] for split in ["train", "val", "test"]}
    with open(samples_path, "w") as f:
        json.dump(samples, f, indent=2)
    print(f"Samples saved: {samples_path}")


if __name__ == "__main__":
    main()
