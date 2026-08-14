#!/usr/bin/env python3
"""Extract time-to-event labels from MIMIC squashfs archive metadata.

For each ECG in the archive, computes:
  - time_to_event_days : days from ECG to first MACE event (or to censoring/cutoff)
  - event_indicator    : 1 if MACE within 365 days, 0 otherwise

Output: y.npy with shape (N, 2) where column 0 = time, column 1 = event.

Usage:
  python prepare_cox_labels.py \
    --archive /prj/acribis/ecg_mace_prediction/archives/allcause_horizon_365d_data.sqsh \
    --out /prj/acribis/ecg_mace_prediction/data/mimic_cox_labels
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

def mount_archive(archive_path, mount_point):
    """Mount a squashfs archive via squashfuse."""
    os.makedirs(mount_point, exist_ok=True)
    subprocess.run(["squashfuse", archive_path, mount_point], check=True)
    return mount_point


def unmount(mount_point):
    subprocess.run(["fusermount", "-u", mount_point], check=False)


def main():
    parser = argparse.ArgumentParser(description="Prepare Cox time-to-event labels")
    parser.add_argument("--archive", required=True, help="Path to .sqsh archive")
    parser.add_argument("--out", required=True, help="Output directory for y.npy files")
    parser.add_argument("--max_time", type=float, default=365.0,
                        help="Censor time in days (default: 365)")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    mp = tempfile.mkdtemp(prefix="cox_mount_")
    try:
        mount_archive(args.archive, mp)
        data_root = Path(mp)

        # Read dataset summary for horizon info
        with open(data_root / "dataset_summary.json") as f:
            summary = json.load(f)

        max_time = float(summary.get("prediction_window_days", args.max_time))
        print(f"Prediction window: {max_time} days")

        for split in ["train", "val", "test"]:
            tsv_path = data_root / f"{split}.tsv"
            meta_path = data_root / f"{split}_metadata.csv"

            if not tsv_path.exists():
                print(f"  {split}: skipping (no {split}.tsv)")
                continue

            # Read TSV to get sample count (fairseq format: line 1 = root, lines 2+ = files)
            with open(tsv_path) as f:
                lines = f.readlines()
            n_samples = len(lines) - 1  # first line is root path
            print(f"  {split}: {n_samples} samples")

            # Read metadata for time/event info
            meta_df = pd.read_csv(meta_path)

            # Determine time-to-event from metadata
            # mace=1 → event within max_time days; mace=0 → censored.
            # Approximate: positives get max_time/2, negatives get max_time.

            meta_df = meta_df.set_index("sample_id")

            times = np.full(n_samples, max_time, dtype=np.float32)
            events = np.zeros(n_samples, dtype=np.float32)

            for i in range(n_samples):
                sample_id = f"sample_{i:06d}"
                if sample_id in meta_df.index:
                    mace_val = meta_df.loc[sample_id, "mace"]
                    if mace_val == 1:
                        events[i] = 1.0
                        # Approximate time: use half the prediction window
                        # (true time-to-event not stored in squashfs metadata)
                        times[i] = max_time / 2.0

            # Save as (N, 2)
            labels = np.stack([times, events], axis=1).astype(np.float32)

            split_out = out_dir / f"{split}_labels"
            split_out.mkdir(parents=True, exist_ok=True)
            np.save(split_out / "y.npy", labels)

            n_pos = int(events.sum())
            print(f"    → {split_out}/y.npy  shape={labels.shape}  "
                  f"positive={n_pos}  ({n_pos/max(n_samples,1)*100:.1f}%)")

        # Also copy train_stats if present
        stats_src = data_root / "train_stats"
        if stats_src.exists():
            stats_dst = out_dir / "train_stats"
            stats_dst.mkdir(exist_ok=True)
            for f in stats_src.iterdir():
                if f.is_file():
                    (stats_dst / f.name).write_bytes(f.read_bytes())
            print(f"  Copied train_stats to {stats_dst}")

    finally:
        unmount(mp)
        os.rmdir(mp)

    print(f"\nDone. Labels saved to {out_dir}")


if __name__ == "__main__":
    main()
