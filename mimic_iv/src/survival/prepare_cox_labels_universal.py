#!/usr/bin/env python3
"""Convert any fairseq binary-label directory to Cox (time, event) format.

Reads binary y.npy (shape N,) and writes Cox y.npy (shape N, 2):
  column 0 = time_to_event_days  (approx: max_time/2 for positives, max_time for negatives)
  column 1 = event_indicator     (original binary label)

Backs up the original y.npy as y.npy.bak.

Usage:
  python prepare_cox_labels_universal.py --data_dir /path/to/fairseq_data
"""

import argparse
import os
import shutil
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Convert binary labels to Cox format")
    parser.add_argument("--data_dir", required=True, help="Fairseq data directory")
    parser.add_argument("--max_time", type=float, default=365.0,
                        help="Censoring time in days (default: 365)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)

    for split_dir in sorted(data_dir.glob("*_labels")):
        split = split_dir.name.replace("_labels", "")
        y_path = split_dir / "y.npy"

        if not y_path.exists():
            print(f"  {split}: SKIP — no y.npy")
            continue

        y_binary = np.load(y_path).reshape(-1)
        if y_binary.ndim == 2 and y_binary.shape[1] == 2:
            print(f"  {split}: SKIP — already Cox format {y_binary.shape}")
            continue

        n = len(y_binary)
        n_pos = int(y_binary.sum())

        # Approximate time-to-event
        times = np.where(y_binary == 1, args.max_time / 2.0, args.max_time).astype(np.float32)
        events = y_binary.astype(np.float32)

        cox_labels = np.stack([times, events], axis=1).astype(np.float32)

        # Backup
        backup = y_path.with_suffix(".npy.bak")
        if not backup.exists():
            shutil.copy2(y_path, backup)

        np.save(y_path, cox_labels)
        print(f"  {split}: {y_path}  shape={cox_labels.shape}  "
              f"pos={n_pos} ({n_pos/max(n,1)*100:.1f}%)  "
              f"time_range=[{times.min():.0f}, {times.max():.0f}]")


if __name__ == "__main__":
    main()
