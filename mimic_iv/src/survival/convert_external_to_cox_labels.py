#!/usr/bin/env python3
"""Convert external dataset binary labels to Cox (time, event) format.

Reads the metadata CSV to extract time_to_event_days for each sample.
DZHK and Heidelberg already have this field. Emory uses censoring time approximation.

Usage:
  python convert_external_to_cox_labels.py --data /path/to/external_eval
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="External eval data directory")
    parser.add_argument("--max_time", type=float, default=365.0)
    args = parser.parse_args()

    data_dir = Path(args.data)

    for split_dir in sorted(data_dir.glob("*_labels")):
        split = split_dir.name.replace("_labels", "")
        y_path = split_dir / "y.npy"
        if not y_path.exists():
            continue

        y_binary = np.load(y_path)
        n = len(y_binary)

        # Try to read metadata for time_to_event_days
        meta_path = data_dir / f"{split}_metadata.csv"
        if not meta_path.exists():
            meta_path = data_dir / "metadata.csv"

        if meta_path.exists():
            meta = pd.read_csv(meta_path)
            if "time_to_event_days" in meta.columns:
                times = meta["time_to_event_days"].fillna(args.max_time).values[:n].astype(np.float32)
                times = np.clip(times, 0, args.max_time)
            else:
                # Use approximation
                times = np.where(y_binary == 1, args.max_time / 2, args.max_time).astype(np.float32)
        else:
            times = np.where(y_binary == 1, args.max_time / 2, args.max_time).astype(np.float32)

        events = y_binary.astype(np.float32)

        cox_labels = np.stack([times, events], axis=1).astype(np.float32)

        # Backup original and overwrite
        backup = y_path.with_suffix(".npy.bak")
        if not backup.exists():
            os.rename(y_path, backup)
        np.save(y_path, cox_labels)

        n_pos = int(events.sum())
        print(f"{split}: {y_path}  shape={cox_labels.shape}  pos={n_pos}  "
              f"time_range=[{times.min():.0f}, {times.max():.0f}]")


if __name__ == "__main__":
    main()
