#!/usr/bin/env python3
"""Generate train normalization stats for prepared MIMIC ECG datasets.

This script computes per-lead mean and std from saved train manifest `.npy` files
and writes:
- train_stats/mean.txt
- train_stats/std.txt

Each output file has one float per line, matching the expected lead order.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np


def _iter_dataset_dirs(data_root: Path, name_contains: str) -> Iterable[Path]:
    # If data_root itself is a dataset directory, yield it directly.
    if (data_root / "dataset_summary.json").exists() and (data_root / "train_manifest").is_dir():
        if not name_contains or name_contains in data_root.name:
            yield data_root
        return

    for d in sorted(data_root.iterdir()):
        if not d.is_dir():
            continue
        if name_contains and name_contains not in d.name:
            continue
        if (d / "dataset_summary.json").exists() and (d / "train_manifest").is_dir():
            yield d


def _compute_stats_from_manifest(manifest_dir: Path) -> tuple[np.ndarray, np.ndarray, int]:
    npy_files = sorted(manifest_dir.glob("*.npy"))
    if not npy_files:
        raise RuntimeError(f"No .npy files found in {manifest_dir}")

    sums: np.ndarray | None = None
    sq_sums: np.ndarray | None = None
    counts: np.ndarray | None = None
    n_files = 0

    for f in npy_files:
        arr = np.load(f)
        if arr.ndim != 2:
            raise RuntimeError(f"Expected 2D ECG array in {f}, got shape {arr.shape}")

        # Expected shape is (num_leads, num_samples).
        if arr.shape[0] <= arr.shape[1]:
            lead_axis = 0
        else:
            lead_axis = 1
            arr = arr.T

        x = arr.astype(np.float64, copy=False)
        lead_sums = x.sum(axis=1)
        lead_sq_sums = np.square(x).sum(axis=1)
        lead_counts = np.full(x.shape[0], x.shape[1], dtype=np.float64)

        if sums is None:
            sums = lead_sums
            sq_sums = lead_sq_sums
            counts = lead_counts
        else:
            if lead_sums.shape != sums.shape:
                raise RuntimeError(
                    f"Inconsistent lead count in {f}: got {lead_sums.shape[0]}, expected {sums.shape[0]}"
                )
            sums += lead_sums
            sq_sums += lead_sq_sums
            counts += lead_counts

        n_files += 1

    assert sums is not None and sq_sums is not None and counts is not None
    mean = sums / counts
    var = (sq_sums / counts) - np.square(mean)
    var = np.maximum(var, 1e-12)
    std = np.sqrt(var)
    std = np.maximum(std, 1e-6)

    return mean, std, n_files


def _write_stats(dataset_dir: Path, mean: np.ndarray, std: np.ndarray) -> None:
    out_dir = dataset_dir / "train_stats"
    out_dir.mkdir(parents=True, exist_ok=True)

    mean_path = out_dir / "mean.txt"
    std_path = out_dir / "std.txt"

    mean_path.write_text("\n".join(f"{v:.10g}" for v in mean) + "\n", encoding="utf-8")
    std_path.write_text("\n".join(f"{v:.10g}" for v in std) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate train stats for prepared MIMIC ECG datasets")
    parser.add_argument(
        "--data_root",
        type=Path,
        default=Path("/prj/acribis/ecg_mace_prediction/data"),
        help="Root directory containing prepared dataset folders",
    )
    parser.add_argument(
        "--name_contains",
        type=str,
        default="mimic_mace_prepared",
        help="Only process dataset directories whose names contain this value",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute stats even if train_stats/mean.txt and std.txt already exist",
    )
    args = parser.parse_args()

    if not args.data_root.is_dir():
        raise RuntimeError(f"Data root not found: {args.data_root}")

    processed = 0
    skipped = 0

    for dataset_dir in _iter_dataset_dirs(args.data_root, args.name_contains):
        mean_file = dataset_dir / "train_stats" / "mean.txt"
        std_file = dataset_dir / "train_stats" / "std.txt"

        if mean_file.exists() and std_file.exists() and not args.force:
            print(f"[skip] {dataset_dir}: train_stats already exist")
            skipped += 1
            continue

        manifest_dir = dataset_dir / "train_manifest"
        print(f"[run ] {dataset_dir}")
        mean, std, n_files = _compute_stats_from_manifest(manifest_dir)
        _write_stats(dataset_dir, mean, std)

        print(
            f"      files={n_files} leads={len(mean)} "
            f"mean_avg={float(np.mean(mean)):.6f} std_avg={float(np.mean(std)):.6f}"
        )
        processed += 1

    print("\nDone")
    print(f"Processed: {processed}")
    print(f"Skipped:   {skipped}")


if __name__ == "__main__":
    main()
