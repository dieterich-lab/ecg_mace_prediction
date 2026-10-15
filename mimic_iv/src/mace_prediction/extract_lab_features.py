#!/usr/bin/env python3
"""Extract Tier-1 lab features for every ECG in the MIMIC-IV multimodal dataset.

For each ECG record, we look back up to 72 hours (strictly before the ECG time)
and take the **most-recent** value of each lab in that window.  If no lab is
found the feature is NaN (passed as native NaN to tree models that handle it).

Lab items selected (Blood / standard panels only):
    Creatinine  : itemid 50912             (Creatinine, Blood, Chemistry)
    Hemoglobin  : itemid 51222             (Hemoglobin, Blood, Hematology — CBC)
    WBC         : itemid 51301             (White Blood Cells, Blood, Hematology — CBC)
    Potassium   : itemid 50971             (Potassium, Blood, Chemistry)
    Glucose     : itemid 50931             (Glucose, Blood, Chemistry)
    Sodium      : itemid 50983             (Sodium, Blood, Chemistry)
    NT-proBNP   : itemid 50963             (NTproBNP, Blood, Chemistry)
    Troponin I  : itemids [51002, 52642]   (Troponin I, Blood, Chemistry — two assay codes)
    Troponin T  : itemid 51003             (Troponin T, Blood, Chemistry)

Temporal leakage prevention
---------------------------
    lab_time >= ecg_time - 72 h  (not older than 72 h)
    lab_time <= ecg_time          (strictly no future labs)

Output
------
  <out_dir>/lab_features.csv
    Columns: sample_id, split, creatinine, hemoglobin, wbc, potassium, glucose,
             sodium, ntprobnp, troponin_i, troponin_t

Usage
-----
# With squashfs archive (will be mounted temporarily):
python mimic_iv/src/extract_lab_features.py \\
    --labevents_csv   hosp/labevents.csv.gz \\
    --sqsh            archives/allcause_horizon_365d_data.sqsh \\
    --out_dir         outputs/xgb_multimodal_365d

# Or with an already-mounted squashfs:
python mimic_iv/src/extract_lab_features.py \\
    --labevents_csv   hosp/labevents.csv.gz \\
    --sqsh_mount      /path/to/mounted_sqsh \\
    --out_dir         outputs/xgb_multimodal_365d
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Lab item configuration
# ---------------------------------------------------------------------------

LAB_ITEMS: dict[str, int | list[int]] = {
    "creatinine": 50912,
    "hemoglobin": 51222,
    "wbc":        51301,
    "potassium":  50971,
    "glucose":    50931,
    "sodium":     50983,
    "ntprobnp":   50963,
    "troponin_i": [51002, 52642],   # two assay codes; merged into one feature
    "troponin_t": 51003,
}

# Physiological plausibility bounds [lo, hi] (inclusive). Values outside are
# treated as measurement errors and set to NaN (missing). Standard MIMIC ranges.
LAB_RANGES: dict[str, tuple[float, float]] = {
    "creatinine": (0.1, 20.0),
    "hemoglobin": (2.0, 25.0),
    "wbc":        (0.1, 200.0),
    "potassium":  (1.0, 9.0),
    "glucose":    (10.0, 800.0),
    "sodium":     (90.0, 180.0),
    "ntprobnp":   (0.0, 200000.0),
    "troponin_i": (0.0, 100000.0),
    "troponin_t": (0.0, 100000.0),
}

LOOKBACK_HOURS = 72
CHUNK_SIZE = 2_000_000  # rows per chunk when streaming labevents


# ---------------------------------------------------------------------------
# SquashFS helpers (identical pattern to train_xgboost_multimodal.py)
# ---------------------------------------------------------------------------

@contextmanager
def maybe_mount_sqsh(sqsh: Path | None, sqsh_mount: Path | None):
    if sqsh_mount is not None:
        yield sqsh_mount
        return
    if sqsh is None:
        raise ValueError("Provide either --sqsh or --sqsh_mount.")
    if not shutil.which("squashfuse"):
        raise RuntimeError("squashfuse not found. Install it or pass --sqsh_mount.")
    mount_point = Path(tempfile.mkdtemp(prefix="sqsh_mount_"))
    subprocess.run(["squashfuse", str(sqsh), str(mount_point)], check=True)
    try:
        yield mount_point
    finally:
        subprocess.run(["fusermount", "-u", str(mount_point)], check=False)
        try:
            mount_point.rmdir()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Metadata loading
# ---------------------------------------------------------------------------

def load_all_metadata(sqsh_root: Path, splits: list[str]) -> pd.DataFrame:
    """Load {split}_metadata.csv from the squashfs and return a unified DataFrame.

    Columns retained: sample_id, subject_id, ecg_time, split
    """
    dfs = []
    for split in splits:
        path = sqsh_root / f"{split}_metadata.csv"
        if not path.exists():
            raise FileNotFoundError(f"Metadata not found: {path}")
        df = pd.read_csv(path, usecols=["sample_id", "subject_id", "ecg_time"])
        df["split"] = split
        dfs.append(df)
    meta = pd.concat(dfs, ignore_index=True)
    meta["ecg_time"] = pd.to_datetime(meta["ecg_time"])
    return meta


# ---------------------------------------------------------------------------
# Lab extraction
# ---------------------------------------------------------------------------

def load_filtered_labevents(
    labevents_csv: Path,
    target_itemids: set[int],
    target_subject_ids: set[int],
) -> pd.DataFrame:
    """Stream labevents.csv[.gz], keep only the rows we need.

    Filters applied per chunk:
      - itemid in target_itemids
      - subject_id in target_subject_ids
      - valuenum is not null (skip text-only results)

    Returns a DataFrame with columns: subject_id, itemid, charttime, valuenum
    """
    usecols = ["subject_id", "itemid", "charttime", "valuenum"]
    chunks = []

    print(f"Streaming labevents from {labevents_csv} …")
    print(f"  Filtering to {len(target_itemids)} itemids × {len(target_subject_ids):,} subjects")

    reader = pd.read_csv(
        labevents_csv,
        usecols=usecols,
        chunksize=CHUNK_SIZE,
        dtype={"subject_id": "int32", "itemid": "int32", "valuenum": "float32"},
        parse_dates=["charttime"],
    )

    total_rows = 0
    kept_rows = 0
    for i, chunk in enumerate(reader):
        total_rows += len(chunk)
        mask = (
            chunk["itemid"].isin(target_itemids) &
            chunk["subject_id"].isin(target_subject_ids) &
            chunk["valuenum"].notna()
        )
        filtered = chunk[mask]
        if len(filtered) > 0:
            chunks.append(filtered)
            kept_rows += len(filtered)
        if (i + 1) % 10 == 0:
            print(f"  … processed {total_rows:,} rows, kept {kept_rows:,}")

    print(f"Done streaming. Total rows processed: {total_rows:,} | kept: {kept_rows:,}")

    if not chunks:
        raise RuntimeError("No matching lab rows found. Check itemids and subject_ids.")

    labs = pd.concat(chunks, ignore_index=True)
    labs["charttime"] = pd.to_datetime(labs["charttime"])
    return labs


def find_closest_lab_before_ecg(
    meta: pd.DataFrame,
    labs: pd.DataFrame,
    lab_name: str,
    itemid: int | list[int],
    lookback_hours: int,
) -> pd.Series:
    """For each ECG row in meta, find the most-recent lab value within the window.

    Window: [ecg_time - lookback_hours, ecg_time]  (both endpoints inclusive)
    itemid may be a single int or a list of ints (merged into one feature).

    Returns a Series indexed like meta with float values (NaN if no lab found).
    """
    itemids = [itemid] if isinstance(itemid, int) else itemid
    lab_sub = labs[labs["itemid"].isin(itemids)][["subject_id", "charttime", "valuenum"]].copy()

    # Merge on subject_id — this is a many-to-many; we'll filter by time after
    merged = meta[["subject_id", "ecg_time"]].merge(
        lab_sub, on="subject_id", how="left"
    )

    lookback = pd.Timedelta(hours=lookback_hours)
    in_window = (
        (merged["charttime"] <= merged["ecg_time"]) &
        (merged["charttime"] >= merged["ecg_time"] - lookback)
    )
    merged = merged[in_window].copy()

    # Time delta to ECG (smaller = more recent)
    merged["delta"] = merged["ecg_time"] - merged["charttime"]

    # Keep the row with the smallest delta (most recent) per (subject_id, ecg_time)
    merged = merged.sort_values("delta")
    best = merged.drop_duplicates(subset=["subject_id", "ecg_time"], keep="first")

    # Merge back to preserve original row order and introduce NaN for missing
    result = meta[["subject_id", "ecg_time"]].merge(
        best[["subject_id", "ecg_time", "valuenum"]],
        on=["subject_id", "ecg_time"],
        how="left",
    )["valuenum"].rename(lab_name)

    # Physiological plausibility: convert impossible values to NaN (missing)
    rng = LAB_RANGES.get(lab_name)
    if rng is not None:
        lo, hi = rng
        result = result.where((result >= lo) & (result <= hi))

    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract Tier-1 lab features (up to 72 h before ECG) for multimodal models"
    )
    parser.add_argument(
        "--labevents_csv",
        type=Path,
        default=Path("hosp/labevents.csv.gz"),
        help="Path to MIMIC-IV labevents.csv or labevents.csv.gz",
    )
    parser.add_argument(
        "--sqsh",
        type=Path,
        default=None,
        help="Path to the .sqsh archive (will be mounted with squashfuse)",
    )
    parser.add_argument(
        "--sqsh_mount",
        type=Path,
        default=None,
        help="Path to an already-mounted squashfs containing {split}_metadata.csv",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=Path("outputs/xgb_multimodal_365d"),
        help="Directory to write lab_features.csv",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        help="Splits to process",
    )
    parser.add_argument(
        "--lookback_hours",
        type=int,
        default=LOOKBACK_HOURS,
        help="Maximum hours before ECG to accept a lab value (default: 24)",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load metadata from squashfs
    # ------------------------------------------------------------------
    print("Loading ECG metadata from squashfs …")
    with maybe_mount_sqsh(args.sqsh, args.sqsh_mount) as sqsh_root:
        meta = load_all_metadata(sqsh_root, args.splits)

    print(f"  Total ECG records: {len(meta):,}")
    print(f"  Unique subjects  : {meta['subject_id'].nunique():,}")

    # ------------------------------------------------------------------
    # 2. Stream labevents (filter to relevant itemids + subjects)
    # ------------------------------------------------------------------
    target_itemids = {
        iid
        for v in LAB_ITEMS.values()
        for iid in (v if isinstance(v, list) else [v])
    }
    target_subject_ids = set(meta["subject_id"].unique())

    labs = load_filtered_labevents(
        args.labevents_csv,
        target_itemids=target_itemids,
        target_subject_ids=target_subject_ids,
    )

    # ------------------------------------------------------------------
    # 3. For each lab, find most-recent value in [ecg_time-24h, ecg_time]
    # ------------------------------------------------------------------
    print(f"\nMatching labs to ECGs (lookback window: {args.lookback_hours} h) …")
    result_cols = [meta["sample_id"].reset_index(drop=True),
                   meta["split"].reset_index(drop=True)]

    for lab_name, itemid in LAB_ITEMS.items():
        print(f"  Processing {lab_name} (itemid={itemid}) …")
        col = find_closest_lab_before_ecg(
            meta.reset_index(drop=True),
            labs,
            lab_name=lab_name,
            itemid=itemid,
            lookback_hours=args.lookback_hours,
        )
        n_found = col.notna().sum()
        n_total = len(col)
        print(f"    Found: {n_found:,} / {n_total:,} ({100 * n_found / n_total:.1f}%)")
        result_cols.append(col)

    # ------------------------------------------------------------------
    # 4. Save
    # ------------------------------------------------------------------
    output = pd.concat(result_cols, axis=1)
    out_path = args.out_dir / "lab_features.csv"
    output.to_csv(out_path, index=False)
    print(f"\nSaved lab features to {out_path}")
    print(f"  Shape: {output.shape}")
    print(f"\nMissing rate per lab:")
    for lab_name in LAB_ITEMS:
        pct = 100 * output[lab_name].isna().mean()
        print(f"  {lab_name:15s}: {pct:.1f}% missing")


if __name__ == "__main__":
    main()
