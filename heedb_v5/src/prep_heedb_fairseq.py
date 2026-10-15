#!/usr/bin/env python3
"""prep_heedb_fairseq.py

Prepare the cleaned HEEDB cohort (heedb_clean_cohort.csv) for fine-tuning
with fairseq-signals ECG-FM.

Steps
-----
  1. Patient-level stratified 70 / 15 / 15 train / val / test split.
  2. Per-ECG: load raw waveform with wfdb.rdsamp(), clean, reorder leads,
     resample to 500 Hz, crop/pad to 5 s (2500 samples); optionally Z-score
     per lead (disable with --no-zscore for MIMIC-style runtime normalization).
  3. Save each processed ECG as a (12, 2500) float32 .npy tensor.
  4. Write fairseq-signals manifest (.tsv), labels (y.npy, label_def.csv,
     pos_weight.txt), and per-lead train stats (mean.txt / std.txt).

Output layout (--out-dir, default heedb_v5/data/heedb_fairseq/)
---------------------------------------------------------------
  train_manifest/sample_000000.npy  ...
  val_manifest/  ...
  test_manifest/ ...
  train.tsv | val.tsv | test.tsv
  train_labels/ | val_labels/ | test_labels/
      y.npy  label_def.csv  pos_weight.txt
  train_stats/
      mean.txt  std.txt          (per-lead mean / std over the processed train set)
  train_metadata.csv | val_metadata.csv | test_metadata.csv
  dataset_summary.json

Usage
-----
  python prep_heedb_fairseq.py [--cohort ...] [--out-dir ...] [--workers 32]
"""

import argparse
import json
import logging
import os
import warnings
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.signal
import wfdb
from sklearn.model_selection import train_test_split
from tqdm import tqdm

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# ──────────────────────────────────── CONSTANTS ──────────────────────────────────

ECG_ROOT = Path("/prj/acribis/heedb_v5.0/ECG")

SITE_TO_INST: dict[str, str] = {
    "MGH":   "I0001",
    "Emory": "I0006",
}

STANDARD_LEADS = ["I", "II", "III", "aVR", "aVL", "aVF",
                  "V1", "V2", "V3", "V4", "V5", "V6"]

TARGET_SR      = 500    # Hz
RANDOM_SEED    = 42

# ─────────────────────────────────── PATH UTILS ──────────────────────────────────

def _record_stem(hospital_site: str, filename: str) -> str:
    """Resolve the absolute WFDB record stem (no extension) from cohort row."""
    inst = SITE_TO_INST[hospital_site]
    if inst == "I0001":
        # FileName: /S0001/2013/05/de_xxx  → WFDB/S0001/2013/05/de_xxx
        rel = filename.lstrip("/")
        return str(ECG_ROOT / inst / "WFDB" / rel)
    else:
        # FileName: WFDB/2010/MUSE_xxx  → relative to inst root
        return str(ECG_ROOT / inst / filename)


# ────────────────────────────── WAVEFORM PROCESSING ─────────────────────────────

def _process_one(args: tuple) -> dict | None:
    """Worker: load, clean, resample, optionally Z-score one ECG.

    Returns a result dict, or None on failure.

    An OPTIONAL 11th tuple element (return_array=True) makes the worker hand the
    cleaned array back in result["array"] instead of writing a per-sample .npy.
    The sharded writer uses this so the parent can pack many samples into one
    large file, so a shard is the unit written (one in flight at a time) and the
    total file count drops from millions to ~846. Existing two- and ten-element
    call sites are unaffected.
    """
    (row_idx, hospital_site, filename, bdsp_id, acq_time, label,
     out_dir_str, split, duration_sec, normalize, *rest) = args
    return_array = bool(rest[0]) if rest else False

    target_samples = int(TARGET_SR * duration_sec)
    manifest_dir = Path(out_dir_str) / f"{split}_manifest"
    sample_filename = f"sample_{row_idx:06d}.npy"
    out_path = manifest_dir / sample_filename

    try:
        stem = _record_stem(hospital_site, filename)

        # ── Load ────────────────────────────────────────────────────────────────
        signal, fields = wfdb.rdsamp(stem)          # (n_samples, n_leads)
        if signal is None:
            return None

        ecg = np.asarray(signal, dtype=np.float32).T  # (n_leads, n_samples)

        # ── Basic cleaning: replace NaN / Inf with 0 ────────────────────────────
        ecg = np.nan_to_num(ecg, nan=0.0, posinf=0.0, neginf=0.0)

        # ── Lead reordering ─────────────────────────────────────────────────────
        sig_names = fields.get("sig_name", [])
        lead_to_idx = {str(n): i for i, n in enumerate(sig_names)}
        if any(l not in lead_to_idx for l in STANDARD_LEADS):
            return None                                 # shouldn't happen after cohort check
        reorder = [lead_to_idx[l] for l in STANDARD_LEADS]
        ecg = ecg[reorder, :]

        # ── Resample to 500 Hz ──────────────────────────────────────────────────
        fs = int(round(float(fields.get("fs", TARGET_SR))))
        if fs != TARGET_SR:
            n_target = int(round(ecg.shape[1] * (TARGET_SR / fs)))
            ecg = scipy.signal.resample(ecg, n_target, axis=1).astype(np.float32)

        # ── Crop or zero-pad to exactly target_samples ────────────────────────────
        n = ecg.shape[1]
        if n > target_samples:
            ecg = ecg[:, :target_samples]
        elif n < target_samples:
            ecg = np.pad(ecg, ((0, 0), (0, target_samples - n)), constant_values=0.0)

        # ── Optional: Z-score per lead (prevent division by zero on flatlines) ──
        if normalize:
            for i in range(ecg.shape[0]):
                std = ecg[i].std()
                if std > 1e-8:
                    ecg[i] = (ecg[i] - ecg[i].mean()) / std
                else:
                    ecg[i] = 0.0          # flatline lead → leave as zero

        ecg = ecg.astype(np.float32)
        assert ecg.shape == (12, target_samples), f"Bad shape {ecg.shape}"

        # ── Save ────────────────────────────────────────────────────────────────
        # Sharded writer: hand the array back instead of wriOnly one shard is
        # ever in flight, and the total file count is n/shard_size notples into one large .npy. Peak loose files on
        # disk stays ~1 instead of len(df).
        if return_array:
            return {
                "row_idx":        row_idx,
                "array":          ecg,
                # Identical to the size a single-sample .npy would report, so the
                # manifest size column (and task.min_sample_size filtering) keeps
                # exactly the same semantics as the per-sample layout.
                "file_size":      int(ecg.nbytes + 128),
                "label":          int(label),
                "BDSPPatientID":  bdsp_id,
                "ECGAcquisitionTime": acq_time,
                "record_stem":    stem,
                "lead_sums":      ecg.astype(np.float64).sum(axis=1),
                "lead_sq_sums":   np.square(ecg.astype(np.float64)).sum(axis=1),
                "n_time":         int(ecg.shape[1]),
            }

        np.save(out_path, ecg)
        file_size = out_path.stat().st_size

        return {
            "row_idx":        row_idx,
            "sample_filename": sample_filename,
            "file_size":      file_size,
            "label":          int(label),
            "BDSPPatientID":  bdsp_id,
            "ECGAcquisitionTime": acq_time,
            "record_stem":    stem,
            # Per-lead sums over (leads x time), used to accumulate the global
            # train_stats incrementally while shards are written, WITHOUT a
            # second full re-read of the training set. Computed exactly as
            # _compute_train_stats does it (float64, axis=1).
            "lead_sums":      ecg.astype(np.float64).sum(axis=1),
            "lead_sq_sums":   np.square(ecg.astype(np.float64)).sum(axis=1),
            "n_time":         int(ecg.shape[1]),
        }

    except Exception as exc:
        return {"error": str(exc), "filename": filename}


# ─────────────────────────────────── SPLITTING ──────────────────────────────────

def _patient_stratified_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    random_state: int = RANDOM_SEED,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Return (train_ids, val_ids, test_ids) Series of BDSPPatientID."""
    patient_labels = (
        df.groupby("BDSPPatientID")["mace_1yr"]
        .max()                           # patient is positive if any ECG is positive
        .reset_index()
    )
    patients = patient_labels["BDSPPatientID"].values
    labels   = patient_labels["mace_1yr"].values

    train_pids, temp_pids, _, temp_labels = train_test_split(
        patients, labels,
        test_size=(1 - train_frac),
        random_state=random_state,
        stratify=labels,
    )
    val_pids, test_pids = train_test_split(
        temp_pids,
        test_size=0.5,
        random_state=random_state,
        stratify=temp_labels,
    )
    return (
        pd.Series(train_pids, name="BDSPPatientID"),
        pd.Series(val_pids,   name="BDSPPatientID"),
        pd.Series(test_pids,  name="BDSPPatientID"),
    )


# ─────────────────────────────── ARTIFACT CREATION ──────────────────────────────

def _process_split(
    df: pd.DataFrame,
    split: str,
    out_dir: Path,
    n_workers: int,
    duration_sec: float,
    skip_flat_leads: bool = False,
    normalize: bool = True,
) -> dict:
    """Process all ECGs in one split: save .npy files, manifest, labels, metadata."""
    manifest_dir = out_dir / f"{split}_manifest"
    labels_dir   = out_dir / f"{split}_labels"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    log.info(f"[{split}] Processing {len(df):,} ECGs with {n_workers} workers ...")

    # Build task list — use a stable sequential row index as the sample ID
    tasks = [
        (
            i,
            row.hospital_site,
            row.FileName,
            row.BDSPPatientID,
            row.ECGAcquisitionTime,
            row.mace_1yr,
            str(out_dir),
            split,
            duration_sec,
            normalize,
        )
        for i, row in enumerate(df.itertuples(index=False))
    ]

    results       = []
    failed        = 0
    failed_sample = []

    # Use ThreadPoolExecutor — wfdb I/O is the bottleneck, not CPU.
    # ThreadPool avoids ProcessPool fork/spawn hangs with NFS.
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futures = [pool.submit(_process_one, t) for t in tasks]
        for fut in tqdm(
            futures,
            total=len(futures),
            desc=f"{split} waveforms",
            unit="ECG",
        ):
            try:
                res = fut.result()
            except Exception:
                res = {"error": "worker crash"}
            if res is None or isinstance(res, dict) and "error" in res:
                failed += 1
                if failed <= 10:
                    failed_sample.append(res)
            else:
                results.append(res)

    if failed_sample:
        log.warning(f"[{split}] First failed samples: {failed_sample}")

    # Sort by row_idx so manifest order is deterministic
    results.sort(key=lambda r: r["row_idx"])

    # Re-number samples sequentially (gaps appear where processing failed)
    manifest_lines = []
    labels         = []
    metadata_rows  = []

    for new_idx, r in enumerate(results):
        old_fname = r["sample_filename"]                        # sample_XXXXXX.npy (original)
        new_fname = f"sample_{new_idx:06d}.npy"
        old_path  = manifest_dir / old_fname
        new_path  = manifest_dir / new_fname
        if old_fname != new_fname:
            old_path.rename(new_path)
        file_size = new_path.stat().st_size

        manifest_lines.append(f"{new_fname}\t{file_size}")
        labels.append(r["label"])
        metadata_rows.append({
            "sample_id":         f"sample_{new_idx:06d}",
            "BDSPPatientID":     r["BDSPPatientID"],
            "ECGAcquisitionTime": r["ECGAcquisitionTime"],
            "record_stem":       r["record_stem"],
            "mace_1yr":          r["label"],
        })

    # ── manifest .tsv ────────────────────────────────────────────────────────────
    tsv_path = out_dir / f"{split}.tsv"
    with open(tsv_path, "w") as f:
        f.write(str(manifest_dir) + "\n")
        for line in manifest_lines:
            f.write(line + "\n")

    # ── labels ───────────────────────────────────────────────────────────────────
    y = np.array(labels, dtype=np.float32)
    np.save(labels_dir / "y.npy", y)

    pd.DataFrame({"name": ["MACE"], "idx": [0]}).to_csv(
        labels_dir / "label_def.csv", index=False
    )

    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    pos_weight = n_neg / (n_pos + 1e-8)
    (labels_dir / "pos_weight.txt").write_text(str(pos_weight))

    # ── metadata CSV ─────────────────────────────────────────────────────────────
    pd.DataFrame(metadata_rows).to_csv(
        out_dir / f"{split}_metadata.csv", index=False
    )

    prevalence = float(n_pos / len(y)) if len(y) else 0.0
    log.info(
        f"[{split}] Done: {len(y):,} samples  |  "
        f"pos={n_pos:,} ({100*prevalence:.2f}%)  |  "
        f"failed={failed:,}  |  pos_weight={pos_weight:.4f}"
    )
    return {
        "split":       split,
        "n_samples":   int(len(y)),
        "n_positive":  n_pos,
        "n_negative":  n_neg,
        "prevalence":  prevalence,
        "pos_weight":  pos_weight,
        "n_failed":    failed,
        "tsv":         str(tsv_path),
        "labels_dir":  str(labels_dir),
    }


# ──────────────────── SHARDED WRITER (FEW LARGE FILES) ──────────────────────

def _process_split_sharded(
    df: pd.DataFrame,
    split: str,
    out_dir: Path,
    shard_size: int,
    n_workers: int,
    duration_sec: float,
    normalize: bool = True,
    return_stats: bool = False,
) -> dict:
    """Write MANY samples per .npy shard instead of one file per sample.

    Batch = one shard. Workers load/clean/resample in parallel and RETURN the
    arrays; the parent stacks them and writes one (M, 12, 2500) float32 .npy.
    Only one shard is in flight at a time, and the total file count is
    ceil(len(df)/shard_size) (~846) instead of len(df) (9.17M).

    That peak is the binding constraint on BeeGFS: file COUNT, not bytes, is
    what costs (mksquashfs manages ~9 files/s on small files, and millions of
    loose files also put the filesystem under migration pressure).

    Manifest entries are "<split>_shard_%04d.npy#<row>", resolved by
    raw_ecg_dataset.FileECGDataset.__getitem__ through a cached memmap. The tsv
    size column is the per-sample .npy-equivalent size, identical to the
    per-sample layout, so min_sample_size filtering is unchanged.

    No squashfs, no FUSE mounts, no packing step.
    """
    from concurrent.futures import ThreadPoolExecutor

    out_dir = Path(out_dir)
    n = len(df)
    n_shards = max(1, (n + shard_size - 1) // shard_size)
    log.info(f"[{split}] SHARDED mode: {n:,} ECGs -> {n_shards} shard(s) of "
             f"~{shard_size:,} samples (1 shard in flight at a time)")

    manifest_lines: list[str] = []
    labels: list[int] = []
    metadata_rows: list[dict] = []
    failed = 0
    failed_sample: list = []
    stats_sums = stats_sq = stats_cnt = None

    for sh in range(n_shards):
        lo = sh * shard_size
        hi = min(lo + shard_size, n)
        sub = df.iloc[lo:hi].reset_index(drop=True)
        shard_name = f"{split}_shard_{sh:04d}.npy"
        shard_path = out_dir / shard_name

        tasks = [
            (i, row.hospital_site, row.FileName, row.BDSPPatientID,
             row.ECGAcquisitionTime, row.mace_1yr,
             str(out_dir), split, duration_sec, normalize, True)
            for i, row in enumerate(sub.itertuples(index=False))
        ]

        results = []
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futures = [pool.submit(_process_one, t) for t in tasks]
            for fut in tqdm(futures, desc=f"{split} shard {sh+1}/{n_shards}",
                            unit="ECG"):
                try:
                    res = fut.result()
                except Exception:
                    res = {"error": "worker crash"}
                if res is None or (isinstance(res, dict) and "error" in res):
                    failed += 1
                    if len(failed_sample) < 10:
                        failed_sample.append(res)
                else:
                    results.append(res)

        results.sort(key=lambda r: r["row_idx"])
        if not results:
            log.warning(f"[{split}] shard {sh+1}: no successful samples; skipped")
            continue

        arr = np.stack([r["array"] for r in results]).astype(np.float32, copy=False)
        np.save(shard_path, arr)
        log.info(f"[{split}] wrote {shard_name}: shape={arr.shape} "
                 f"({shard_path.stat().st_size/1e9:.2f} GB)")

        for row_i, r in enumerate(results):
            manifest_lines.append(f"{shard_name}#{row_i}\t{r['file_size']}")
            labels.append(r["label"])
            metadata_rows.append({
                "sample_id":          f"{shard_name}#{row_i}",
                "BDSPPatientID":      r["BDSPPatientID"],
                "ECGAcquisitionTime": r["ECGAcquisitionTime"],
                "record_stem":        r["record_stem"],
                "mace_1yr":           r["label"],
            })
            if return_stats:
                ls = np.asarray(r["lead_sums"], dtype=np.float64)
                lq = np.asarray(r["lead_sq_sums"], dtype=np.float64)
                lc = np.full(ls.shape[0], r["n_time"], dtype=np.float64)
                if stats_sums is None:
                    stats_sums, stats_sq, stats_cnt = ls, lq, lc
                else:
                    stats_sums += ls
                    stats_sq += lq
                    stats_cnt += lc
        del arr, results

    if failed_sample:
        log.warning(f"[{split}] First failed samples: {failed_sample}")

    labels_dir = out_dir / f"{split}_labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    y = np.array(labels, dtype=np.float32)
    np.save(labels_dir / "y.npy", y)
    pd.DataFrame({"name": ["MACE"], "idx": [0]}).to_csv(
        labels_dir / "label_def.csv", index=False
    )
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    pos_weight = n_neg / (n_pos + 1e-8)
    (labels_dir / "pos_weight.txt").write_text(str(pos_weight))

    tsv_path = out_dir / f"{split}.tsv"
    with open(tsv_path, "w") as f:
        f.write(str(out_dir) + "\n")
        for line in manifest_lines:
            f.write(line + "\n")

    pd.DataFrame(metadata_rows).to_csv(out_dir / f"{split}_metadata.csv", index=False)

    if return_stats and stats_sums is not None:
        mean = stats_sums / stats_cnt
        var = np.maximum((stats_sq / stats_cnt) - np.square(mean), 1e-12)
        std = np.maximum(np.sqrt(var), 1e-6)
        stats_dir = out_dir / "train_stats"
        stats_dir.mkdir(parents=True, exist_ok=True)
        (stats_dir / "mean.txt").write_text("\n".join(f"{v:.10g}" for v in mean) + "\n")
        (stats_dir / "std.txt").write_text("\n".join(f"{v:.10g}" for v in std) + "\n")
        log.info(f"Train stats (per-lead): mean={np.round(mean, 6)} "
                 f"std={np.round(std, 6)}")

    prevalence = float(n_pos / len(y)) if len(y) else 0.0
    log.info(f"[{split}] Done (sharded): {len(y):,} samples | "
             f"pos={n_pos:,} ({100*prevalence:.2f}%) | failed={failed:,} | "
             f"pos_weight={pos_weight:.4f} | shards={n_shards}")
    return {
        "split": split, "n_samples": int(len(y)), "n_positive": n_pos,
        "n_negative": n_neg, "prevalence": prevalence, "pos_weight": pos_weight,
        "n_failed": failed, "tsv": str(tsv_path), "labels_dir": str(labels_dir),
        "n_shards": n_shards, "shard_size": shard_size, "layout": "sharded",
    }


def _compute_train_stats(out_dir: Path, duration_sec: float) -> None:
    """Compute per-lead mean and std over all training samples and write train_stats/.

    Matches MIMIC's generate_train_stats._compute_stats_from_manifest exactly:
    per-lead population mean/std over all (sample x time) values, one value per
    lead (12 lines), consumed by task.normalize via raw_ecg_dataset.py.
    """
    target_samples = int(TARGET_SR * duration_sec)
    manifest_dir = out_dir / "train_manifest"
    npy_files    = sorted(manifest_dir.glob("*.npy"))
    if not npy_files:
        log.warning("No train .npy files found; skipping train_stats.")
        return

    log.info(f"Computing per-lead train stats over {len(npy_files):,} files ...")
    sums    = None
    sq_sums = None
    counts  = None

    for p in tqdm(npy_files, desc="train stats", unit="ECG"):
        x = np.load(p).astype(np.float64)
        lead_sums     = x.sum(axis=1)
        lead_sq_sums  = np.square(x).sum(axis=1)
        lead_counts   = np.full(x.shape[0], x.shape[1], dtype=np.float64)

        if sums is None:
            sums    = lead_sums
            sq_sums = lead_sq_sums
            counts  = lead_counts
        else:
            sums    += lead_sums
            sq_sums += lead_sq_sums
            counts  += lead_counts

    mean = sums / counts
    var  = (sq_sums / counts) - np.square(mean)
    var  = np.maximum(var, 1e-12)
    std  = np.sqrt(var)
    std  = np.maximum(std, 1e-6)

    stats_dir = out_dir / "train_stats"
    stats_dir.mkdir(exist_ok=True)
    (stats_dir / "mean.txt").write_text("\n".join(f"{v:.10g}" for v in mean) + "\n")
    (stats_dir / "std.txt").write_text("\n".join(f"{v:.10g}" for v in std) + "\n")
    log.info(f"Train stats (per-lead): mean={np.round(mean, 6)}  std={np.round(std, 6)}")


# ──────────────────────────────────── MAIN ──────────────────────────────────────

def main(cohort_csv: str, out_dir_str: str, n_workers: int, duration_sec: float = 5.0,
         test_only: bool = False, normalize: bool = True,
         shard_size: int | None = None) -> None:
    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)
    target_samples = int(TARGET_SR * duration_sec)

    # ── 1. Load cohort ────────────────────────────────────────────────────────────
    log.info(f"Loading cohort: {cohort_csv}")
    df = pd.read_csv(cohort_csv)
    log.info(f"Cohort: {len(df):,} ECGs  |  {df['BDSPPatientID'].nunique():,} patients")

    overall_prev = float(df["mace_1yr"].mean())
    log.info(f"Overall MACE prevalence: {100*overall_prev:.2f}%")

    if test_only:
        # ── Test-only mode: entire cohort → test set (external validation) ────────
        log.info("Test-only mode: assigning ALL data to test split (no train/val)")
        test_df = df.reset_index(drop=True)
        log.info(f"  test : {len(test_df):>8,} ECGs  |  "
                 f"{test_df['BDSPPatientID'].nunique():>7,} patients  |  "
                 f"prevalence={100*overall_prev:.2f}%")

        result = _process_split(test_df, "test", out_dir, n_workers, duration_sec,
                                normalize=normalize)
        summary_parts = [result]

    else:
        # ── 2. Patient-level stratified split 70/15/15 ─────────────────────────────
        log.info("Building patient-level 70/15/15 stratified split ...")
        train_pids, val_pids, test_pids = _patient_stratified_split(df)

        train_df = df[df["BDSPPatientID"].isin(train_pids)].reset_index(drop=True)
        val_df   = df[df["BDSPPatientID"].isin(val_pids)].reset_index(drop=True)
        test_df  = df[df["BDSPPatientID"].isin(test_pids)].reset_index(drop=True)

        for name, sdf in [("train", train_df), ("val", val_df), ("test", test_df)]:
            n, p = len(sdf), float(sdf["mace_1yr"].mean())
            log.info(f"  {name:5s}: {n:>8,} ECGs  |  {sdf['BDSPPatientID'].nunique():>7,} patients  |  prevalence={100*p:.2f}%")

        # ── 3 & 4. Process each split ────────────────────────────────────────────────
        summary_parts = []
        if shard_size:
            # SHARDED (preferred): many samples per .npy, so the peak number of
            # files on disk is ~1 (the shard being written) instead of len(df) =
            # 9.17M. train_stats are accumulated while writing, so the old
            # second full re-read pass is not needed.
            log.info(f"SHARDED mode: {shard_size:,} samples per shard file")
            for split, sdf in [("train", train_df), ("val", val_df), ("test", test_df)]:
                summary_parts.append(
                    _process_split_sharded(
                        sdf, split, out_dir, shard_size, n_workers, duration_sec,
                        normalize=normalize, return_stats=(split == "train"),
                    )
                )
        else:
            for split, sdf in [("train", train_df), ("val", val_df), ("test", test_df)]:
                result = _process_split(sdf, split, out_dir, n_workers, duration_sec,
                                        normalize=normalize)
                summary_parts.append(result)

            # ── 5. Global train stats ───────────────────────────────────────────────
            _compute_train_stats(out_dir, duration_sec)

    # ── 6. Dataset summary JSON ───────────────────────────────────────────────────
    summary = {
        "cohort_csv":   cohort_csv,
        "out_dir":      str(out_dir),
        "target_sr":    TARGET_SR,
        "duration_sec": duration_sec,
        "target_shape": [12, target_samples],
        "normalization": ("per-lead z-score (mean/std of each lead independently)" if normalize
                          else "none (raw mV; runtime global per-lead stats in train_stats/)"),
        "splits":       summary_parts,
    }
    summary_path = out_dir / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    log.info(f"Summary written: {summary_path}")

    log.info("\n" + "=" * 60)
    log.info("DATASET PREPARATION COMPLETE")
    log.info("=" * 60)
    for s in summary_parts:
        log.info(
            f"  {s['split']:5s}: {s['n_samples']:>8,} samples  "
            f"pos={s['n_positive']:,} ({100*s['prevalence']:.2f}%)  "
            f"pos_weight={s['pos_weight']:.4f}"
        )
    log.info(f"  Output: {out_dir}")
    log.info("=" * 60)


# ────────────────────────────────── ENTRY POINT ─────────────────────────────────

if __name__ == "__main__":
    _default_cohort = str(
        Path(__file__).parent / "heedb_clean_cohort.csv"
    )
    _default_out = str(
        Path(__file__).parent / "data" / "heedb_fairseq"
    )

    parser = argparse.ArgumentParser(
        description="Prepare HEEDB cohort for fairseq-signals fine-tuning"
    )
    parser.add_argument(
        "--cohort",
        default=_default_cohort,
        help="Path to heedb_clean_cohort.csv (default: heedb_v5/heedb_clean_cohort.csv)",
    )
    parser.add_argument(
        "--out-dir",
        default=_default_out,
        help="Output directory (default: heedb_v5/data/heedb_fairseq/)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=32,
        help="Parallel worker processes for waveform loading (default: 32)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=5.0,
        help="ECG duration in seconds (default: 5; use 10 for 10-second segments)",
    )
    parser.add_argument(
        "--test-only",
        action="store_true",
        help="Put ALL data into test split (no train/val); for external validation datasets",
    )
    parser.add_argument(
        "--no-zscore",
        action="store_true",
        help="Store raw mV waveforms (no per-lead z-score). Use with task.normalize=true "
             "and per-lead train_stats/mean.txt+std.txt (MIMIC-style runtime normalization).",
    )
    parser.add_argument(
        "--shard-size",
        type=int,
        default=None,
        help="SHARDED mode: samples per .npy shard file. Writes one large "
             "(M, 12, 2500) float32 array per shard instead of one file per "
             "sample, so the total file count is ~846 rather than 9.17M, with "
             "only one shard in flight at a time. Manifest entries become "
             "'<shard>.npy#<row>'. Recommended: 10000 (~917 files for 9.17M).",
    )
    args = parser.parse_args()
    main(args.cohort, args.out_dir, args.workers, duration_sec=args.duration,
         test_only=args.test_only, normalize=not args.no_zscore,
         shard_size=args.shard_size)
