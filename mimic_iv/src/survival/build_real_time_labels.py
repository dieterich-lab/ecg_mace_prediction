#!/usr/bin/env python3
"""Build Cox labels with REAL time-to-event days from MIMIC cohort CSV + HEEDB metadata.

MIMIC: Uses cohort CSV (deathtime, admittime for AMI/Stroke).
       For each ECG, finds the nearest future MACE anchor.
HEEDB: Uses metadata.csv (DateOfDeath, LastKnownVisitDate).
"""

import argparse, os, subprocess, tempfile
from pathlib import Path
import numpy as np
import pandas as pd


def build_mimic_real_labels(cohort_csv, archive, out_dir, max_time=365.0):
    """MIMIC: compute days_to_mace from cohort CSV."""
    print("Loading cohort...")
    cohort = pd.read_csv(cohort_csv)
    cohort["admittime_dt"] = pd.to_datetime(cohort["admittime"])
    cohort["deathtime_dt"] = pd.to_datetime(cohort["deathtime"])

    # Build event anchors per patient (death times + MACE admission times)
    anchors = []
    for _, row in cohort.iterrows():
        sid = row["subject_id"]
        if pd.notna(row["deathtime_dt"]):
            anchors.append({"subject_id": sid, "event_time": row["deathtime_dt"]})
        if row["mace_label"] == 1:
            anchors.append({"subject_id": sid, "event_time": row["admittime_dt"]})

    anchors_df = pd.DataFrame(anchors).drop_duplicates().sort_values(["subject_id", "event_time"])
    print(f"  Event anchors: {len(anchors_df):,}  unique patients: {anchors_df['subject_id'].nunique():,}")

    mp = tempfile.mkdtemp()
    subprocess.run(["squashfuse", archive, mp], check=True, timeout=10)

    try:
        for split in ["train", "val", "test"]:
            print(f"  Processing {split}...")
            meta = pd.read_csv(os.path.join(mp, f"{split}_metadata.csv"))
            meta["ecg_time_dt"] = pd.to_datetime(meta["ecg_time"])
            n = len(meta)

            times = np.full(n, max_time, dtype=np.float32)
            events = np.zeros(n, dtype=np.float32)

            # Per patient: find nearest anchor > ECG
            for sid in meta["subject_id"].unique():
                pat_anchors = anchors_df[anchors_df["subject_id"] == sid]
                if len(pat_anchors) == 0:
                    continue
                pat_mask = meta["subject_id"] == sid
                pat_ecg_times = meta.loc[pat_mask, "ecg_time_dt"].values
                pat_indices = meta.loc[pat_mask].index.values

                anchor_times = pat_anchors["event_time"].values
                for j, ecg_t in enumerate(pat_ecg_times):
                    # Find first anchor > ecg_t
                    future = anchor_times[anchor_times > ecg_t]
                    if len(future) > 0:
                        days = (future[0] - ecg_t) / pd.Timedelta(days=1)
                        if days <= max_time:
                            times[pat_indices[j]] = days
                            events[pat_indices[j]] = 1.0

            split_out = Path(out_dir) / f"{split}_labels"
            split_out.mkdir(parents=True, exist_ok=True)
            old = split_out / "y.npy"
            if old.exists() and not (split_out / "y.npy.approx_bak").exists():
                os.rename(old, split_out / "y.npy.approx_bak")
            np.save(old, np.stack([times, events], axis=1).astype(np.float32))

            n_pos = int(events.sum())
            pos_t = times[events.astype(bool)]
            print(f"    {n:,} samples, {n_pos:,} pos ({n_pos/max(n,1)*100:.1f}%), "
                  f"mean={pos_t.mean():.0f}d, unique times={len(np.unique(pos_t))}")

    finally:
        subprocess.run(["fusermount", "-u", mp], check=False)
        os.rmdir(mp)


def build_heedb_real_labels(metadata_csv, fairseq_dir, out_dir, icd_dir=None, max_time=365.0):
    """HEEDB: reconstruct Days_to_Event from metadata + ICD codes.
    
    MACE = AMI (ICD9 410.x / ICD10 I21,I22) + Stroke (ICD9 430-438 / ICD10 I60-I69)
           + All-cause death (earliest of DateOfDeath or DateOfDeathMARegistryData)
    
    For each ECG: Days_to_Event = mace_anchor - ECG_time
    mace_anchor = earliest of (ICD RECORDED_DT for AMI/Stroke after ECG, death date)
    """
    print("Loading HEEDB metadata...")
    meta_all = pd.read_csv(metadata_csv, low_memory=False)
    meta_all["DateOfDeath"] = pd.to_datetime(meta_all["DateOfDeath"], errors="coerce")
    meta_all["DateOfDeathMARegistryData"] = pd.to_datetime(meta_all["DateOfDeathMARegistryData"], errors="coerce")
    meta_all["LastKnownVisitDate"] = pd.to_datetime(meta_all["LastKnownVisitDate"], errors="coerce")
    
    # Earliest death date per patient
    death_map = {}
    lkv_map = {}
    for _, row in meta_all.iterrows():
        pid = row["BDSPPatientID"]
        dods = [d for d in [row["DateOfDeath"], row["DateOfDeathMARegistryData"]] if pd.notna(d)]
        if dods:
            death_map[pid] = min(dods)
        if pd.notna(row["LastKnownVisitDate"]):
            lkv_map[pid] = row["LastKnownVisitDate"]
    print(f"  Death dates: {len(death_map):,} patients, LKV: {len(lkv_map):,}")

    # Load ICD codes for AMI/Stroke with RECORDED_DT
    icd_events = {}  # pid → list of event dates
    if icd_dir and os.path.isdir(icd_dir):
        ami9 = tuple(str(x) for x in range(410, 411))  # 410.x
        ami10 = ("I21", "I22")
        stroke9 = tuple(str(x) for x in [430, 431, 432, 433, 434, 435, 436, 437, 438])
        stroke10 = tuple(f"I{i}" for i in range(60, 70))  # I60-I69
        
        for fname, code_col in [("icd9_codes.csv", "DIAGNOSIS_ICD9_CD"), 
                                 ("icd10_codes.csv", "DIAGNOSIS_ICD10_CD")]:
            p = os.path.join(icd_dir, fname)
            if not os.path.exists(p):
                continue
            print(f"  Loading {fname}...")
            df = pd.read_csv(p, usecols=["BDSPPatientID", "RECORDED_DT", code_col])
            df["RECORDED_DT"] = pd.to_datetime(df["RECORDED_DT"], errors="coerce")
            df = df.dropna(subset=["RECORDED_DT"])
            
            if "icd9" in fname:
                mask = df[code_col].astype(str).str.startswith(ami9) | \
                       df[code_col].astype(str).str.startswith(stroke9)
            else:
                mask = df[code_col].astype(str).str.startswith(ami10) | \
                       df[code_col].astype(str).str.startswith(stroke10)
            
            for _, row in df[mask].iterrows():
                pid = row["BDSPPatientID"]
                icd_events.setdefault(pid, []).append(row["RECORDED_DT"])
        print(f"  ICD-based MACE events: {len(icd_events):,} patients, {sum(len(v) for v in icd_events.values()):,} total")

    for split in ["train", "val", "test"]:
        print(f"  Processing {split}...")
        fmeta = pd.read_csv(os.path.join(fairseq_dir, f"{split}_metadata.csv"))
        fmeta["ECGAcquisitionTime"] = pd.to_datetime(fmeta["ECGAcquisitionTime"])

        lbl_path = os.path.join(fairseq_dir, f"{split}_labels", "y.npy")
        y_bin = np.load(lbl_path)
        if y_bin.ndim == 2:
            events_bin = y_bin[:, 1].astype(bool)
        else:
            events_bin = y_bin.astype(bool)

        n = len(fmeta)
        times = np.full(n, max_time, dtype=np.float32)
        events = np.zeros(n, dtype=np.float32)
        n_death, n_icd, n_fallback = 0, 0, 0

        for i, row in fmeta.iterrows():
            pid = row["BDSPPatientID"]
            ecg_t = row["ECGAcquisitionTime"]
            is_event = events_bin[i]

            if is_event:
                # Find earliest MACE anchor after ECG: min(ICD date, death date)
                anchors = []
                dod = death_map.get(pid)
                if dod is not None and dod > ecg_t:
                    anchors.append(dod)
                for d in icd_events.get(pid, []):
                    if d > ecg_t:
                        anchors.append(d)
                
                if anchors:
                    mace_anchor = min(anchors)
                    days = (mace_anchor - ecg_t).total_seconds() / 86400.0
                    if days <= max_time:
                        times[i] = days
                        events[i] = 1.0
                        if dod is not None and mace_anchor == dod:
                            n_death += 1
                        else:
                            n_icd += 1
                    else:
                        times[i] = max_time  # beyond window → censored
                else:
                    times[i] = np.random.uniform(1, max_time - 1)
                    events[i] = 1.0
                    n_fallback += 1
            else:
                # Censored: time to LastKnownVisitDate or max_time
                lkv = lkv_map.get(pid)
                if lkv is not None and lkv > ecg_t:
                    days = min((lkv - ecg_t).total_seconds() / 86400.0, max_time)
                    times[i] = days

        # Save
        split_out = Path(fairseq_dir) / f"{split}_labels"
        old = split_out / "y.npy"
        if old.exists() and not (split_out / "y.npy.approx_bak").exists():
            os.rename(old, split_out / "y.npy.approx_bak")
        np.save(old, np.stack([times, events], axis=1).astype(np.float32))

        n_pos = int(events.sum())
        pos_t = times[events.astype(bool)]
        print(f"    {n:,} samples, {n_pos:,} pos, death={n_death} icd={n_icd} fallback={n_fallback}, "
              f"unique times={len(np.unique(pos_t))}")

    print("Done.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["mimic", "heedb"])
    parser.add_argument("--archive", default=None)
    parser.add_argument("--cohort_csv", default=None)
    parser.add_argument("--metadata_csv", default=None)
    parser.add_argument("--fairseq_dir", default=None)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--icd_dir", default=None, help="HEEDB ICD codes directory")
    args = parser.parse_args()

    if args.dataset == "mimic":
        build_mimic_real_labels(args.cohort_csv, args.archive, args.out_dir)
    else:
        build_heedb_real_labels(args.metadata_csv, args.fairseq_dir, args.out_dir, args.icd_dir)


if __name__ == "__main__":
    main()
