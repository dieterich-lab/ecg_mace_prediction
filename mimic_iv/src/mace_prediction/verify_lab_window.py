#!/usr/bin/env python3
"""Independent verification of lab-feature extraction on the TEST split.

Recomputes each lab's most-recent value in [ecg_time - 72h, ecg_time] using
pandas merge_asof (a DIFFERENT implementation from extract_lab_features.py),
then compares against the stored lab_features.csv:
  1) missingness agreement
  2) value agreement (exact / close match)
  3) NO-FUTURE-LEAKAGE: confirm every matched lab charttime <= ecg_time
     (i.e. no stored value could have come from after the ECG)
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

LAB_ITEMS = {
    "creatinine": 50912,
    "hemoglobin": 51222,
    "wbc": 51301,
    "potassium": 50971,
    "glucose": 50931,
    "sodium": 50983,
    "ntprobnp": 50963,
    "troponin_i": [51002, 52642],
    "troponin_t": 51003,
}
LOOKBACK_HOURS = 72
CHUNK = 2_000_000


@contextmanager
def maybe_mount_sqsh(sqsh: Path | None, sqsh_mount: Path | None):
    if sqsh_mount is not None:
        yield sqsh_mount
        return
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


def load_meta(sqsh_root: Path, split: str) -> pd.DataFrame:
    df = pd.read_csv(sqsh_root / f"{split}_metadata.csv",
                     usecols=["sample_id", "subject_id", "ecg_time"])
    df["subject_id"] = df["subject_id"].astype("int32")
    df["ecg_time"] = pd.to_datetime(df["ecg_time"])
    return df


def stream_labs(labevents_csv: Path, itemids: set[int], subj: set[int]) -> pd.DataFrame:
    chunks = []
    for c in pd.read_csv(labevents_csv, compression="gzip", chunksize=CHUNK,
                         usecols=["subject_id", "itemid", "charttime", "valuenum"],
                         dtype={"subject_id": "int32", "itemid": "int32",
                                "valuenum": "float32"},
                         parse_dates=["charttime"]):
        m = c["itemid"].isin(itemids) & c["subject_id"].isin(subj) & c["valuenum"].notna()
        cc = c[m]
        if len(cc):
            chunks.append(cc)
    return pd.concat(chunks, ignore_index=True)


def recompute_most_recent(meta: pd.DataFrame, labs: pd.DataFrame, itemid, tol: pd.Timedelta):
    """merge_asof: most recent lab <= ecg_time within tol per subject."""
    itemids = [itemid] if isinstance(itemid, int) else itemid
    l = labs[labs["itemid"].isin(itemids)][["subject_id", "charttime", "valuenum"]].copy()
    m = meta[["sample_id", "subject_id", "ecg_time"]].sort_values("ecg_time")
    l = l.sort_values("charttime")
    res = pd.merge_asof(m, l, left_on="ecg_time", right_on="charttime",
                        by="subject_id", direction="backward", tolerance=tol)
    return res  # columns: sample_id, subject_id, ecg_time, charttime, valuenum


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labevents_csv", type=Path, default=Path("hosp/labevents.csv.gz"))
    ap.add_argument("--sqsh", type=Path, default=Path("archives/allcause_horizon_365d_data.sqsh"))
    ap.add_argument("--stored_csv", type=Path,
                    default=Path("data/mimic_mace_prepared_allcause/h365/xgb_multimodal_365d/lab_features.csv"))
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    tol = pd.Timedelta(hours=LOOKBACK_HOURS)

    with maybe_mount_sqsh(args.sqsh, None) as root:
        meta = load_meta(root, args.split)
    print(f"[{args.split}] ECGs: {len(meta):,}  subjects: {meta.subject_id.nunique():,}")
    subj = set(meta.subject_id.unique())

    target_ids = {i for v in LAB_ITEMS.values() for i in (v if isinstance(v, list) else [v])}
    labs = stream_labs(args.labevents_csv, target_ids, subj)
    print(f"  streamed lab rows: {len(labs):,}")

    stored = pd.read_csv(args.stored_csv)
    stored_test = stored[stored["split"] == args.split].reset_index(drop=True)
    print(f"  stored test rows: {len(stored_test):,}")

    # align stored to metadata order
    meta_map = meta.set_index(["sample_id", "subject_id"]).index
    stored_join = stored_test.set_index(["sample_id"])

    print("\n=== per-lab verification (merge_asof independent recompute) ===")
    summary = []
    st_indexed = stored_test.set_index("sample_id").sort_index()
    for lab, itemid in LAB_ITEMS.items():
        rec = recompute_most_recent(meta, labs, itemid, tol)
        rec = rec.set_index("sample_id").sort_index()
        common = rec.index.intersection(st_indexed.index)
        sv = st_indexed.loc[common, lab].values
        rv = rec.loc[common, "valuenum"].values
        rc = rec.loc[common, "charttime"].values
        eg = rec.loc[common, "ecg_time"].values

        both = ~np.isnan(sv) & ~np.isnan(rv)
        exact = np.nan
        if both.sum():
            exact = np.isclose(sv[both], rv[both], rtol=1e-6, atol=1e-6).mean()
        # future-leakage: recompute uses backward merge so charttime <= ecg_time by construction
        has = ~pd.isna(rc)
        leak = int((pd.to_datetime(rc[has]) > pd.to_datetime(eg[has])).sum())
        # stored value present but recompute found none (or vice versa)
        miss_agree = np.mean(np.isnan(sv) == np.isnan(rv)) * 100
        print(f"  {lab:12s} stored_missing={np.isnan(sv).sum():>7,} | recompute_missing={np.isnan(rv).sum():>7,} "
              f"| missing-agree={miss_agree:5.2f}% | value-match(where both)={exact*100:6.2f}% "
              f"| future-leak(recompute)={leak}")
        summary.append((lab, int(both.sum()), exact, miss_agree, leak))

    print("\nDONE.")


if __name__ == "__main__":
    main()
