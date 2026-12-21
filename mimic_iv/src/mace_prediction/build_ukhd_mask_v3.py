#!/usr/bin/env python3
"""UKHD evaluation mask v3: full 1-year window AND real follow-up for event-free ECGs.

Same labelling rule as every other cohort in the paper:
  * ECG must lie >= 365 d before the data cutoff (2026-03-30)   [= v2 full-window mask]
  * label 1 (MACE within 365 d)                                -> kept
  * label 0 needs t_end >= ECG + 365 d, where t_end = last real contact with UKHD:
    admission/discharge (03a), outpatient visit (03b), diagnosis (04), procedure (05),
    lab test (lab_data), any ECG of the patient (EKGs.zip file names), or date of death.
    Dates after the cutoff are ignored (e.g. planned future appointments).

The previous builder (prepare_heidelberg_external_eval.py [5b]) used the data cutoff as
t_end for every living patient, i.e. patients who never returned counted as followed.

Mask row order = UKHD ECG-level metadata = feature CSV = targets (as the v2 mask).
Labels, features and predictions are unchanged; only rows are selected.
Writes NEW files only (refuses to overwrite).
"""
import io
import json
import os
import re
import subprocess
import zipfile

import numpy as np
import pandas as pd

ROOT = "/prj/acribis/ecg_mace_prediction"
UKHD = "/prj/acribis/Study/exports/all_heidelberg_cardio/broad_consent_acribis"
CUTOFF = pd.Timestamp("2026-03-30")
OUT = f"{ROOT}/outputs/followup_check/ukhd_mask_v3"


def main() -> None:
    for ext in (".npy", ".csv", ".json"):
        if os.path.exists(OUT + ext):
            raise SystemExit(f"{OUT + ext} exists -- not overwriting")

    raw = subprocess.run(["unsquashfs", "-cat", f"{ROOT}/archives/heidelberg_external_eval_ecglevel.sqsh", "metadata.csv"],
                         capture_output=True, check=True).stdout
    m = pd.read_csv(io.BytesIO(raw), usecols=["sample_id", "pid", "ecg_datetime", "label"])
    m["t0"] = pd.to_datetime(m.ecg_datetime)
    v2 = np.load(f"{ROOT}/outputs/followup_check/ukhd_full_window_mask.npy")
    assert len(v2) == len(m) == 12_724
    assert np.array_equal(v2, (m.t0 <= CUTOFF - pd.Timedelta(days=365)).to_numpy()), "v2 mask rule mismatch"
    pids = set(m.pid)

    def clip(d):
        d = pd.to_datetime(d, errors="coerce")
        return d.where(d <= CUTOFF)

    parts = {}
    for name, fn, col in [("admission", "03a-Bewegungen-Aufnahme-Entlassung.csv", "datum"),
                          ("outpatient", "03b-Bewegungen-Ambulant.csv", "datum"),
                          ("diagnosis", "04-Diagnosen.csv", "datum"),
                          ("procedure", "05-Prozeduren.csv", "begin_datum")]:
        x = pd.read_csv(f"{UKHD}/{fn}", usecols=["pid", col], dtype=str)
        x["pid"] = x.pid.astype(int)
        x = x[x.pid.isin(pids)]
        parts[name] = clip(x[col]).groupby(x.pid).max()
    lab = []
    for ch in pd.read_csv(f"{UKHD}/lab_data.csv", sep=";", usecols=["pid", "N2DATE"], dtype=str, chunksize=5_000_000):
        ch["pid"] = pd.to_numeric(ch.pid, errors="coerce")
        ch = ch[ch.pid.isin(pids)]
        lab.append(clip(ch.N2DATE).groupby(ch.pid).max())
    parts["lab"] = pd.concat(lab).groupby(level=0).max()
    pat = re.compile(r"(\d{10})_(\d{14})_")
    ecgs = [(int(g[1]), g[2]) for n in zipfile.ZipFile(f"{UKHD}/EKGs.zip").namelist() if (g := pat.search(os.path.basename(n)))]
    e = pd.DataFrame(ecgs, columns=["pid", "ts"])
    e = e[e.pid.isin(pids)]
    parts["ecg"] = clip(pd.to_datetime(e.ts, format="%Y%m%d%H%M%S", errors="coerce")).groupby(e.pid).max()
    dm = pd.read_csv(f"{UKHD}/02-Demografie.csv", dtype=str)
    dm["pid"] = dm.pid.astype(int)
    parts["death"] = clip(dm.deathdate_day).groupby(dm.pid).max()
    t_end = pd.DataFrame(parts).max(axis=1)

    m = m.join(t_end.rename("t_end"), on="pid")
    followed = (m.t_end >= m.t0 + pd.Timedelta(days=365)).to_numpy()
    lost = v2 & (m.label.to_numpy() == 0) & ~followed
    v3 = v2 & ~lost

    k = m[v3]
    summary = {
        "rule": "v2 full window AND (label==1 OR last real contact >= ECG + 365 d); dates after 2026-03-30 ignored",
        "contact_sources": list(parts.keys()),
        "n_all": int(len(m)), "n_v2": int(v2.sum()), "n_v3": int(v3.sum()),
        "excluded_lost_to_follow_up": int(lost.sum()),
        "patients_v3": int(k.pid.nunique()),
        "mace_v3": int(k.label.sum()), "prevalence_v3": round(float(k.label.mean()), 4),
        "checks": {
            "v3_subset_of_v2": bool((v3 <= v2).all()),
            "positives_same_as_v2": int(m.label[v2].sum()) == int(k.label.sum()),
            "kept_negatives_followed_lt_365d": int(((k.label == 0) & (k.t_end < k.t0 + pd.Timedelta(days=365))).sum()),
        },
    }
    np.save(OUT + ".npy", v3)
    m.assign(keep_v2=v2, keep_v3=v3)[["sample_id", "pid", "ecg_datetime", "label", "t_end", "keep_v2", "keep_v3"]].to_csv(OUT + ".csv", index=False)
    with open(OUT + ".json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
