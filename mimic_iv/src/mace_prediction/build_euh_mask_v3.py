#!/usr/bin/env python3
"""HEEDB-EUH evaluation mask v3: drop ECGs whose 1-year outcome cannot be known.

The cohort builder (heedb_v5/src/build_emory_cohort.py, step 5b) excludes event-free ECGs
with Days_Followed < 365, but Days_Followed is NaN when the ECG has no patient identifier
or no acquisition time, and NaN < 365 is False -- so those ECGs stayed in as "no MACE"
although no outcome, death or follow-up can be linked to them (all 27,328 such rows are
labelled 0, against 11.2 % MACE elsewhere).

Rule (same as every other cohort): keep an ECG iff it has a patient id and a time AND
(MACE within 365 d OR last known visit >= ECG + 365 d OR the patient died).
Row order = archives/emory_external_eval_raw.sqsh test_metadata.csv = evaluation arrays.
Labels, features and scores are unchanged; only rows are selected. New files only.
"""
import io
import json
import os
import subprocess

import numpy as np
import pandas as pd

ROOT = "/prj/acribis/ecg_mace_prediction"
OUT = f"{ROOT}/outputs/followup_check/euh_mask_v3"


def cat(archive: str, path: str) -> pd.DataFrame:
    raw = subprocess.run(["unsquashfs", "-cat", archive, path], capture_output=True, check=True).stdout
    return pd.read_csv(io.BytesIO(raw), low_memory=False)


def main() -> None:
    for ext in (".npy", ".csv", ".json"):
        if os.path.exists(OUT + ext):
            raise SystemExit(f"{OUT + ext} exists -- not overwriting")
    e = cat(f"{ROOT}/archives/emory_external_eval_raw.sqsh", "test_metadata.csv")
    y = np.load(f"{ROOT}/outputs/emory_external_fusion784_heedb_full12/targets.npy").astype(int)
    assert len(e) == len(y) == 651_460 and np.array_equal(e.mace_1yr.to_numpy(int), y)

    md = cat("/prj/acribis/heedb_v5.0/ECG/I0006.sqsh", "metadata/metadata.csv")[
        ["BDSPPatientID", "LastKnownVisitDate", "DateOfDeath"]]
    md["LastKnownVisitDate"] = pd.to_datetime(md.LastKnownVisitDate, errors="coerce")
    md["DateOfDeath"] = pd.to_datetime(md.DateOfDeath, errors="coerce")
    pat = md.dropna(subset=["BDSPPatientID"]).groupby("BDSPPatientID").agg(
        lkv=("LastKnownVisitDate", "max"), death=("DateOfDeath", "min"))

    t0 = pd.to_datetime(e.ECGAcquisitionTime, errors="coerce")
    j = e[["BDSPPatientID"]].join(pat, on="BDSPPatientID")
    has_id, has_t = e.BDSPPatientID.notna().to_numpy(), t0.notna().to_numpy()
    followed = ((j.lkv - t0).dt.total_seconds() / 86400 >= 365).to_numpy()
    died = j.death.notna().to_numpy()
    keep = has_id & has_t & ((y == 1) | followed | died)

    reason = np.where(~has_id, "no_patient_id", np.where(~has_t, "no_ecg_time",
                      np.where(~keep, "followed_lt_365d", "")))
    summary = {
        "rule": "patient id and ECG time present AND (MACE within 365 d OR last visit >= ECG + 365 d OR died)",
        "n_all": int(len(e)), "n_v3": int(keep.sum()),
        "excluded": {r: int((reason == r).sum()) for r in ("no_patient_id", "no_ecg_time", "followed_lt_365d")},
        "mace_excluded": int(y[~keep].sum()),
        "patients_v3": int(e.BDSPPatientID[keep].nunique()),
        "mace_v3": int(y[keep].sum()), "prevalence_v3": round(float(y[keep].mean()), 4),
        "checks": {"all_kept_have_id_and_time": bool((has_id & has_t)[keep].all()),
                   "kept_negatives_not_followed_and_alive": int(((y == 0) & keep & ~followed & ~died).sum())},
    }
    np.save(OUT + ".npy", keep)
    pd.DataFrame({"sample_id": e.sample_id, "BDSPPatientID": e.BDSPPatientID, "label": y,
                  "keep_v3": keep, "exclude_reason": reason}).to_csv(OUT + ".csv", index=False)
    with open(OUT + ".json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
