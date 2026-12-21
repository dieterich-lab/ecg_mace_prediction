#!/usr/bin/env python3
"""Build the corrected MIMIC-IV 1-year MACE cohort (v3) -- labels and cohort list only.

Applies the labelling rule used for every cohort in the paper:

  t0      = ECG time
  event   = first MI / stroke admission (admittime) or death (in-hospital deathtime,
            or out-of-hospital date of death `patients.dod`, compared at day level)
  [1] any event BEFORE t0                      -> excluded   (prevalent history)
  [2] first event in [t0, t0 + 365 d]           -> label 1    (blank = 0, as in all cohorts)
  [3] no event and t_end >= t0 + 365 d          -> label 0
      t_end = last contact with the hospital system: any discharge, ED stay, ECG,
      outpatient record (omr), microbiology, lab test, or date of death
  [4] no event and t_end <  t0 + 365 d          -> excluded   (lost to follow-up)
  [5] ECG less than 365 d before the end of the data -> excluded (no full window).
      MIMIC dates are shifted per patient; the real data end (2019) is mapped
      conservatively: real anchor year = last year of anchor_year_group.

Differences from the cohort used so far (prepare_mimic_mace_data.py):
  * out-of-hospital deaths (dod) are counted          (were missing)
  * ECGs after the FIRST event are dropped             (only ECGs after the LAST event were)
  * negatives need 365 d of follow-up, rules [4] + [5] (no follow-up requirement before)

The cohort is a subset of data/mimic_mace_memmap/df_memmap.pkl, so the stored ECG
arrays, the patient-level split and the EHR features (keyed by sample_id) are reused.

Writes only to a NEW folder (refuses to run if it exists). Nothing existing is changed.
"""
import argparse
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd

ROOT = "/prj/acribis/ecg_mace_prediction"
MIMIC = "/biodb/mimic-iv/mimic-iv-2.2/hosp"
ED = "/biodb/mimic-iv/mimic-iv-ed/2.2/ed/edstays.csv.gz"
RECORDS = "/biodb/mimic-iv/mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0/record_list.csv"
REAL_DATA_END_YEAR = 2019
WINDOW = 365


def mace_admissions(adm: pd.DataFrame) -> pd.Series:
    """First MI/stroke admission time per subject (codes as build_cohort_allcause.py)."""
    dx = pd.read_csv(f"{ROOT}/hosp/diagnoses_icd.csv", usecols=["subject_id", "hadm_id", "icd_code", "icd_version"])
    c = dx.icd_code.astype(str).str.upper()
    v = dx.icd_version
    ami = ((v == 10) & c.str.startswith(("I21", "I22"))) | ((v == 9) & c.str.startswith("410"))
    stroke = (((v == 10) & c.str.startswith(("I60", "I61", "I62", "I63", "I64")))
              | ((v == 9) & c.str.startswith(("430", "431", "436")))
              | ((v == 9) & c.str.startswith(("433", "434")) & c.str.endswith("1") & (c.str.len() == 5)))
    hit = dx.loc[ami | stroke, ["subject_id", "hadm_id"]].drop_duplicates()
    return hit.merge(adm, on=["subject_id", "hadm_id"]).groupby("subject_id").admittime.min()


def last_contact(adm, pat, subjects) -> pd.Series:
    rec = pd.read_csv(RECORDS, usecols=["subject_id", "ecg_time"], parse_dates=["ecg_time"])
    ed = pd.read_csv(ED, usecols=["subject_id", "outtime"], parse_dates=["outtime"])
    omr = pd.read_csv(f"{MIMIC}/omr.csv.gz", usecols=["subject_id", "chartdate"], parse_dates=["chartdate"])
    mic = pd.read_csv(f"{MIMIC}/microbiologyevents.csv.gz", usecols=["subject_id", "chartdate"], parse_dates=["chartdate"])
    lab = []
    for ch in pd.read_csv(f"{MIMIC}/labevents.csv.gz", usecols=["subject_id", "charttime"], chunksize=20_000_000):
        ch = ch[ch.subject_id.isin(subjects)]
        lab.append(pd.to_datetime(ch.charttime).groupby(ch.subject_id).max())
    parts = {
        "discharge": adm.groupby("subject_id").dischtime.max(),
        "ecg": rec.groupby("subject_id").ecg_time.max(),
        "ed": ed.groupby("subject_id").outtime.max(),
        "omr": omr.groupby("subject_id").chartdate.max(),
        "microbiology": mic.groupby("subject_id").chartdate.max(),
        "lab": pd.concat(lab).groupby(level=0).max(),
        "death": pat.dod,
    }
    return pd.DataFrame(parts).max(axis=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", default=f"{ROOT}/data/mimic_cohort_v3")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=False)          # never overwrite

    adm = pd.read_csv(f"{ROOT}/hosp/admissions.csv", usecols=["subject_id", "hadm_id", "admittime", "dischtime", "deathtime"],
                      parse_dates=["admittime", "dischtime", "deathtime"])
    pat = pd.read_csv(f"{MIMIC}/patients.csv.gz", usecols=["subject_id", "dod", "anchor_year", "anchor_year_group"],
                      parse_dates=["dod"]).set_index("subject_id")
    pat["group_start"] = pat.anchor_year_group.str[:4].astype(int)

    D = pd.read_pickle(f"{ROOT}/data/mimic_mace_memmap/df_memmap.pkl")
    D = D[["data", "sample_id", "subject_id", "study_id", "ecg_time", "split", "mace"]].rename(
        columns={"data": "memmap_index", "mace": "label_old"})
    D["ecg_time"] = pd.to_datetime(D.ecg_time)
    assert D.ecg_time.notna().all()
    subjects = set(D.subject_id)

    ms = mace_admissions(adm)
    ihd = adm.dropna(subset=["deathtime"]).groupby("subject_id").deathtime.min()
    D = (D.join(ms.rename("first_mi_stroke"), on="subject_id")
          .join(ihd.rename("inhosp_death"), on="subject_id")
          .join(pat[["dod", "anchor_year", "group_start"]], on="subject_id")
          .join(last_contact(adm, pat, subjects).rename("t_end"), on="subject_id"))

    days = lambda t: ((t - D.ecg_time).dt.total_seconds() / 86400).to_numpy()
    t_ms, t_ih = days(D.first_mi_stroke), days(D.inhosp_death)
    t_dod = (D.dod.dt.normalize() - D.ecg_time.dt.normalize()).dt.days.to_numpy(float)   # dod is a date
    t_death = np.where(~np.isnan(t_ih), np.fmin(t_ih, np.where(t_dod > 0, t_dod, np.inf)), t_dod)
    tte = np.fmin(t_ms, t_death)
    first_is_death = ~np.isnan(t_death) & ((np.isnan(t_ms)) | (t_death <= t_ms))

    prior = tte < 0
    pos = ~prior & (tte >= 0) & (tte <= WINDOW)
    data_end = pd.to_datetime((D.anchor_year + REAL_DATA_END_YEAR - (D.group_start + 2)).astype(str) + "-12-31")
    no_window = (D.ecg_time > data_end - pd.Timedelta(days=WINDOW)).to_numpy()
    lost = ~pos & (D.t_end < D.ecg_time + pd.Timedelta(days=WINDOW)).to_numpy()

    reason = np.full(len(D), "", dtype=object)
    reason[lost] = "lost_to_follow_up"
    reason[no_window] = "no_full_window_before_data_end"
    reason[prior] = "after_first_mace"
    D["include"] = reason == ""
    D["exclude_reason"] = reason
    D["label"] = pos.astype(int)
    D["days_to_event"] = tte
    D["first_event"] = np.where(np.isnan(tte), "", np.where(first_is_death, "death", "mi_stroke"))
    D["data_end_shifted"] = data_end

    cols = ["memmap_index", "sample_id", "subject_id", "study_id", "ecg_time", "split", "include", "exclude_reason",
            "label", "label_old", "days_to_event", "first_event", "t_end", "data_end_shifted"]
    D[cols].to_csv(f"{args.out_dir}/cohort_all_ecgs.csv", index=False)
    K = D[D.include].reset_index(drop=True)
    K[cols].to_csv(f"{args.out_dir}/cohort_included.csv", index=False)
    for s in ["train", "val", "test"]:
        k = K[K.split == s]
        np.save(f"{args.out_dir}/{s}_memmap_index.npy", k.memmap_index.to_numpy(np.int64))
        np.save(f"{args.out_dir}/{s}_labels.npy", k.label.to_numpy(np.float32))

    P = K[K.label == 1]
    summary = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "script": os.path.abspath(__file__),
        "source_ecgs": int(len(D)),
        "excluded": {r: int((D.exclude_reason == r).sum()) for r in
                     ["after_first_mace", "no_full_window_before_data_end", "lost_to_follow_up"]},
        "included_ecgs": int(len(K)),
        "included_patients": int(K.subject_id.nunique()),
        "mace_prevalence": round(float(K.label.mean()), 4),
        "splits": {s: {"ecgs": int((K.split == s).sum()), "patients": int(K.subject_id[K.split == s].nunique()),
                       "positives": int(K.label[K.split == s].sum()),
                       "prevalence": round(float(K.label[K.split == s].mean()), 4)} for s in ["train", "val", "test"]},
        "first_event_of_positives": P.first_event.value_counts(normalize=True).round(3).to_dict(),
        "positives_lead_time": {"<1d": round(float((P.days_to_event < 1).mean()), 3),
                                "<7d": round(float((P.days_to_event < 7).mean()), 3),
                                "<30d": round(float((P.days_to_event < 30).mean()), 3)},
        "checks": {
            "patients_in_more_than_one_split": int((K.groupby("subject_id").split.nunique() > 1).sum()),
            "included_ecgs_after_an_event": int((K.days_to_event < 0).sum()),
            "included_negatives_followed_lt_365d": int(((K.label == 0) & (K.t_end < K.ecg_time + pd.Timedelta(days=WINDOW))).sum()),
            "label_changes_vs_old_on_included": {"0->1": int(((K.label_old == 0) & (K.label == 1)).sum()),
                                                 "1->0": int(((K.label_old == 1) & (K.label == 0)).sum())},
        },
    }
    with open(f"{args.out_dir}/summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    with open(f"{args.out_dir}/README.md", "w") as fh:
        fh.write("# MIMIC-IV cohort v3 (corrected labels)\n\nBuilt by `mimic_iv/src/mace_prediction/build_mimic_cohort_v3.py`; "
                 "rules in its docstring. Subset of `data/mimic_mace_memmap/df_memmap.pkl` "
                 "(`memmap_index` = row in the memmap; `split` + `sample_id` key the EHR features and the files in "
                 "archives/allcause_horizon_365d_data.sqsh -- sample_id restarts in every split).\n\n"
                 "- `cohort_all_ecgs.csv`: every source ECG, with include / exclude_reason / new and old label\n"
                 "- `cohort_included.csv`: included ECGs only\n"
                 "- `{split}_memmap_index.npy`, `{split}_labels.npy`: per split, same order as cohort_included.csv\n"
                 "- `summary.json`: counts and checks\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
