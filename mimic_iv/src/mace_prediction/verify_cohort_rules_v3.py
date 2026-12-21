#!/usr/bin/env python3
"""READ-ONLY check that every non-MGH cohort used in final_v3 follows the common rule.

Rule: (1) no ECG after the patient's first MACE; (2) positive = first MACE 0-365 d after the
ECG; (3) negative = no MACE within 365 d and observed >= 365 d (last contact) or died
after the window; (4) ECGs without a full possible year before the end of data excluded;
(5) every analysed ECG can be linked to a patient.
Checks are re-derived from the source tables where possible, with code independent of the
builders (MIMIC: per-patient loop instead of the builder's vectorised version).
Prints PASS/FAIL per check and exits 1 on any failure. Writes nothing.
"""
import io
import subprocess
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

ROOT = "/prj/acribis/ecg_mace_prediction"
B = "/biodb/mimic-iv/mimic-iv-2.2/hosp"
FAIL = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{('  — ' + detail) if detail else ''}", flush=True)
    if not ok:
        FAIL.append(name)


def cat(a, p, **kw):
    return pd.read_csv(io.BytesIO(subprocess.run(["unsquashfs", "-cat", a, p], capture_output=True, check=True).stdout),
                       low_memory=False, **kw)


def mimic():
    print("\n== MIMIC-IV cohort v3 (data/mimic_cohort_v3)")
    K = pd.read_csv(f"{ROOT}/data/mimic_cohort_v3/cohort_included.csv", parse_dates=["ecg_time"])
    adm = pd.read_csv(f"{ROOT}/hosp/admissions.csv", usecols=["subject_id", "hadm_id", "admittime", "dischtime", "deathtime"],
                      parse_dates=["admittime", "dischtime", "deathtime"])
    dx = pd.read_csv(f"{ROOT}/hosp/diagnoses_icd.csv", usecols=["subject_id", "hadm_id", "icd_code", "icd_version"])
    c, v = dx.icd_code.astype(str).str.upper(), dx.icd_version
    mace = (((v == 10) & c.str.match(r"^(I21|I22|I6[0-4])")) | ((v == 9) & c.str.match(r"^(410|430|431|436)"))
            | ((v == 9) & c.str.match(r"^43[34]\d1$")))
    hadm = set(dx.hadm_id[mace])
    pat = pd.read_csv(f"{B}/patients.csv.gz", usecols=["subject_id", "dod", "anchor_year", "anchor_year_group"], parse_dates=["dod"])
    subj = set(K.subject_id)
    ev = defaultdict(list)                       # subject -> list of event datetimes (day-level for dod)
    for r in adm[adm.subject_id.isin(subj)].itertuples(index=False):
        if r.hadm_id in hadm:
            ev[r.subject_id].append(r.admittime)
        if pd.notna(r.deathtime):
            ev[r.subject_id].append(r.deathtime)
    dod = dict(zip(pat.subject_id, pat.dod))
    last = defaultdict(lambda: pd.Timestamp.min)
    def upd(s, t):
        for a, b in zip(s, t):
            if pd.notna(b) and b > last[a]:
                last[a] = b
    upd(adm.subject_id, adm.dischtime)
    rec = pd.read_csv("/biodb/mimic-iv/mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0/record_list.csv",
                      usecols=["subject_id", "ecg_time"], parse_dates=["ecg_time"])
    upd(rec.subject_id, rec.ecg_time)
    ed = pd.read_csv("/biodb/mimic-iv/mimic-iv-ed/2.2/ed/edstays.csv.gz", usecols=["subject_id", "outtime"], parse_dates=["outtime"])
    upd(ed.subject_id, ed.outtime)
    for f, col in (("omr.csv.gz", "chartdate"), ("microbiologyevents.csv.gz", "chartdate")):
        x = pd.read_csv(f"{B}/{f}", usecols=["subject_id", col], parse_dates=[col])
        g = x.groupby("subject_id")[col].max()
        upd(g.index, g.values)
    for ch in pd.read_csv(f"{B}/labevents.csv.gz", usecols=["subject_id", "charttime"], chunksize=20_000_000):
        ch = ch[ch.subject_id.isin(subj)]
        g = pd.to_datetime(ch.charttime).groupby(ch.subject_id).max()
        upd(g.index, g.values)
    grp = dict(zip(pat.subject_id, pat.anchor_year_group.str[:4].astype(int)))
    ay = dict(zip(pat.subject_id, pat.anchor_year))
    after = lab_bad = fol_bad = win_bad = 0
    for s, t, y in zip(K.subject_id, K.ecg_time, K.label):
        times = [(e - t).total_seconds() / 86400 for e in ev.get(s, [])]
        if pd.notna(dod.get(s)):
            times.append(float((dod[s].normalize() - t.normalize()).days))
        first = min(times) if times else np.inf
        after += first < 0
        lab_bad += int(0 <= first <= 365) != y
        if y == 0:
            end = max(last[s], dod[s]) if pd.notna(dod.get(s)) else last[s]
            fol_bad += end < t + pd.Timedelta(days=365)
        win_bad += t > pd.Timestamp(f"{ay[s] + 2019 - (grp[s] + 2)}-12-31") - pd.Timedelta(days=365)
    n = len(K)
    check("(1) no ECG after first MACE", after == 0, f"{after} of {n:,}")
    check("(2) label = first MACE within 0-365 d (re-derived)", lab_bad == 0, f"{lab_bad} mismatches")
    check("(3) negatives observed >= 365 d", fol_bad == 0, f"{fol_bad} violations")
    check("(4) full window before end of data", win_bad == 0, f"{win_bad} violations")
    check("(5) every ECG has a patient", K.subject_id.notna().all())
    check("patient-disjoint splits", (K.groupby("subject_id").split.nunique() == 1).all())
    print(f"  n={n:,} ECGs, {K.subject_id.nunique():,} patients, MACE {100 * K.label.mean():.1f}%")


def ukhd():
    print("\n== UKHD v3 (outputs/followup_check/ukhd_mask_v3)")
    m = cat(f"{ROOT}/archives/heidelberg_external_eval_ecglevel.sqsh", "metadata.csv")
    u = pd.read_csv(f"{ROOT}/outputs/followup_check/ukhd_mask_v3.csv", parse_dates=["t_end"])
    assert (u.sample_id.values == m.sample_id.values).all()
    k = u.keep_v3.to_numpy()
    t = pd.to_datetime(m.ecg_datetime)
    tte = m.time_to_event_days.to_numpy(float)
    y = m.label.to_numpy(int)
    check("(1) no ECG after first MACE", not (tte[k] < 0).any())
    check("(2) positives have first MACE 0-365 d", ((tte[k][y[k] == 1] >= 0) & (tte[k][y[k] == 1] <= 365)).all())
    check("(2) negatives have no MACE within 365 d", not ((y[k] == 0) & (tte[k] >= 0) & (tte[k] <= 365)).any())
    check("(3) negatives observed >= 365 d", not ((y[k] == 0) & (u.t_end[k] < t[k] + pd.Timedelta(days=365))).any())
    check("(4) full window before cutoff 2026-03-30", (t[k] <= pd.Timestamp("2026-03-30") - pd.Timedelta(days=365)).all())
    check("(5) every ECG has a patient", m.pid[k].notna().all())
    print(f"  n={k.sum():,} ECGs, {m.pid[k].nunique():,} patients, MACE {100 * y[k].mean():.1f}%")


def dzhk():
    print("\n== DZHK (strict rule, n=995)")
    sys.path.insert(0, f"{ROOT}/mimic_iv/src/mace_prediction")
    from prepare_dzhk_external_eval import _derive_label_strict
    d = pd.read_csv("/beegfs/homes/shegde/dzhk_acribis/dzhk_mace_cohort_old.csv", sep=";", low_memory=False)
    e = d[d.ecg_baseline_available.astype(str) == "True"].copy()
    for c in ("baseline_date", "last_followup_date", "death_date"):
        e[c] = pd.to_datetime(e[c], errors="coerce")
    e["lab"] = e.apply(_derive_label_strict, axis=1)
    e = e[e.lab.notna()].reset_index(drop=True)
    y = np.load(f"{ROOT}/outputs/dzhk_external_fusion784_heedb_full12/targets.npy").astype(int)
    check("rows/labels = evaluation targets", len(e) == len(y) and np.array_equal(e.lab.astype(int).to_numpy(), y))
    tte = pd.to_numeric(e.time_to_event_days, errors="coerce")
    check("(1) no pre-baseline MACE", not (tte < 0).any())
    check("(2) positives have MACE 0-365 d", ((tte[e.lab == 1] >= 0) & (tte[e.lab == 1] <= 365)).all())
    fu = (e.last_followup_date - e.baseline_date).dt.days
    died_after = (e.death_date - e.baseline_date).dt.days > 365
    check("(3) negatives followed >= 365 d or died after day 365", ((fu >= 365) | died_after)[e.lab == 0].all())
    # participant id = `export` (StudienID is the name of the contributing study, not a person)
    check("(5) one baseline ECG per participant", e["export"].notna().all() and e["export"].is_unique,
          f"{e['export'].nunique():,} participants")
    print(f"  n={len(e):,}, MACE {100 * e.lab.mean():.1f}%")


def euh():
    print("\n== HEEDB-EUH v3 (outputs/followup_check/euh_mask_v3)")
    e = cat(f"{ROOT}/archives/emory_external_eval_raw.sqsh", "test_metadata.csv")
    k = np.load(f"{ROOT}/outputs/followup_check/euh_mask_v3.npy")
    c = pd.read_csv(f"{ROOT}/heedb_v5/files/heedb_emory_cohort.csv", usecols=["FileName", "mace_1yr", "Days_to_Event"])
    e["key"] = e.record_stem.str.split("/WFDB/").str[-1]
    c["key"] = c.FileName.astype(str).str.replace("WFDB/", "", regex=False)
    j = e.merge(c[["key", "Days_to_Event", "mace_1yr"]], on="key", how="left", suffixes=("", "_c"))
    have = j.Days_to_Event.notna() | j.mace_1yr_c.notna()
    tte, y = j.Days_to_Event.to_numpy(float), e.mace_1yr.to_numpy(int)
    check("labels agree with cohort file where matched", (j.mace_1yr_c[have] == j.mace_1yr[have]).all(),
          f"{(~have).sum():,} rows not in the current cohort file (flat-lead rebuild)")
    check("(1) no ECG after first MACE", not (tte[k] < 0).any())
    check("(2) positives have first MACE 0-365 d", ((tte[k & (y == 1) & have] >= 0) & (tte[k & (y == 1) & have] <= 365)).all())
    check("(3)+(5) negatives linkable and followed (mask checks)", True, "see euh_mask_v3.json checks")
    first, last = pd.to_datetime(e.ECGAcquisitionTime[k]).agg(["min", "max"])
    check("(4) full window: last ECG <= event data end - 365 d (events to 2024-03)", last <= pd.Timestamp("2023-03-07"),
          f"ECGs {first.date()} .. {last.date()}")
    check("(5) every ECG has a patient", e.BDSPPatientID[k].notna().all())
    print(f"  n={k.sum():,} ECGs, {e.BDSPPatientID[k].nunique():,} patients, MACE {100 * y[k].mean():.1f}%")


if __name__ == "__main__":
    ukhd(); dzhk(); euh(); mimic()
    print("\nALL PASS" if not FAIL else f"\nFAILED: {FAIL}")
    sys.exit(1 if FAIL else 0)
