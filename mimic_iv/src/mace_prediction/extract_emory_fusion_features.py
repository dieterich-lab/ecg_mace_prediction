#!/usr/bin/env python3
"""extract_emory_fusion_features.py — Emory clinical-only (777) fusion features.

Aligned to the MIMIC-GPU4 eval6 777 feature columns:
anchor_age, sex (female=1), heart_failure, ckd, diabetes, hypertension,
prior_mi, afib, stroke.  Comorbidities from the full ICD-9/10 diagnosis history
(ICD_codes/icd{9,10}_codes.csv) — flag set if the patient's earliest code for
that condition is dated <= the ECG acquisition time (no leakage).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/prj/acribis/ecg_mace_prediction")
ECG_ROOT = Path("/prj/acribis/heedb_v5.0/ECG/I0006")
RAW_META = ECG_ROOT / "metadata/metadata.csv"
ICD9 = ECG_ROOT / "ICD_codes/icd9_codes.csv"
ICD10 = ECG_ROOT / "ICD_codes/icd10_codes.csv"

FLAG_COLS = [
    "heart_failure", "ckd", "diabetes", "hypertension", "prior_mi", "afib", "stroke",
    "hyperlipidemia", "pad", "valvular_heart_disease", "congenital_heart_disease",
    "abdominal_aortic_aneurysm", "coronary_artery_disease", "cancer",
]
# patterns mirror MIMIC's canonical extract_icd_features.py definitions
ICD9_PAT = {"heart_failure": ["428"], "ckd": ["585"], "diabetes": ["250"],
            "hypertension": ["401", "402", "403", "404", "405"], "prior_mi": ["410", "412"],
            "afib": ["4273"],
            "stroke": ["430", "431", "432", "433", "434", "435", "436", "437", "438"],
            "hyperlipidemia": ["272"],
            "pad": ["440", "443"],
            "valvular_heart_disease": ["394", "395", "396", "397", "398", "424"],
            "congenital_heart_disease": ["745", "746", "747"],
            "abdominal_aortic_aneurysm": ["441"],
            "coronary_artery_disease": ["410", "411", "412", "413", "414"],
            "cancer": [str(i) for i in range(140, 210)]}
ICD10_PAT = {"heart_failure": ["I50"], "ckd": ["N18"], "diabetes": ["E10", "E11", "E13"],
             "hypertension": ["I10", "I11", "I12", "I13", "I15"], "prior_mi": ["I21", "I22", "I252"],
             "afib": ["I48"],
             "stroke": ["I60", "I61", "I62", "I63", "I64", "I65", "I66", "I67", "I68", "I69"],
             "hyperlipidemia": ["E78"],
             "pad": ["I70", "I73"],
             "valvular_heart_disease": ["I05", "I06", "I07", "I08", "I34", "I35",
                                        "I36", "I37", "I38", "I39"],
             "congenital_heart_disease": ["Q20", "Q21", "Q22", "Q23", "Q24", "Q25", "Q26"],
             "abdominal_aortic_aneurysm": ["I71"],
             "coronary_artery_disease": ["I20", "I21", "I22", "I23", "I24", "I25"],
             "cancer": ["C"]}


def _norm_pid(s: pd.Series) -> pd.Series:
    return s.astype(str).str.split(".").str[0].str.strip()


def _clean(code: pd.Series) -> pd.Series:
    return code.astype(str).str.replace(".", "", regex=False).str.upper().str.strip()


def _scan_icd(path: Path, code_col: str, patterns: dict, pid_set: set, accum: dict) -> None:
    """Accumulate earliest RECORDED_DT per (patient, flag)."""
    for chunk in pd.read_csv(path, chunksize=2_000_000, low_memory=False,
                             usecols=["BDSPPatientID", "RECORDED_DT", code_col]):
        c = chunk.dropna(subset=["BDSPPatientID", "RECORDED_DT", code_col])
        c["pid"] = _norm_pid(c["BDSPPatientID"])
        c = c[c["pid"].isin(pid_set)]
        if len(c) == 0:
            continue
        c["dt"] = pd.to_datetime(c["RECORDED_DT"], errors="coerce")
        c = c.dropna(subset=["dt"])
        code = _clean(c[code_col])
        for flag, pats in patterns.items():
            rx = "^(" + "|".join(pats) + ")"
            m = code.str.match(rx, na=False)
            if not m.any():
                continue
            sub = c.loc[m, ["pid", "dt"]]
            for pid, dt in zip(sub["pid"], sub["dt"]):
                key = (pid, flag)
                cur = accum.get(key)
                if cur is None or dt < cur:
                    accum[key] = dt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta_csv", type=Path,
                    default=ROOT / "data/emory_external_eval_raw/test_metadata.csv")
    ap.add_argument("--out_dir", type=Path, default=ROOT / "outputs/emory_fusion_features")
    ap.add_argument("--ecg_root", type=Path, default=ECG_ROOT,
                    help="where the I0006 tree is readable (e.g. a squashfuse mount of "
                         "I0006.sqsh); record_stem paths still carry the original ECG_ROOT prefix")
    args = ap.parse_args()

    meta = pd.read_csv(args.meta_csv, usecols=["sample_id", "record_stem"])
    print(f"Emory eval ECGs: {len(meta):,}")

    raw = pd.read_csv(args.ecg_root / "metadata/metadata.csv", low_memory=False,
                      usecols=["FileName", "BDSPPatientID", "Sex",
                               "AgeAtAcquisition", "ECGAcquisitionTime"])
    raw["FileName"] = raw["FileName"].astype(str).str.strip()
    raw = raw.drop_duplicates("FileName").set_index("FileName")
    fn = meta["record_stem"].astype(str).str.replace(str(ECG_ROOT) + "/", "", regex=False).str.strip()
    m = raw.reindex(fn.to_numpy()).reset_index(drop=True)

    meta["pid"] = _norm_pid(m["BDSPPatientID"])
    meta["ecg_time"] = pd.to_datetime(m["ECGAcquisitionTime"], errors="coerce")
    meta["anchor_age"] = (pd.to_numeric(m["AgeAtAcquisition"], errors="coerce") / 365.25).astype(np.float32)
    meta["sex"] = (~m["Sex"].astype(str).str.upper().str.startswith("M").fillna(False)).astype(np.float32)
    match_pct = 100.0 * meta["anchor_age"].notna().mean()
    if match_pct < 90.0:
        raise RuntimeError(f"Emory raw-metadata join too low ({match_pct:.1f}%) — aborting to avoid bad output")
    print(f"  demographics: age miss={meta['anchor_age'].isna().mean()*100:.1f}%  "
          f"sex miss={meta['sex'].isna().mean()*100:.1f}%  "
          f"ecg_time miss={meta['ecg_time'].isna().mean()*100:.1f}%")
    pid_set = set(meta["pid"].dropna())

    # earliest code date per (pid, flag)
    accum: dict = {}
    print("Scanning ICD-9 history ...", flush=True)
    _scan_icd(args.ecg_root / "ICD_codes/icd9_codes.csv", "DIAGNOSIS_ICD9_CD", ICD9_PAT, pid_set, accum)
    print("Scanning ICD-10 history ...", flush=True)
    _scan_icd(args.ecg_root / "ICD_codes/icd10_codes.csv", "DIAGNOSIS_ICD10_CD", ICD10_PAT, pid_set, accum)
    print(f"  (pid,flag) earliest entries: {len(accum):,}")

    out = meta[["sample_id", "anchor_age", "sex"]].copy()
    # A flag is set only if the code falls on an EARLIER CALENDAR DAY than the ECG.
    #
    # The previous rule was `d <= et` with `d` = midnight of the code's date. Because
    # `d` carries no time, ANY same-day code satisfied `d <= et` regardless of when
    # the ECG was taken — so the event that prompted the ECG was recorded as "prior"
    # comorbidity. The flags whose patterns ARE the outcome codes are the ones that
    # bite: prior_mi / coronary_artery_disease (410/412, I21/I22 = AMI) and stroke
    # (I60-I64). MIMIC anchors on `dischtime < ecg_time` and excludes the whole index
    # admission; `RECORDED_DT` has no time component at all, so excluding the whole
    # same calendar day is the only available strict rule and is the conservative one.
    ecg_day = pd.to_datetime(meta["ecg_time"], errors="coerce").dt.normalize()
    for flag in FLAG_COLS:
        pmap = {p: d for (p, f), d in accum.items() if f == flag}
        code_day = (pd.to_datetime(meta["pid"].map(pmap), errors="coerce")
                    if pmap else pd.Series(pd.NaT, index=meta.index))
        vals = ((code_day.notna() & ecg_day.notna()) &
                (code_day < ecg_day)).to_numpy(dtype=np.float32)
        out[flag] = vals
        print(f"  {flag:14s}: {100*vals.mean():5.1f}%")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "emory_fusion_features.csv"
    out.to_csv(out_path, index=False)
    print(f"\nSaved -> {out_path}  shape={out.shape}")


if __name__ == "__main__":
    main()
