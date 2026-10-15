#!/usr/bin/env python3
"""extract_heidelberg_fusion_features.py

Build per-ECG fusion tabular features for the Heidelberg strict external eval
cohort (N = 2,464; one earliest ECG per patient), matching the MIMIC-GPU4
(eval6) fusion definitions so the saved LightGBM fusion models can be applied:

  777 (clinical): anchor_age, sex, heart_failure, ckd, diabetes, hypertension,
                  prior_mi, afib, stroke
  785 (+ labs)  : + creatinine, hemoglobin, wbc, potassium, glucose, sodium,
                  ntprobnp, troponin_t   (converted to MIMIC units)

Rules (mirror MIMIC):
  - age/sex from demographics; age = ecg_date - birthdate (years)
  - sex female = 1 (matches MIMIC load_patients)
    - ICD-10 flags: code datetime (datum + zeit) STRICTLY BEFORE the ECG's
      ecg_datetime. NOT "<= ecg_date" — that date-only inclusive rule let a code
      recorded later the same day as the ECG count as prior comorbidity, so the
      AMI/stroke that prompted the ECG (I21/I22, I60-I64) leaked into prior_mi,
      coronary_artery_disease and stroke. See docs/data_preprocessing.md §9.
    - labs: most-recent value in [ecg_datetime - 72h, ecg_datetime], value
    converted to the MIMIC unit; NaN if none.
ECG-level safety
----------------
Every window below is resolved against the time of the SAMPLE's own ECG, never
against a single timestamp or value per patient. A patient may contribute
several ECGs (MIMIC 5.41/patient, HEEDB 5.67, Emory 2.80), so collapsing to one
row per patient would compare a code or a lab drawn AFTER this ECG against an
earlier ECG of the same patient and silently re-open the leak described above.
When running ECG-level, pass --meta_csv pointing at the ECG-level metadata.csv.

Output: <out_dir>/heidelberg_fusion_features.csv (sample_id + all columns)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/prj/acribis/ecg_mace_prediction")
HD = Path("/prj/acribis/Study/exports/all_heidelberg_cardio/broad_consent_acribis")

ICD10_FLAG_COLS = [
    "heart_failure", "ckd", "diabetes", "hypertension", "prior_mi", "afib", "stroke",
    "hyperlipidemia", "pad", "valvular_heart_disease", "congenital_heart_disease",
    "abdominal_aortic_aneurysm", "coronary_artery_disease", "cancer",
]
# prefix patterns on cleaned codes (dots stripped, uppercase) — aligned to MIMIC ICD10_PATTERNS
ICD10_PATTERNS = {
    "heart_failure": ["I50"],
    "ckd":           ["N18"],
    "diabetes":      ["E10", "E11", "E13"],
    "hypertension":  ["I10", "I11", "I12", "I13", "I15"],
    "prior_mi":      ["I21", "I22", "I251"],
    "afib":          ["I48"],
    "stroke":        ["I60", "I61", "I62", "I63", "I64", "I65", "I66", "I67", "I68", "I69"],
    "hyperlipidemia": ["E78"],
    "pad":           ["I70", "I73"],
    "valvular_heart_disease": ["I05", "I06", "I07", "I08", "I34", "I35",
                               "I36", "I37", "I38", "I39"],
    "congenital_heart_disease": ["Q20", "Q21", "Q22", "Q23", "Q24", "Q25", "Q26"],
    "abdominal_aortic_aneurysm": ["I71"],
    "coronary_artery_disease": ["I20", "I21", "I22", "I23", "I24", "I25"],
    "cancer": ["C"],
}
ALL_ICD_COLS = ICD10_FLAG_COLS

# lab: target(MIMIC unit) -> (list of allowed units -> conversion factor to target)
LABS = {
    "creatinine": {"mg/dl": 1.0, "umol/l": 1 / 88.4, "µmol/l": 1 / 88.4},
    "hemoglobin": {"g/dl": 1.0, "g/l": 1 / 10.0},
    "wbc":        {"/nl": 1.0, "10*9/l": 1.0, "g/l": 1.0},
    "potassium":  {"mmol/l": 1.0},
    "glucose":    {"mg/dl": 1.0, "mmol/l": 18.0182},
    "sodium":     {"mmol/l": 1.0},
    "ntprobnp":   {"ng/l": 1.0, "pg/ml": 1.0},
    "troponin_t": {"pg/ml": 1.0, "ng/l": 1.0, "ug/l": 1000.0, "µg/l": 1000.0},
}
LAB_KEYWORDS = {
    "creatinine": ["KREATININ"],
    "hemoglobin": ["HAMOGLOBIN", "HAEMOGLOBIN", "HEMOGLOBIN"],
    "wbc":        ["LEUKOZYT"],
    "potassium":  ["KALIUM"],
    "glucose":    ["GLUKOSE", "GLUCOSE"],
    "sodium":     ["NATRIUM"],
    "ntprobnp":   ["PROBNP", "NT-PROBNP", "BNP"],
    "troponin_t": ["TROPONIN T", "TNT", "HS-TNT", "HSTNT", "TROPONIN T HOCHSENSITIV"],
}
# texts that indicate NOT the blood test we want (drop these rows)
EXCLUDE_TEXT = ["URIN", "CLEARANCE", "KLEARANCE", "RATIO", "24H", "AUSSCHEIDUNG",
                "LCR", "LIQUOR", "PLEURA", "ASCITES", "PUNKTAT", "CREATININ-KINASE",
                "CK", "KREATINKINASE", "CREATININKINASE"]


def _clean_code(s: pd.Series) -> pd.Series:
    return s.astype(str).str.replace(".", "", regex=False).str.upper().str.strip()


def _matches_any(code_series: pd.Series, patterns: list[str]) -> pd.Series:
    rx = "^(" + "|".join(patterns) + ")"
    return code_series.str.match(rx, na=False)


def _norm_unit(s: str) -> str:
    return str(s).strip().lower().replace("µ", "u")


def _group_indices(pid_arr: np.ndarray) -> dict:
    """Map pid -> list of positional indices into the cohort.

    Used to resolve a per-sample decision for every ECG a patient contributes,
    instead of collapsing a patient to a single row / single timestamp.
    """
    out: dict = {}
    for i, p in enumerate(pid_arr):
        out.setdefault(p, []).append(i)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta_csv", type=Path,
                    default=ROOT / "data/heidelberg_external_eval/metadata.csv")
    ap.add_argument("--demo_csv", type=Path, default=HD / "02-Demografie.csv")
    ap.add_argument("--diag_csv", type=Path, default=HD / "04-Diagnosen.csv")
    ap.add_argument("--lab_csv", type=Path, default=HD / "lab_data.csv")
    ap.add_argument("--out_dir", type=Path, default=ROOT / "outputs/heidelberg_fusion_features")
    ap.add_argument("--lookback_h", type=int, default=72)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # ---------- 1. eval cohort (one earliest ECG per patient) ----------
    meta = pd.read_csv(args.meta_csv, usecols=["sample_id", "pid", "ecg_date", "ecg_datetime"])
    meta["pid"] = meta["pid"].astype(str).str.zfill(10)
    meta["ecg_date"] = pd.to_datetime(meta["ecg_date"], errors="coerce")
    meta["ecg_time"] = pd.to_datetime(meta["ecg_datetime"], errors="coerce")
    meta.loc[meta["ecg_time"].isna(), "ecg_time"] = meta.loc[meta["ecg_time"].isna(), "ecg_date"]
    meta = meta.dropna(subset=["ecg_date"]).reset_index(drop=True)
    lo = meta["ecg_time"] - pd.Timedelta(hours=args.lookback_h)
    pid_set = set(meta["pid"])

    # ECG-level safety: all windows below are resolved per SAMPLE, from this row's
    # own ECG time. `dict(zip(pid, ecg_time))` would silently keep one arbitrary
    # ECG per patient and re-introduce the leak the strict wall-clock rule exists
    # to close, because codes/labs belonging to a later ECG would count as history
    # for an earlier one.
    ecg_time_np = meta["ecg_time"].to_numpy(dtype="datetime64[ns]")
    lo_np = lo.to_numpy(dtype="datetime64[ns]")
    pid_arr = meta["pid"].to_numpy()
    n_ecg = pd.Series(pid_arr).value_counts()
    print(f"Heidelberg eval ECGs: {len(meta):,}")
    if len(meta) > len(pid_set):
        print(f"  ECG-level cohort: {len(meta)/len(pid_set):.2f} ECGs/patient "
              f"(max {int(n_ecg.max())}); per-sample time windows in use")

    # ---------- 2. demographics: age + sex ----------
    demo = pd.read_csv(args.demo_csv, usecols=["pid", "gender", "birthdate"],
                       dtype={"pid": str, "gender": str, "birthdate": str})
    demo["pid"] = demo["pid"].astype(str).str.zfill(10)
    demo["birthdate"] = pd.to_datetime(demo["birthdate"], errors="coerce")
    demo["sex"] = (demo["gender"].astype(str).str.upper() == "F").astype(np.float32)
    demo = demo.drop_duplicates("pid")[["pid", "birthdate", "sex"]]
    meta = meta.merge(demo, on="pid", how="left")
    meta["anchor_age"] = (meta["ecg_date"] - meta["birthdate"]).dt.days / 365.25
    meta["anchor_age"] = meta["anchor_age"].astype(np.float32)
    meta["sex"] = meta["sex"].astype(np.float32)
    print(f"  demographics: age miss={meta['anchor_age'].isna().mean()*100:.1f}%  "
          f"sex miss={meta['sex'].isna().mean()*100:.1f}%")

    # ---------- 3. ICD-10 flags (codes STRICTLY before THIS sample's ECG) ----------
    # The comparison is on a TRUE WALL-CLOCK DATETIME: `datum` (date) combined with
    # `zeit` (HH:MM:SS), compared against the ECG's `ecg_datetime`.
    #
    # The previous rule was `datum <= ecg_date` — date-only and INCLUSIVE. That was a
    # real leak, not an off-by-one: a code recorded later the SAME DAY as the ECG
    # passed the filter, so the event that prompted the ECG was recorded as "prior"
    # comorbidity. It bites hardest on the flags whose patterns ARE the outcome codes
    # — prior_mi and coronary_artery_disease both match I21/I22 (AMI), and stroke
    # matches I60-I64 — i.e. the label could be read back out of the features.
    #
    # MIMIC anchors on `dischtime < ecg_time` and excludes the entire index admission.
    # Heidelberg's tables carry no admission identifier, so strict wall-clock "<" is
    # the closest available equivalent. It is strictly safer than the old "<=", and it
    # is also LESS lossy: a code recorded the same day but before the ECG now counts
    # correctly as history instead of being ambiguous.
    print("Scanning diagnoses (ICD-10 flags, strict wall-clock rule) ...", flush=True)
    # Collect every qualifying code datetime per patient per flag, then answer
    # "does this sample have such a code strictly before its own ECG?" by binary
    # search. This is exact for any number of ECGs per patient.
    code_times: dict = {c: {} for c in ALL_ICD_COLS}
    for chunk in pd.read_csv(args.diag_csv, chunksize=2_000_000,
                             usecols=["pid", "icd10_code", "datum", "zeit"],
                             dtype={"pid": str, "icd10_code": str,
                                    "datum": str, "zeit": str},
                             low_memory=False):
        c = chunk.dropna(subset=["pid", "icd10_code", "datum"])
        if len(c) == 0:
            continue
        c["pid"] = c["pid"].astype(str).str.zfill(10)
        c = c[c["pid"].isin(pid_set)]
        if len(c) == 0:
            continue
        d = pd.to_datetime(c["datum"], errors="coerce")
        t = pd.to_datetime(c["zeit"], format="%H:%M:%S", errors="coerce")
        # Seconds-of-day; a missing/!parsing zeit (0.01% of rows) falls back to
        # 23:59:59 so the code can only ever be EXCLUDED, never wrongly kept as prior.
        tod = ((t.dt.hour * 3600 + t.dt.minute * 60 + t.dt.second)
               .fillna(86399))
        c["dt"] = d + pd.to_timedelta(tod, unit="s")
        c["code"] = _clean_code(c["icd10_code"])
        sub = c[c["dt"].notna()]
        if len(sub) == 0:
            continue
        for col in ALL_ICD_COLS:
            m = _matches_any(sub["code"], ICD10_PATTERNS[col])
            if not m.any():
                continue
            store = code_times[col]
            for pid, dt in zip(sub.loc[m, "pid"], sub.loc[m, "dt"]):
                store.setdefault(pid, []).append(dt.to_datetime64())

    flags = {c: np.zeros(len(meta), dtype=np.float32) for c in ALL_ICD_COLS}
    _pid_to_idx = _group_indices(pid_arr)
    for col in ALL_ICD_COLS:
        store = code_times[col]
        vals = flags[col]
        for pid, idxs in _pid_to_idx.items():
            arr = store.get(pid)
            if not arr:
                continue
            arr_np = np.sort(np.asarray(arr, dtype="datetime64[ns]"))
            ix = np.asarray(idxs)
            t = ecg_time_np[ix]
            ok = ~np.isnat(t)
            # side="left" -> number of code times strictly earlier than this ECG
            cnt = np.searchsorted(arr_np, t[ok], side="left")
            vals[ix[ok]] = (cnt > 0).astype(np.float32)
        print(f"  {col:14s}: {100*vals.mean():5.1f}%")

    # ---------- 4. Labs (most-recent in [ecg-72h, ecg]) ----------
    print("Scanning lab_data (8 labs) ...", flush=True)
    # Keep EVERY qualifying measurement per patient (not just the latest one), so
    # the [ecg-72h, ecg] window can be resolved per sample. With one ECG per
    # patient "latest overall" and "latest inside the window" coincide; at ECG
    # level they do not, and collapsing to a single value per patient would hand
    # later ECGs a lab drawn AFTER them (a leak) and earlier ECGs an unrelated one.
    lab_records: dict = {lab: {} for lab in LABS}   # lab -> pid -> [(dt, value)]
    ex_re = "|".join(EXCLUDE_TEXT)
    for chunk in pd.read_csv(args.lab_csv, sep=";", chunksize=2_000_000,
                             usecols=["pid", "N2KATTEXT", "N2VALUE", "N2UNIT",
                                      "N2LABOR_N2LADATUM", "N2LABOR_N2LATIME"],
                             dtype={"pid": str, "N2KATTEXT": str, "N2VALUE": str,
                                    "N2UNIT": str, "N2LABOR_N2LADATUM": str,
                                    "N2LABOR_N2LATIME": str}, low_memory=False):
        c = chunk.dropna(subset=["pid", "N2KATTEXT", "N2LABOR_N2LADATUM"])
        if len(c) == 0:
            continue
        c["pid"] = c["pid"].astype(str).str.zfill(10)
        c = c[c["pid"].isin(pid_set)]
        if len(c) == 0:
            continue
        c["dt"] = pd.to_datetime(c["N2LABOR_N2LADATUM"], errors="coerce") + \
            pd.to_timedelta(pd.to_datetime(c["N2LABOR_N2LATIME"], errors="coerce")
                            .dt.strftime("%H:%M:%S").fillna("00:00:00"))
        c = c.dropna(subset=["dt"])
        txt = c["N2KATTEXT"].astype(str).str.upper().str.replace("Ä", "A", regex=False)
        c = c[~txt.str.contains(ex_re, regex=True, na=False)]
        val = pd.to_numeric(c["N2VALUE"].astype(str).str.replace(",", ".", regex=False),
                            errors="coerce")
        unit = c["N2UNIT"].map(_norm_unit)
        for lab, conv in LABS.items():
            k_re = "|".join(LAB_KEYWORDS[lab])
            m = txt.str.contains(k_re, regex=True, na=False) & val.notna() & unit.isin(conv.keys())
            if not m.any():
                continue
            store = lab_records[lab]
            for pid, dt, v, u in zip(c.loc[m, "pid"], c.loc[m, "dt"],
                                     val[m], unit[m]):
                store.setdefault(pid, []).append(
                    (dt.to_datetime64(), float(v) * conv[str(u)]))

    lab_out = {lab: np.full(len(meta), np.nan, dtype=np.float32) for lab in LABS}
    for lab in LABS:
        store = lab_records[lab]
        vals = lab_out[lab]
        for pid, idxs in _pid_to_idx.items():
            recs = store.get(pid)
            if not recs:
                continue
            recs.sort(key=lambda x: x[0])
            dts = np.asarray([r[0] for r in recs], dtype="datetime64[ns]")
            vls = np.asarray([r[1] for r in recs], dtype=np.float64)
            for i in idxs:
                t = ecg_time_np[i]
                if np.isnat(t):
                    continue
                # side="right" -> last measurement at or before this ECG
                hi = int(np.searchsorted(dts, t, side="right"))
                if hi == 0:
                    continue
                # side="left" -> first measurement at or after ecg - lookback
                lo_i = int(np.searchsorted(dts, lo_np[i], side="left"))
                if lo_i < hi:
                    # most recent value inside [ecg - lookback, ecg]
                    vals[i] = vls[hi - 1]
        print(f"  {lab:12s}: {100*(~np.isnan(vals)).mean():5.1f}%")

    # ---------- 5. save ----------
    out = pd.DataFrame({
        "sample_id": meta["sample_id"],
        "anchor_age": meta["anchor_age"], "sex": meta["sex"],
        **{c: flags[c] for c in ALL_ICD_COLS},
        **{l: lab_out[l] for l in LABS},
    })
    out_path = args.out_dir / "heidelberg_fusion_features.csv"
    out.to_csv(out_path, index=False)
    print(f"\nSaved -> {out_path}  shape={out.shape}")


if __name__ == "__main__":
    main()
