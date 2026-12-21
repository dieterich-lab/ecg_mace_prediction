#!/usr/bin/env python3
"""Stream HEEDB-MGH tabular features out of the site archive without bulk extraction.

Why this exists
---------------
`heedb_v5/src/build_tabular_features.py` calls `load_icd()`, which needs
`/prj/acribis/heedb_v5.0/ECG/<site>/ICD_codes/*.csv`.  That site bundle is stored
as `I0001.tar.zst` (325 GB compressed, ~1 TB uncompressed).  Naively extracting
it "to get the ICD tables" would decompress the entire waveform corpus and write
tens of GB to disk.

It does not have to.  The tar members are ordered:

    #1  I0001/                     (dir)
    #2  I0001/ICD_codes/           (dir)
    #3  I0001/ICD_codes/icd9_codes.csv    2.58 GB
    #4  I0001/ICD_codes/icd10_codes.csv   2.54 GB
    #5  I0001/ICD_codes/README
    #6  I0001/metadata/            (dir)
    #7  I0001/metadata/metadata.csv       3.09 GB
    ... ECG waveforms / 12SL diagnoses ...

so the ICD tables are the FIRST data members in the stream.  We open the archive
as a non-seekable tar stream, consume only members #3 and #4, then `break` and
kill the decompressor.  ~5.1 GB of decompressed CSV is read; the remaining ~1 TB
is never touched.  Nothing bulk is written: the only outputs are

  * a small per-patient CSV (age, sex, 14 ICD flags), and
  * optional per-split float32 (N, 16) matrices for fusion, matching exactly
    what `build_tabular_features.py` would have produced.

Semantics of the per-ECG matrices (model inputs)
-------------------------------------------------
  age      = AgeAtAcquisition / 365.25      (source field is in DAYS)
  sex_male = SexDSC.lower() == "male"
  flag k   = the earliest DATED matching ICD-9/10 code falls on a calendar day
             strictly before THIS ECG's calendar day (undated codes ignored)

Only the earliest matching date per (patient, flag) is needed, so the stream
keeps O(n_patients) state.  RECORDED_DT is date-only (midnight), so a strict
calendar-day comparison is used: it excludes codes from the index encounter and
is the same rule as the HEEDB-EUH extractor (`extract_emory_fusion_features.py`).

FIXED 2026-11-18 -- temporal look-ahead.  Until then the flags were computed at
PATIENT level (`min(code_time) <= max(ECG_time)` of the patient, the effective
behaviour of the old `build_tabular_features.build_comorbidity_flags`) and
broadcast to every ECG, so earlier ECGs inherited diagnoses recorded after them
(25 % of ECGs had >=1 such flag; see `verify_heedb_flag_leakage.py` and
`heedb_v5/outputs/flag_leakage_check/`).  The per-patient CSV below keeps that
patient-level definition because it is a *descriptive* patient summary
("any code before the patient's last ECG"); it must never be used as a model input.

Coverage note: the MGH ICD extract starts in 2014-2015, so ECGs recorded before
then cannot carry any prior code under the per-ECG rule.

Usage
-----
  python mimic_iv/src/mace_prediction/stream_heedb_tabular.py \
      --cohort  heedb_v5/files/heedb_clean_cohort_full.csv \
      --out-prefix heedb_v5/files/heedb_tabular_full

  # reproduce the subsample exactly and diff against the shipped matrices
  python mimic_iv/src/mace_prediction/stream_heedb_tabular.py \
      --cohort heedb_v5/files/heedb_clean_cohort.csv \
      --out-prefix /tmp/heedb_tab_sub \
      --meta-dir /tmp/mnt_heedb_sub \
      --validate-against heedb_v5/outputs/fusion_v5_tab16
"""

from __future__ import annotations

import argparse
import io
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Feature definitions -- imported from the canonical builder so the two can
# never drift apart.  Falling back to an inline copy keeps this script usable
# if `heedb_v5/src` is not on sys.path.
# ---------------------------------------------------------------------------
try:  # pragma: no cover - depends on repo layout
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "heedb_v5" / "src"))
    from build_tabular_features import (  # type: ignore
        FEATURE_NAMES,
        ICD9_PATTERNS,
        ICD10_PATTERNS,
    )
except Exception:  # pragma: no cover
    ICD9_PATTERNS = {
        "heart_failure": ["428"],
        "ckd": ["585"],
        "diabetes": ["250"],
        "hypertension": ["401", "402", "403", "404", "405"],
        "prior_mi": ["410", "412"],
        "afib": ["4273"],
        "stroke": ["430", "431", "432", "433", "434", "435", "436", "437", "438"],
        "hyperlipidemia": ["272"],
        "pad": ["440", "443"],
        "valvular_heart_disease": ["394", "395", "396", "397", "398", "424"],
        "congenital_heart_disease": ["745", "746", "747"],
        "abdominal_aortic_aneurysm": ["441"],
        "coronary_artery_disease": ["410", "411", "412", "413", "414"],
        "cancer": [str(i) for i in range(140, 210)],
    }
    ICD10_PATTERNS = {
        "heart_failure": ["I50"],
        "ckd": ["N18"],
        "diabetes": ["E10", "E11", "E13"],
        "hypertension": ["I10", "I11", "I12", "I13", "I15"],
        "prior_mi": ["I21", "I22", "I252"],
        "afib": ["I48"],
        "stroke": ["I60", "I61", "I62", "I63", "I64", "I65", "I66", "I67", "I68", "I69"],
        "hyperlipidemia": ["E78"],
        "pad": ["I70", "I73"],
        "valvular_heart_disease": ["I05", "I06", "I07", "I08", "I34", "I35", "I36", "I37", "I38", "I39"],
        "congenital_heart_disease": ["Q20", "Q21", "Q22", "Q23", "Q24", "Q25", "Q26"],
        "abdominal_aortic_aneurysm": ["I71"],
        "coronary_artery_disease": ["I20", "I21", "I22", "I23", "I24", "I25"],
        "cancer": ["C"],
    }
    FEATURE_NAMES = ["age", "sex_male"] + list(ICD9_PATTERNS.keys())

FLAG_NAMES = [n for n in FEATURE_NAMES if n not in ("age", "sex_male")]

# Sentinel handling.  Real timestamps are positive int64 ns since epoch.
# A NaT-dated diagnosis counts as "before" any ECG, so it gets a very negative
# stamp; a patient whose ECGs all have unparseable times gets a `t_max` equal to
# that same sentinel, which lets NaT-dated codes match while dated codes cannot.
NAT_SENTINEL = np.int64(-9_000_000_000_000_000_000)

CHUNK_ROWS = 3_000_000


class _PipeReader(io.RawIOBase):
    """Adapt a non-seekable tar member into something pandas can chunk-read.

    In stream mode ("r|") tarfile hands back an ExFileObject whose fileobj is an
    internal `_Stream` that implements `read` but not `seekable`, so passing it
    straight to `pd.read_csv` raises AttributeError.  This shim exposes the
    minimal raw-IO contract so `io.BufferedReader` can wrap it.
    """

    def __init__(self, fh):
        self._fh = fh

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return False

    def writable(self) -> bool:
        return False

    def readinto(self, b) -> int:
        data = self._fh.read(len(b))
        n = len(data)
        b[:n] = data
        return n


def _text_reader(fh):
    return io.TextIOWrapper(
        io.BufferedReader(_PipeReader(fh), buffer_size=1 << 20),
        encoding="utf-8",
        errors="replace",
        newline="",
    )


def log(msg: str = "") -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# 1. Stream the two ICD members straight out of the tar.zst
# ---------------------------------------------------------------------------
def stream_icd_members(
    archive: Path,
    want: dict[str, str],
    pid_to_row: dict[int, int],
    n_patients: int,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Read only the requested members, aggregating per-patient earliest match.

    Returns ({flag: int64 array of earliest matching stamp}, stats).
    """
    earliest = {f: np.full(n_patients, np.iinfo(np.int64).max, dtype=np.int64) for f in FLAG_NAMES}
    stats = {"rows_read": 0, "rows_matched_patient": 0, "members": []}

    proc = subprocess.Popen(
        ["zstd", "-dc", "-T0", str(archive)],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=1 << 20,
    )
    assert proc.stdout is not None

    pending = dict(want)  # member basename -> flag family ("icd9"/"icd10")
    t0 = time.time()

    try:
        # mode "r|" = non-seekable stream; we can stop at any member boundary.
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tf:
            for member in tf:
                base = Path(member.name).name
                family = pending.get(base)
                if family is None:
                    continue

                stats["members"].append(member.name)
                log(f"  streaming {member.name}  ({member.size / 1e9:.2f} GB) ...")

                patterns = ICD9_PATTERNS if family == "icd9" else ICD10_PATTERNS
                code_col = "DIAGNOSIS_ICD9_CD" if family == "icd9" else "DIAGNOSIS_ICD10_CD"

                fh = tf.extractfile(member)
                assert fh is not None
                reader = pd.read_csv(
                    _text_reader(fh),
                    usecols=["BDSPPatientID", "RECORDED_DT", code_col],
                    dtype={"BDSPPatientID": "int64", "RECORDED_DT": "string", code_col: "string"},
                    chunksize=CHUNK_ROWS,
                    engine="c",
                )

                n_local = 0
                for chunk in reader:
                    n_local += len(chunk)
                    stats["rows_read"] += len(chunk)

                    # earliest DATED stamp per patient; undated codes cannot be
                    # placed relative to an ECG and are ignored (HEEDB-EUH rule)
                    ts = pd.to_datetime(chunk["RECORDED_DT"], errors="coerce")
                    nat = ts.isna().to_numpy()
                    stats["undated_rows"] = stats.get("undated_rows", 0) + int(nat.sum())
                    stamp = np.where(
                        nat,
                        np.iinfo(np.int64).max,
                        ts.to_numpy(dtype="datetime64[ns]").astype(np.int64),
                    )

                    rows = chunk["BDSPPatientID"].map(pid_to_row)
                    keep = rows.notna().to_numpy() & ~nat
                    if not keep.any():
                        continue
                    stats["rows_matched_patient"] += int(keep.sum())
                    rows_idx = rows.to_numpy(dtype="float64")[keep].astype(np.int64)
                    stamp_k = stamp[keep]
                    # MGH stores codes dotted ("427.31", "I25.2"); strip dots so
                    # 4-character patterns match, exactly as the MIMIC-IV, HEEDB-EUH
                    # and UKHD extractors do (FIXED 2026-11-18: before this, ICD-9
                    # "4273" and ICD-10 "I25x" patterns matched 0 MGH patients).
                    codes = (chunk[code_col][keep].fillna("")
                             .str.replace(".", "", regex=False).str.upper().str.strip())

                    for flag, pats in patterns.items():
                        hit = codes.str.startswith(tuple(pats)).to_numpy()
                        if not hit.any():
                            continue
                        np.minimum.at(earliest[flag], rows_idx[hit], stamp_k[hit])

                log(f"    {n_local:,} diagnosis rows, {time.time() - t0:.0f}s elapsed")
                del pending[base]
                if not pending:
                    log("  both ICD members consumed -- stopping the decompressor "
                        "(waveform bulk never read)")
                    break
    finally:
        try:
            proc.kill()
        except Exception:
            pass
        try:
            proc.stdout.close()
        except Exception:
            pass

    if pending:
        raise RuntimeError(f"members not found in archive: {sorted(pending)}")
    return earliest, stats


# ---------------------------------------------------------------------------
# 2. Cohort demographics + per-patient ECG-time summary
# ---------------------------------------------------------------------------
def load_cohort(cohort_csv: Path) -> tuple[pd.DataFrame, dict[int, int]]:
    log(f"  reading {cohort_csv.name} ...")
    cols = ["BDSPPatientID", "ECGAcquisitionTime", "AgeAtAcquisition", "SexDSC"]
    coh = pd.read_csv(cohort_csv, usecols=cols)
    coh["ecg_dt"] = pd.to_datetime(coh["ECGAcquisitionTime"], errors="coerce")

    per_patient = (
        coh.groupby("BDSPPatientID", sort=True)
        .agg(
            n_ecg=("ECGAcquisitionTime", "size"),
            t_max=("ecg_dt", "max"),
            age_days=("AgeAtAcquisition", "first"),
            sex=("SexDSC", "first"),
        )
        .reset_index()
    )
    pid_to_row = {int(p): i for i, p in enumerate(per_patient["BDSPPatientID"])}
    log(f"    {len(coh):,} ECGs / {len(per_patient):,} patients")
    return per_patient, pid_to_row


# ---------------------------------------------------------------------------
# 3. Assemble
# ---------------------------------------------------------------------------
def build_features(per_patient: pd.DataFrame, earliest: dict[str, np.ndarray]) -> pd.DataFrame:
    t_max = per_patient["t_max"].to_numpy(dtype="datetime64[ns]")
    t_max_ns = np.where(
        pd.isna(per_patient["t_max"]).to_numpy(),
        NAT_SENTINEL,
        t_max.astype(np.int64),
    )

    out = pd.DataFrame({"BDSPPatientID": per_patient["BDSPPatientID"].to_numpy()})
    out["n_ecg"] = per_patient["n_ecg"].to_numpy()
    out["age_days"] = per_patient["age_days"].to_numpy()
    out["age"] = (per_patient["age_days"].to_numpy(dtype="float64") / 365.25).astype("float32")
    out["sex_male"] = (
        per_patient["sex"].astype("string").str.lower().fillna("") == "male"
    ).astype("int8")

    for flag in FLAG_NAMES:
        out[flag] = (earliest[flag] <= t_max_ns).astype("int8")
    return out


DAY_NS = np.int64(86_400 * 10**9)


def per_ecg_flags(earliest: dict[str, np.ndarray], rows: np.ndarray,
                  ecg_time: pd.Series, missing_before: str | None = None) -> dict[str, np.ndarray]:
    """flag = earliest dated matching code's calendar day < this ECG's calendar day.

    missing_before (YYYY-MM-DD): ECGs recorded before this date -- or with an
    unparseable time -- get NaN flags ("history not observable") instead of 0.
    The MGH ICD extract starts in June 2014 (939 of 63.0 M rows are older) and only
    reaches steady volume around 2016-17, so a 0 for an earlier ECG means "unknown",
    not "no disease". LightGBM treats NaN as missing natively.
    """
    et = pd.to_datetime(ecg_time, errors="coerce")
    et_ok = et.notna().to_numpy()
    et_day = np.where(et_ok, et.to_numpy(dtype="datetime64[ns]").astype(np.int64) // DAY_NS, 0)
    unobserved = ~et_ok
    if missing_before is not None:
        cut = np.int64(pd.Timestamp(missing_before).value) // DAY_NS
        unobserved = unobserved | (et_day < cut)
    out = {}
    for flag in FLAG_NAMES:
        e = earliest[flag][rows]
        has = e != np.iinfo(np.int64).max
        e_day = np.where(has, e // DAY_NS, 0)
        v = (has & et_ok & (e_day < et_day)).astype(np.float32)
        v[unobserved] = np.nan
        out[flag] = v
    return out


def emit_splits(earliest: dict[str, np.ndarray], pid_to_row: dict[int, int],
                meta_dir: Path, ecg_out: Path, cohort_csv: Path,
                splits: list[str], missing_before: str | None = None) -> None:
    """Write float32 (N,16) matrices aligned to each split's metadata row order.

    Comorbidity flags are computed per ECG (see module docstring)."""
    coh = pd.read_csv(
        cohort_csv,
        usecols=["BDSPPatientID", "ECGAcquisitionTime", "AgeAtAcquisition", "SexDSC"],
    )
    coh = coh.drop_duplicates(subset=["BDSPPatientID", "ECGAcquisitionTime"]).copy()
    coh["key"] = coh["BDSPPatientID"].astype(str) + "|" + coh["ECGAcquisitionTime"].astype(str)

    ecg_out.mkdir(parents=True, exist_ok=True)

    for split in splits:
        meta_path = meta_dir / f"{split}_metadata.csv"
        if not meta_path.exists():
            log(f"  [skip] {meta_path} not found")
            continue
        meta = pd.read_csv(meta_path)
        meta["key"] = meta["BDSPPatientID"].astype(str) + "|" + meta["ECGAcquisitionTime"].astype(str)

        m = meta[["key", "BDSPPatientID"]].merge(
            coh[["key", "AgeAtAcquisition", "SexDSC"]], on="key", how="left"
        )
        matched = m["AgeAtAcquisition"].notna().mean()

        tab = np.zeros((len(meta), len(FEATURE_NAMES)), dtype=np.float32)
        tab[:, FEATURE_NAMES.index("age")] = (
            m["AgeAtAcquisition"].to_numpy(dtype="float64") / 365.25
        ).astype(np.float32)
        tab[:, FEATURE_NAMES.index("sex_male")] = (
            m["SexDSC"].astype("string").str.lower().fillna("") == "male"
        ).astype(np.float32)

        rows = meta["BDSPPatientID"].map(pid_to_row)
        if rows.isna().any():
            raise RuntimeError(f"{split}: {int(rows.isna().sum())} ECGs whose patient "
                               f"is not in {cohort_csv.name}")
        flags = per_ecg_flags(earliest, rows.to_numpy(dtype=np.int64),
                              meta["ECGAcquisitionTime"], missing_before)
        for flag in FLAG_NAMES:
            tab[:, FEATURE_NAMES.index(flag)] = flags[flag]

        dest = ecg_out / f"tabular_{split}.npy"
        np.save(dest, tab)
        means = {n: round(float(v), 3) for n, v in zip(FEATURE_NAMES, np.nanmean(tab, axis=0))}
        log(f"  [{split}] {tab.shape[0]:,} x {tab.shape[1]} -> {dest}")
        log(f"    coverage(age/sex join)={matched:.4f}  means={means}")


def validate(ecg_out: Path, truth_dir: Path, splits: list[str]) -> bool:
    ok = True
    for split in splits:
        mine = ecg_out / f"tabular_{split}.npy"
        truth = truth_dir / f"tabular_{split}.npy"
        if not mine.exists() or not truth.exists():
            log(f"  [{split}] cannot validate (missing {mine if not mine.exists() else truth})")
            ok = False
            continue
        a, b = np.load(mine), np.load(truth)
        if a.shape != b.shape:
            log(f"  [{split}] SHAPE MISMATCH {a.shape} vs {b.shape}")
            ok = False
            continue
        bad = []
        for i, name in enumerate(FEATURE_NAMES):
            ca, cb = a[:, i], b[:, i]
            nan_a, nan_b = np.isnan(ca), np.isnan(cb)
            both = ~nan_a & ~nan_b
            flip = int((np.round(ca[both], 3) != np.round(cb[both], 3)).sum())
            maxdev = float(np.nanmax(np.abs(ca[both] - cb[both]))) if both.any() else 0.0
            status = "OK " if flip == 0 and maxdev < 5e-3 else "DIFF"
            if status == "DIFF":
                bad.append((name, flip, maxdev))
            log(f"  [{split}] {status} {name:<28} mismatches={flip:>7} "
                f"max|dev|={maxdev:.2e} nan={int(nan_a.sum()):>7}/{int(nan_b.sum()):>7}")
        if bad:
            ok = False
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive", type=Path, default=Path("/prj/acribis/heedb_v5.0/ECG/I0001.tar.zst"))
    ap.add_argument("--site", default="I0001")
    ap.add_argument("--cohort", type=Path, required=True)
    ap.add_argument("--out-prefix", type=Path, required=True,
                    help="per-patient CSV is written to <prefix>_patient.csv")
    ap.add_argument("--meta-dir", type=Path, default=None,
                    help="dir with {split}_metadata.csv; enables per-split matrices")
    ap.add_argument("--ecg-out-dir", type=Path, default=None,
                    help="where to write tabular_{split}.npy (default <prefix>_splits)")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--validate-against", type=Path, default=None,
                    help="dir containing reference tabular_{split}.npy")
    ap.add_argument("--flags-missing-before", default=None, metavar="YYYY-MM-DD",
                    help="set comorbidity flags to NaN for ECGs recorded before this date "
                         "(before the ICD extract covers the patient's history)")
    ap.add_argument("--earliest-cache", type=Path, default=None,
                    help="npz of per-patient earliest dated code per flag (pid, e_<flag>); "
                         "loaded if it exists, otherwise written after streaming")
    args = ap.parse_args()

    log(f"Streaming HEEDB tabular features  (site={args.site})")
    log(f"  archive: {args.archive}")
    per_patient, pid_to_row = load_cohort(args.cohort)
    pids = per_patient["BDSPPatientID"].to_numpy()

    if args.earliest_cache and args.earliest_cache.exists():
        z = np.load(args.earliest_cache)
        if not np.array_equal(z["pid"], pids):
            raise RuntimeError(f"{args.earliest_cache} was built for a different cohort")
        earliest = {f: z[f"e_{f}"] for f in FLAG_NAMES}
        log(f"  loaded per-patient earliest codes from {args.earliest_cache} (no archive pass)")
    else:
        want = {
            "icd9_codes.csv": "icd9",
            "icd10_codes.csv": "icd10",
        }
        log("  streaming ICD members from the head of the archive ...")
        earliest, stats = stream_icd_members(args.archive, want, pid_to_row, len(per_patient))
        log(f"  diagnosis rows read: {stats['rows_read']:,} "
            f"(in-cohort patients: {stats['rows_matched_patient']:,}, "
            f"undated, ignored: {stats.get('undated_rows', 0):,})")
        if args.earliest_cache:
            args.earliest_cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(args.earliest_cache, pid=pids, **{f"e_{f}": earliest[f] for f in FLAG_NAMES})
            log(f"  wrote {args.earliest_cache}")

    feats = build_features(per_patient, earliest)
    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    patient_csv = args.out_prefix.with_name(args.out_prefix.name + "_patient.csv")
    feats.to_csv(patient_csv, index=False)
    log(f"  wrote {patient_csv}  ({patient_csv.stat().st_size / 1e6:.1f} MB, "
        f"{len(feats):,} patients)")

    # ---- descriptive summary (feeds Table 1, ECG-weighted and patient-weighted)
    w = feats["n_ecg"].to_numpy()
    log("\n  Feature prevalence (patients / ECGs):")
    log(f"    {'feature':<28}{'patients':>12}{'ECGs':>12}")
    for flag in FLAG_NAMES:
        v = feats[flag].to_numpy()
        log(f"    {flag:<28}{100 * v.mean():>11.2f}%{100 * np.average(v, weights=w):>11.2f}%")
    log(f"    {'age mean+-SD (y)':<28}{np.nanmean(feats['age']):>8.1f} +- {np.nanstd(feats['age']):.1f}"
        f"   valid={100 * feats['age'].notna().mean():.1f}%")
    log(f"    {'male':<28}{100 * feats['sex_male'].mean():>11.2f}%"
        f"{100 * np.average(feats['sex_male'], weights=w):>11.2f}%")

    if args.meta_dir:
        ecg_out = args.ecg_out_dir or args.out_prefix.with_name(args.out_prefix.name + "_splits")
        emit_splits(earliest, pid_to_row, args.meta_dir, ecg_out, args.cohort, args.splits,
                    args.flags_missing_before)
        if args.validate_against:
            log("\n  Validating against reference matrices ...")
            if validate(ecg_out, args.validate_against, args.splits):
                log("  VALIDATION PASSED")
            else:
                log("  VALIDATION FOUND DIFFERENCES")


if __name__ == "__main__":
    main()
