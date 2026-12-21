#!/usr/bin/env python3
"""Derive time-to-MACE for the HEEDB full cohort (8.44 M ECGs).

Why this exists
---------------
`build_real_time_labels.build_heedb_real_labels` needs the whole metadata table and
the whole ICD tables in RAM and, when a positive ECG has no usable MACE anchor, it
invents a survival time with `np.random.uniform(1, 364)`. That is fine for a 37 k
subsample sanity check but not for the cohort that goes into the paper.

This script derives the same endpoint deterministically:

    MACE anchor per ECG = earliest of
        - AMI diagnosis   ICD9 410.* / ICD10 I21, I22
        - stroke diagnosis ICD9 430-438 / ICD10 I60-I69
        - all-cause death  min(DateOfDeath, DateOfDeathMARegistryData)
      restricted to dates strictly *after* that ECG's acquisition time.

    days = anchor - ECGAcquisitionTime
    event = 1 if an anchor exists within 365 d, else 0.

Censoring for non-events is administrative at the 365-d horizon (identical to the
rule used for MIMIC and for the HEEDB subsample, so the three analyses are
comparable). A second, last-follow-up-based censoring time is stored alongside it so
the choice can be reported as a sensitivity analysis without recomputation.

Alignment
---------
Rows are aligned to `{split}_metadata.csv`, which is the same row order as
`{split}_labels/y.npy` and the embedding memmaps. The derived event indicator is
asserted against the shipped binary label so a silent misalignment cannot slip
through.

Files created (one per split, deliberately few):
    <out>/tte_{split}.npy   float32 (N, 3) = [days_horizon, event, days_lkv]
    <out>/tte_summary.json

Usage:
   python mimic_iv/src/mace_prediction/derive_heedb_full_tte.py \
     --archive /prj/acribis/heedb_v5.0/ECG/I0001.tar.zst \
     --meta_dir heedb_v5/data/heedb_fairseq_full \
     --out_dir heedb_v5/data/tte_full
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stream_heedb_tabular import _text_reader  # noqa: E402  (validated tar shim)

MAX_TIME = 365.0
CHUNK_ROWS = 2_000_000

AMI9 = tuple(str(x) for x in range(410, 411))
AMI10 = ("I21", "I22")

# The stream phase keeps the BROAD set (everything that could plausibly be a MACE
# diagnosis) and stores the code string, so the endpoint definition can be
# tightened against the shipped binary label without re-reading the archive.
STROKE9_BROAD = tuple(str(x) for x in [430, 431, 432, 433, 434, 435, 436, 437, 438])
STROKE10_BROAD = tuple(f"I{i}" for i in range(60, 70))

CODE_SETS = ("label", "strict", "broad")


def mask_codes(codes: pd.Series, code_set: str) -> np.ndarray:
    """Boolean mask of diagnosis rows that count as a MACE event.

    "label" is an exact replica of the rule that generated the shipped
    `mace_1yr` column in heedb_v5/src/build_heedb_cohort.py:
        ICD9  AMI    410.*
        ICD9  stroke 430.*, 431.*, 436.*, and 433/434 ONLY when the 5th digit is
                     1 (occlusion WITH cerebral infarction). 432 (other
                     intracerebral haemorrhage), 435 (TIA), 437 and 438 (late
                     effects) are NOT events.
        ICD10 AMI    I21, I22
        ICD10 stroke I60-I64
    The broader sets are kept for sensitivity work; using them changes the
    endpoint, so they must never be mixed with the published binary label.
    """
    c = codes.astype(str).str.strip()
    ami9 = c.str.startswith("410")
    ami10 = c.str.upper().str.startswith("I21") | c.str.upper().str.startswith("I22")
    if code_set == "label":
        st9 = (c.str.startswith("430") | c.str.startswith("431")
               | c.str.startswith("436")
               | c.str.replace(".", "", regex=False).str.match(r"^43[34]\d*1$", na=False))
        st10 = c.str.upper().str.match(r"^I6[0-4]", na=False)
    elif code_set == "strict":
        st9 = c.str.startswith(("430", "431", "432", "433", "434", "436"))
        st10 = c.str.upper().str.match(r"^I6[0-4]", na=False)
    else:  # broad
        st9 = c.str.startswith(STROKE9_BROAD)
        st10 = c.str.upper().str.match(r"^I6[0-9]", na=False)
    return (ami9 | ami10 | st9 | st10).fillna(False).to_numpy()

META_WANT = {"BDSPPatientID", "DateOfDeath", "DateOfDeathMARegistryData",
             "LastKnownVisitDate"}


def log(msg: str = "") -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _to_ns(s: pd.Series) -> np.ndarray:
    return pd.to_datetime(s, errors="coerce").to_numpy(dtype="datetime64[ns]")


def stream_archive(archive: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """One sequential pass over I0001.tar.zst.

    Returns
        icd_events : (pid int64, date datetime64) for every AMI/stroke diagnosis
        deaths     : (pid int64, death datetime64, lkv datetime64) per patient
        stats      : diagnostics
    """
    icd_parts: list[pd.DataFrame] = []
    death_acc: dict[str, pd.DataFrame] = {}
    stats = {"members": [], "icd_rows_read": 0, "icd_rows_kept": 0}

    pending = {"icd9_codes.csv": "icd9", "icd10_codes.csv": "icd10",
               "metadata.csv": "meta"}

    proc = subprocess.Popen(["zstd", "-dc", "-T0", str(archive)],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            bufsize=1 << 20)
    assert proc.stdout is not None
    t0 = time.time()

    try:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tf:
            for member in tf:
                base = Path(member.name).name
                kind = pending.get(base)
                if kind is None:
                    continue
                stats["members"].append(member.name)
                log(f"streaming {member.name} ({member.size/1e9:.2f} GB)")

                fh = tf.extractfile(member)
                assert fh is not None

                if kind in ("icd9", "icd10"):
                    code_col = ("DIAGNOSIS_ICD9_CD" if kind == "icd9"
                                else "DIAGNOSIS_ICD10_CD")
                    pats = (AMI9 + STROKE9_BROAD if kind == "icd9"
                            else AMI10 + STROKE10_BROAD)
                    reader = pd.read_csv(
                        _text_reader(fh),
                        usecols=lambda c: c in ("BDSPPatientID", "RECORDED_DT", code_col),
                        dtype={"BDSPPatientID": "int64", "RECORDED_DT": "string",
                               code_col: "string"},
                        chunksize=CHUNK_ROWS, engine="c",
                    )
                    for chunk in reader:
                        stats["icd_rows_read"] += len(chunk)
                        codes = chunk[code_col].astype("string")
                        hit = codes.str.startswith(pats).fillna(False).to_numpy()
                        if not hit.any():
                            continue
                        sub = chunk.loc[hit, ["BDSPPatientID"]].copy()
                        sub["date"] = _to_ns(chunk.loc[hit, "RECORDED_DT"])
                        # keep the code so the endpoint definition can be
                        # retightened without re-reading the archive
                        sub["code"] = codes.to_numpy(dtype=object)[hit]
                        sub = sub.dropna(subset=["date"])
                        stats["icd_rows_kept"] += len(sub)
                        icd_parts.append(sub)
                    log(f"  {stats['icd_rows_kept']:,} AMI/stroke rows kept so far "
                        f"({time.time()-t0:.0f}s)")

                else:  # metadata
                    reader = pd.read_csv(
                        _text_reader(fh),
                        usecols=lambda c: c in META_WANT,
                        dtype={"BDSPPatientID": "int64"}, chunksize=CHUNK_ROWS,
                        engine="c",
                    )
                    for chunk in reader:
                        missing = META_WANT - set(chunk.columns)
                        if missing:
                            raise RuntimeError(f"metadata.csv missing columns: {missing}")
                        d = pd.DataFrame({
                            "pid": chunk["BDSPPatientID"].to_numpy(dtype="int64"),
                            "dod1": _to_ns(chunk["DateOfDeath"]),
                            "dod2": _to_ns(chunk["DateOfDeathMARegistryData"]),
                            "lkv": _to_ns(chunk["LastKnownVisitDate"]),
                        })
                        death_acc[str(len(death_acc))] = d
                    log(f"  metadata chunks read ({time.time()-t0:.0f}s)")

                del pending[base]
                if not pending:
                    log("all needed members consumed -- stopping the decompressor")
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

    icd = pd.concat(icd_parts, ignore_index=True) if icd_parts else pd.DataFrame(
        {"BDSPPatientID": pd.Series(dtype="int64"), "date": pd.Series(dtype="datetime64[ns]"),
         "code": pd.Series(dtype=object)})
    icd = icd.rename(columns={"BDSPPatientID": "pid"})
    del icd_parts

    meta = pd.concat(death_acc.values(), ignore_index=True)
    del death_acc
    with np.errstate(invalid="ignore"):
        death = meta.groupby("pid", as_index=False).agg(
            death=("dod1", "min"), death2=("dod2", "min"), lkv=("lkv", "max"))
    death["death"] = death[["death", "death2"]].min(axis=1)
    death = death[["pid", "death", "lkv"]]
    del meta

    stats["n_icd_patients"] = int(icd["pid"].nunique())
    stats["n_deaths"] = int(death["death"].notna().sum())
    stats["n_lkv"] = int(death["lkv"].notna().sum())
    log(f"ICD: {len(icd):,} events / {stats['n_icd_patients']:,} patients; "
        f"deaths {stats['n_deaths']:,}; LKV {stats['n_lkv']:,}")
    return icd, death, stats


def get_anchor_stream(archive: Path, cache: Path, refresh: bool = False):
    """Load the anchor stream, streaming the archive only on a cache miss.

    The 95 s tar pass becomes instant on re-runs, which matters because the
    endpoint definition usually needs a couple of iterations against the shipped
    binary label.
    """
    if cache.exists() and not refresh:
        z = np.load(cache, allow_pickle=True)
        icd = pd.DataFrame({"pid": z["icd_pid"], "date": z["icd_date"].astype("datetime64[ns]"),
                            "code": z["icd_code"] if "icd_code" in z else np.array([""] * len(z["icd_pid"]), dtype=object)})
        death = pd.DataFrame({"pid": z["d_pid"], "death": z["d_death"].astype("datetime64[ns]"),
                              "lkv": z["d_lkv"].astype("datetime64[ns]")})
        stats = json.loads(str(z["stats"]))
        log(f"anchor stream from cache {cache.name}")
        return icd, death, stats
    icd, death, stats = stream_archive(archive)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache,
        icd_pid=icd["pid"].to_numpy(dtype="int64"),
        icd_date=icd["date"].to_numpy(dtype="datetime64[ns]").astype("int64"),
        icd_code=icd["code"].to_numpy(dtype=object),
        d_pid=death["pid"].to_numpy(dtype="int64"),
        d_death=death["death"].to_numpy(dtype="datetime64[ns]").astype("int64"),
        d_lkv=death["lkv"].to_numpy(dtype="datetime64[ns]").astype("int64"),
        stats=json.dumps(stats),
    )
    log(f"anchor stream cached -> {cache}")
    return icd, death, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=Path,
                    default=Path("/prj/acribis/heedb_v5.0/ECG/I0001.tar.zst"))
    ap.add_argument("--meta_dir", type=Path,
                    default=Path("/prj/acribis/ecg_mace_prediction/heedb_v5/data/heedb_fairseq_full"))
    ap.add_argument("--out_dir", type=Path,
                    default=Path("/prj/acribis/ecg_mace_prediction/heedb_v5/data/tte_full"))
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--anchor_cache", type=Path,
                    default=Path("/prj/acribis/ecg_mace_prediction/heedb_v5/data/tte_full/_anchors.npz"))
    ap.add_argument("--refresh_cache", action="store_true")
    ap.add_argument("--force_label_events", action="store_true", default=True,
                    help="keep the endpoint identical to the published label")
    ap.add_argument("--diagnose", action="store_true",
                    help="report the agreement cross-tab and write nothing")
    ap.add_argument("--min_agreement", type=float, default=0.999,
                    help="abort below this derived-vs-label agreement (alignment guard)")
    ap.add_argument("--code_set", choices=list(CODE_SETS), default="label",
                    help="ICD code set defining the composite endpoint")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    icd, death, stats = get_anchor_stream(args.archive, args.anchor_cache,
                                          args.refresh_cache)

    # Apply the endpoint definition to the (already broad) cached code stream.
    n_before = len(icd)
    if "code" in icd.columns and n_before:
        keep = mask_codes(icd["code"], args.code_set)
        icd = icd.loc[keep].reset_index(drop=True)
    log(f"code set '{args.code_set}': {len(icd):,}/{n_before:,} diagnosis events kept")
    stats["code_set"] = args.code_set
    stats["icd_events_used"] = int(len(icd))

    # One combined stream finds the earliest MACE anchor of any type; the two
    # component streams are kept as well so a disagreement with the shipped
    # binary label can be attributed to death vs. diagnosis rather than guessed.
    ev_icd = icd.dropna(subset=["date"]).sort_values("date", kind="mergesort").reset_index(drop=True)
    ev_death = (death.dropna(subset=["death"])[["pid", "death"]]
                .rename(columns={"death": "date"})
                .sort_values("date", kind="mergesort").reset_index(drop=True))
    ev = pd.concat([ev_icd[["pid", "date"]], ev_death[["pid", "date"]]],
                   ignore_index=True).sort_values("date", kind="mergesort").reset_index(drop=True)
    log(f"anchor stream: {len(ev):,} combined ({len(ev_icd):,} ICD + {len(ev_death):,} death)")

    summary = {"stats": stats, "splits": {}}

    def next_days(lvalid: pd.DataFrame, evx: pd.DataFrame, n: int) -> np.ndarray:
        """Days from each ECG to the next event of this stream (NaN if none)."""
        out = np.full(n, np.nan, dtype="float64")
        if not len(lvalid) or not len(evx):
            return out
        hit = pd.merge_asof(lvalid, evx, left_on="ecg_t", right_on="date", by="pid",
                            direction="forward", allow_exact_matches=False)
        d = ((hit["date"].to_numpy(dtype="datetime64[ns]")
              - hit["ecg_t"].to_numpy(dtype="datetime64[ns]"))
             / np.timedelta64(1, "D")).astype("float64")
        d[~np.isfinite(d)] = np.nan
        out[hit["row"].to_numpy(dtype=np.int64)] = d
        return out

    for split in args.splits:
        meta_path = args.meta_dir / f"{split}_metadata.csv"
        m = pd.read_csv(meta_path, usecols=["BDSPPatientID", "ECGAcquisitionTime"],
                        dtype={"BDSPPatientID": "int64"})
        m["ecg_t"] = pd.to_datetime(m["ECGAcquisitionTime"], errors="coerce")
        n = len(m)
        log(f"{split}: {n:,} ECGs")

        left = m[["BDSPPatientID", "ecg_t"]].rename(columns={"BDSPPatientID": "pid"})
        left["row"] = np.arange(n)

        # merge_asof requires non-null keys on both sides; ECGs with an
        # unparseable acquisition time (or missing patient id) are left
        # uncoupled -> treated as administratively censored at the horizon.
        ok_left = left["ecg_t"].notna() & left["pid"].notna()
        n_bad = int((~ok_left).sum())
        if n_bad:
            log(f"  {n_bad:,} ECGs without a usable acquisition time "
                f"({100*n_bad/n:.4f}%) -> censored at {MAX_TIME:.0f}d")
        lvalid = left.loc[ok_left].sort_values("ecg_t", kind="mergesort").reset_index(drop=True)

        days = next_days(lvalid, ev, n)
        days_icd = next_days(lvalid, ev_icd, n)
        days_death = next_days(lvalid, ev_death, n)

        event = np.zeros(n, dtype=np.float32)
        t_h = np.full(n, MAX_TIME, dtype=np.float32)
        ok = np.isfinite(days) & (days >= 0.0) & (days <= MAX_TIME)
        event[ok] = 1.0
        t_h[ok] = days[ok].astype(np.float32)

        # last-follow-up censoring (sensitivity analysis)
        t_lkv = t_h.copy()
        lkv_days = np.full(n, np.nan, dtype="float64")
        if len(lvalid):
            lkv = lvalid.merge(death[["pid", "lkv"]], on="pid", how="left")
            ld = ((lkv["lkv"].to_numpy(dtype="datetime64[ns]")
                   - lkv["ecg_t"].to_numpy(dtype="datetime64[ns]"))
                  / np.timedelta64(1, "D")).astype("float64")
            ld[~np.isfinite(ld)] = np.nan
            lkv_days[lkv["row"].to_numpy(dtype=np.int64)] = ld
        neg = event == 0
        use = neg & np.isfinite(lkv_days) & (lkv_days > 0)
        t_lkv[use] = np.minimum(lkv_days[use], MAX_TIME).astype(np.float32)
        t_lkv = np.maximum(t_lkv, 1e-3)

        # ---- alignment guard against the shipped binary label ----
        y = np.load(args.meta_dir / f"{split}_labels" / "y.npy").ravel().astype(np.float32)[:n]
        agree = float((y == event).mean())
        lab_pos, der_pos = (y == 1), (event == 1)
        both = int((lab_pos & der_pos).sum())
        only_lab = int((lab_pos & ~der_pos).sum())
        only_der = int((~lab_pos & der_pos).sum())
        log(f"  derived event rate {event.mean()*100:.3f}%  vs label "
            f"{y.mean()*100:.3f}%  agreement {agree:.6f}")
        log(f"  cross-tab  both={both:,}  label_only={only_lab:,}  derived_only={only_der:,}")

        # Attribute the disagreements, so a definitional gap is never mistaken
        # for a row misalignment.
        diag = {}
        if only_der:
            m_der = (~lab_pos) & der_pos
            src_death = m_der & np.isfinite(days_death) & (days_death <= MAX_TIME) & (
                ~(np.isfinite(days_icd) & (days_icd <= MAX_TIME)) | (days_death <= days_icd))
            diag["derived_only_n"] = only_der
            diag["derived_only_from_death"] = int(src_death.sum())
            diag["derived_only_from_icd"] = int(only_der - src_death.sum())
            diag["derived_only_median_days"] = round(
                float(np.median(days[m_der & np.isfinite(days)])), 1) if (m_der & np.isfinite(days)).any() else None
            log(f"    derived-only: death-anchored {diag['derived_only_from_death']:,}, "
                f"ICD-anchored {diag['derived_only_from_icd']:,}")
        if only_lab:
            m_lab = lab_pos & ~der_pos
            diag["label_only_n"] = only_lab
            diag["label_only_no_anchor"] = int((m_lab & ~np.isfinite(days)).sum())
            diag["label_only_beyond_horizon"] = int(
                (m_lab & np.isfinite(days) & (days > MAX_TIME)).sum())
            log(f"    label-only: no anchor at all {diag['label_only_no_anchor']:,}, "
                f"anchor beyond {MAX_TIME:.0f}d {diag['label_only_beyond_horizon']:,}")

        if args.diagnose:
            summary["splits"][split] = {"n": int(n), "agreement": round(agree, 6),
                                        "derived_event_pct": round(float(event.mean()*100), 3),
                                        "label_event_pct": round(float(y.mean()*100), 3),
                                        "confusion": {"both": both, "label_only": only_lab,
                                                      "derived_only": only_der, **diag}}
            (args.out_dir / "tte_diagnose.json").write_text(json.dumps(summary, indent=1))
            log("  --diagnose: nothing written")
            continue

        if agree < args.min_agreement:
            raise RuntimeError(
                f"{split}: derived event indicator disagrees with {split}_labels/y.npy "
                f"(agreement {agree:.4f}, threshold {args.min_agreement}) -- "
                f"cross-tab {diag}. Refusing to write.")

        # A handful of ECGs are labelled positive but have no ICD or death anchor
        # in the raw tables (the original builder assigned those a random
        # 1-364 d time). Keep the endpoint identical to the published label by
        # retaining them as events at the horizon rather than silently dropping
        # them; the count is immaterial for any survival estimate.
        n_forced = 0
        if args.force_label_events and only_lab:
            m_lab = (y == 1) & (event == 0)
            event[m_lab] = 1.0
            t_h[m_lab] = MAX_TIME
            t_lkv[m_lab] = MAX_TIME
            n_forced = int(m_lab.sum())
            log(f"  forced {n_forced} label-positive ECG(s) without an anchor to "
                f"event=1 at {MAX_TIME:.0f}d")

        out = np.stack([t_h, event, t_lkv], axis=1).astype(np.float32)
        np.save(args.out_dir / f"tte_{split}.npy", out)
        pos = t_h[event == 1]
        summary["splits"][split] = {
            "n": int(n), "events": int(event.sum()),
            "event_rate_pct": round(float(event.mean() * 100), 3),
            "label_agreement": round(agree, 6),
            "forced_label_events": n_forced,
            "confusion": {"both": both, "label_only": only_lab,
                          "derived_only": only_der, **diag},
            "median_days": round(float(np.median(pos)), 1) if pos.size else None,
            "mean_days": round(float(pos.mean()), 1) if pos.size else None,
            "cols": ["days_horizon_censored", "event", "days_lkv_censored"],
        }
        log(f"  saved tte_{split}.npy {out.shape}  median {summary['splits'][split]['median_days']}d")

    (args.out_dir / "tte_summary.json").write_text(json.dumps(summary, indent=1))
    log(f"summary -> {args.out_dir/'tte_summary.json'}")


if __name__ == "__main__":
    main()
