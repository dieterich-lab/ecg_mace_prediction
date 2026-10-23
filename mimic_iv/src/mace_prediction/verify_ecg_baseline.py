#!/usr/bin/env python3
"""verify_ecg_baseline.py — assert ONE ECG baseline is used everywhere.

The paper's Phase 1 establishes a single ECG-FM baseline. That baseline must be
the *same model* in every reported experiment, otherwise the same cohort gets two
different AUROCs depending on which script produced it.

Model-of-record (MOR):
    checkpoints/mimic_grid_365_allcause_regv2_simple/
        grid365_regv2_lr1em05_do0p2_fr500_nopw_gpu4/checkpoint_best.pt
    embeddings: data/mimic_gpu4_embeddings
    official numbers: outputs/final_eval_365d_ogb_nopw_gpu4/summary_table.txt

Known failure modes this script detects
  1. EXTERNAL SWAP  — eval6_heedb loading the HEEDB-fine-tuned backbone for the
     external cohorts instead of the MOR (gave Heidelberg 0.6202 vs 0.7126).
  2. BACKBONE DRIFT — a model family trained on a different embedding set
     (e.g. v3 read .../embeddings_ogb, an older fine-tune: r = 0.9808 vs MOR).
  3. MISSING BASELINE — a reported experiment section that omits ECG-only while
     reporting a fusion model.

Outputs outputs/ecg_baseline_audit.json and a printed PASS/FAIL table.
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

ROOT = Path("/prj/acribis/ecg_mace_prediction")

MOR_CHECKPOINT = ("checkpoints/mimic_grid_365_allcause_regv2_simple/"
                  "grid365_regv2_lr1em05_do0p2_fr500_nopw_gpu4/checkpoint_best.pt")
MOR_EMBEDDINGS = "data/mimic_gpu4_embeddings"
OFFICIAL_SUMMARY = "outputs/final_eval_365d_ogb_nopw_gpu4/summary_table.txt"

# Official MOR AUROCs.
# Internal cohorts: outputs/final_eval_365d_ogb_nopw_gpu4/summary_table.txt (MIMIC)
#                   + HEEDB v5 rawnorm internal run.
# External cohorts: MUST come from the MOR (eval_*_gpu4) on BOTH evaluation sides.
EXPECTED_ECG_ONLY = {
    "MIMIC": 0.7902,
    "HEEDB": 0.8404,
    "DZHK": 0.7088,
    "Heidelberg": 0.7126,
    "Emory": 0.7745,
}
INTERNAL_COHORTS = ["MIMIC", "HEEDB"]
TOL = 0.0025  # 2.5e-3 — allows for point-estimate rounding only

# Metrics sections that are lists of {model, ...} rows. `calibration` is
# deliberately fusion-focused for the internal cohorts (baseline calibration is
# covered by Task 9's 365-day curve), so it is checked for "not fusion-only"
# only where an ECG comparator is expected.
SECTIONS = ["bootstrap_ci", "delong", "confusion_matrices",
            "time_dependent_auroc", "calibration_365d", "subgroup_fairness"]
# Sections that legitimately report the fusion model only (informational).
FUSION_ONLY_OK = ["calibration"]

# Scripts that must not reference a non-MOR embedding set.
SCRIPT_DIR = "slurm_scripts/mace_prediction"
STALE_EMBED_MARKERS = ["embeddings_ogb"]


def _rows(payload):
    """Flatten a metrics section into a list of dicts."""
    out = []
    def walk(x):
        if isinstance(x, dict):
            if "model" in x or "cohort" in x:
                out.append(x)
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(payload)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_json", type=Path,
                    default=ROOT / "outputs/ecg_baseline_audit.json")
    args = ap.parse_args()

    report: dict = {
        "model_of_record": {"checkpoint": MOR_CHECKPOINT,
                            "embeddings": MOR_EMBEDDINGS,
                            "official_summary": OFFICIAL_SUMMARY},
        "checks": [],
    }

    def check(name, ok, detail):
        report["checks"].append({"check": name, "pass": bool(ok), "detail": detail})
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    print("=" * 78)
    print("ECG BASELINE CONSISTENCY AUDIT")
    print("=" * 78)

    # ---------- 1. coverage of ECG-only in every metrics section ----------
    print("\n--- 1. ECG-only present in every reported section ---")
    for side in ["mimic", "heedb"]:
        p = ROOT / f"outputs/eval6_{side}/all_metrics.json"
        if not p.exists():
            check(f"{side}: all_metrics.json", False, f"missing {p}")
            continue
        m = json.load(open(p))
        for sec in SECTIONS + FUSION_ONLY_OK:
            if sec not in m:
                continue
            rows = _rows(m[sec])
            models = {r.get("model") for r in rows if r.get("model")}
            if not models:
                continue
            has_fusion = any("FUSION" in str(x).upper() for x in models)
            if sec in FUSION_ONLY_OK:
                continue  # fusion-focused by design
            if sec == "delong":
                # DeLong rows compare Fusion against the ECG comparator, which is
                # carried in the `auroc_ecg` field rather than as its own model row.
                has_ecg = all("auroc_ecg" in r for r in rows if "FUSION" in str(r.get("model", "")).upper())
            else:
                has_ecg = any("ECG" in str(x).upper() for x in models)
            check(f"{side}.{sec}", has_ecg or not has_fusion,
                  f"models={sorted(models)}" + ("" if has_ecg else " — no ECG comparator"))

    # ---------- 2. internal ECG-only equals the MOR numbers ----------
    print("\n--- 2. internal ECG-only == MOR official numbers ---")
    bc = {}
    for side in ["mimic", "heedb"]:
        p = ROOT / f"outputs/eval6_{side}/all_metrics.json"
        if not p.exists():
            continue
        m = json.load(open(p))
        for r in m.get("bootstrap_ci", []):
            if "ECG" not in str(r.get("model", "")).upper():
                continue
            bc.setdefault(r["cohort"], {})[side] = r
    for cohort in INTERNAL_COHORTS:
        expect = EXPECTED_ECG_ONLY[cohort]
        for side, r0 in bc.get(cohort, {}).items():
            if "ECG" not in str(r0.get("model", "")).upper():
                continue
            got = float(r0["auroc"])
            check(f"{side}: {cohort} ECG-only (internal)", abs(got - expect) <= TOL,
                  f"got {got:.4f}, expected {expect:.4f} (tol {TOL})")
    # External cohorts: both sides must equal the MOR value.
    for cohort in [c for c in EXPECTED_ECG_ONLY if c not in INTERNAL_COHORTS]:
        expect = EXPECTED_ECG_ONLY[cohort]
        for side, r0 in bc.get(cohort, {}).items():
            if "ECG" not in str(r0.get("model", "")).upper():
                continue
            got = float(r0["auroc"])
            check(f"{side}: {cohort} ECG-only (external, MOR)",
                  abs(got - expect) <= TOL,
                  f"got {got:.4f}, expected {expect:.4f} (tol {TOL})")

    # ---------- 3. external blocks must be backbone-independent ----------
    # External validation does not depend on which internal cohort is being
    # reported, so both eval sides must read the same external artifacts.
    print("\n--- 3. external ECG-only is backbone-independent (same artifacts both sides) ---")
    dfs = {}
    for side in ["mimic", "heedb"]:
        p = ROOT / f"outputs/eval6_{side}/results_dfs.pkl"
        if p.exists():
            with open(p, "rb") as f:
                dfs[side] = pickle.load(f)
    if len(dfs) == 2:
        for cohort in ["DZHK", "Heidelberg", "Emory"]:
            a, b = dfs["mimic"].get(cohort), dfs["heedb"].get(cohort)
            if a is None or b is None or len(a) != len(b):
                continue
            same = np.allclose(a["prob_ecg_only"].values, b["prob_ecg_only"].values,
                               atol=1e-6)
            detail = "identical" if same else (
                f"MISMATCH: MIMIC-side vs HEEDB-side differ "
                f"(mean|Δ|={np.abs(a['prob_ecg_only'].values - b['prob_ecg_only'].values).mean():.4f}) "
                f"— a different backbone was used for one side")
            check(f"external {cohort} ECG-only across sides", same, detail)
        # Both backbones must be present and labelled (not silently unified).
        for cohort in ["DZHK", "Heidelberg", "Emory"]:
            b = dfs["mimic"].get(cohort)
            if b is None:
                continue
            has_sens = "prob_ecg_only_heedb" in b.columns
            check(f"external {cohort} HEEDB-trained sensitivity column kept", has_sens,
                  "present (labelled)" if has_sens else "MISSING — the HEEDB-trained "
                  "zero-shot model was dropped instead of labelled")
    else:
        check("both sides' results_dfs.pkl readable", False,
              f"found {sorted(dfs)}")

    # ---------- 4. external cohorts carry fusion predictions (for subgroups) ----------
    print("\n--- 4. external cohorts have BOTH ECG-only and Fusion columns ---")
    for side, R in dfs.items():
        for cohort in ["DZHK", "Heidelberg", "Emory"]:
            df = R.get(cohort)
            if df is None:
                continue
            has_f = "prob_fusion" in df and not df["prob_fusion"].isna().all()
            check(f"{side}: {cohort} fusion column", has_f,
                  "present" if has_f else "MISSING — external fusion will not appear in subgroup/survival")

    # ---------- 5. backbone drift: no active script may use a non-MOR embedding set ----------
    print("\n--- 5. backbone drift: active v3/ECG scripts must use the MOR embeddings ---")
    sdir = ROOT / SCRIPT_DIR
    stale = []
    for sh in sorted(sdir.glob("*.sh")):
        for line in sh.read_text().splitlines():
            s = line.strip()
            if not s.startswith("EMBEDDINGS_DIR="):
                continue
            if any(mk in s for mk in STALE_EMBED_MARKERS):
                stale.append(f"{sh.name}: {s}")
    check("no script sets EMBEDDINGS_DIR to a stale backbone", not stale,
          "clean" if not stale else "; ".join(stale))
    mor_rerun = ROOT / "outputs/xgb_multimodal_365d_fusion_v3_mor/results.json"
    check("Phase-2 fusion re-run on MOR exists", mor_rerun.exists(),
          str(mor_rerun) if mor_rerun.exists() else "missing — run run_xgb_fusion_v3_mor.sh")
    # Historical detector (informational): the two embedding sets must differ.
    A = ROOT / MOR_EMBEDDINGS / "embeddings.npy"
    B = ROOT / ("data/mimic_mace_prepared_allcause/h365/"
                "allcause_horizon_run_20260330_164524/embeddings_ogb/embeddings.npy")
    if A.exists() and B.exists():
        ea, eb = np.load(A, mmap_mode="r"), np.load(B, mmap_mode="r")
        n = min(len(ea), len(eb))
        idx = np.arange(0, n, max(n // 4000, 1))
        ta = np.asarray(ea[idx], dtype=np.float64).ravel()
        tb = np.asarray(eb[idx], dtype=np.float64).ravel()
        r = float(np.corrcoef(ta, tb)[0, 1])
        report["embedding_correlation"] = r
        print(f"  [INFO] derived outputs from the two embedding sets differ (r={r:.6f}); "
              f"the superseded v3 outputs are kept only for reference")

    # ---------- summary ----------
    n_fail = sum(1 for c in report["checks"] if not c["pass"])
    report["n_checks"] = len(report["checks"])
    report["n_failed"] = n_fail
    report["verdict"] = "PASS" if n_fail == 0 else f"FAIL ({n_fail} issues)"
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(report, f, indent=2, default=float)

    print("\n" + "=" * 78)
    print(f"VERDICT: {report['verdict']}  ({len(report['checks']) - n_fail}/"
          f"{len(report['checks'])} checks passed)")
    print(f"Written -> {args.out_json}")
    print("=" * 78)


if __name__ == "__main__":
    main()
