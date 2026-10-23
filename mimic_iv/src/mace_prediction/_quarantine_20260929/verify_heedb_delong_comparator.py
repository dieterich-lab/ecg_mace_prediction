"""verify_heedb_delong_comparator.py — audit the DeLong comparator on the HEEDB side.

Question: `binary_evaluation.py` Task 2 runs, for every cohort,

    delong_test(y, df["prob_ecg_only"], df[fusion_col])

`prob_ecg_only` is a FIXED column name, but on the external cohorts it holds the
MIMIC-trained backbone. On the HEEDB side, `FUSION_COLS` also contains the
HEEDB-trained fusion arms (`prob_fusion_heedb`, `prob_fusion_777_heedb`). So those
rows appear to compare an HEEDB-trained fusion model against a MIMIC-trained
ECG-only baseline.

This script recomputes every stored DeLong row against BOTH candidate comparators
and reports, per row, which one the stored value actually matches.

Read-only. Writes nothing.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from arm_registry import FUSION_COLS, MODEL_BY_COL, resolve_label  # noqa: E402
from binary_evaluation import delong_test, paired_cindex_test, _get_surv  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]

CANDIDATES = ["prob_ecg_only", "prob_ecg_only_heedb"]


def load_side(side: str):
    rdir = ROOT / "outputs" / f"eval6full_{side.lower()}"
    with open(rdir / "results_dfs.pkl", "rb") as f:
        results = pickle.load(f)
    import json
    metrics = json.loads((rdir / "all_metrics.json").read_text())
    return results, metrics


def audit(side: str) -> bool:
    results, metrics = load_side(side)
    stored_delong = {(r["cohort"], r["model"]): r for r in metrics.get("delong", [])}
    stored_pcidx = {(r["cohort"], r["model"]): r for r in metrics.get("paired_cindex", [])}

    print("=" * 100)
    print(f"SIDE = {side}")
    print("=" * 100)

    # Which comparator columns actually exist?
    for cohort, df in results.items():
        have = [c for c in CANDIDATES if c in df.columns and not df[c].isna().all()]
        n = len(df)
        print(f"  cohort {cohort:<12} n={n:<7} comparators present: {have}")
    print()

    inconsistent = 0
    for cohort, df in results.items():
        if "prob_fusion" not in df.columns or df["prob_fusion"].isna().all():
            continue
        y = df["y_true"].values
        for model, col in FUSION_COLS:
            if col not in df.columns or df[col].isna().all():
                continue
            stored = stored_delong.get((cohort, model))
            print(f"--- {cohort} / {model}  (col={col})")
            if stored is None:
                print("      no stored DeLong row")
            for comp in CANDIDATES:
                if comp not in df.columns or df[comp].isna().all():
                    print(f"      vs {comp:<20} : column absent")
                    continue
                a1, a2, p = delong_test(y, df[comp].values, df[col].values)
                tag = ""
                if stored is not None:
                    if abs(a1 - stored["auroc_ecg"]) < 5e-5 and abs(a2 - stored["auroc_fusion"]) < 5e-5:
                        tag = "   <== MATCHES STORED"
                print(f"      vs {comp:<20} : ECG-role AUROC {a1:.4f}  "
                      f"fusion AUROC {a2:.4f}  p={p:.3e}{tag}")
            if stored is not None:
                print(f"      STORED              : ECG-role AUROC {stored['auroc_ecg']:.4f}  "
                      f"fusion AUROC {stored['auroc_fusion']:.4f}  p={stored['p_value']:.3e}")

            # Is the fusion arm HEEDB-trained while the comparator is MIMIC-trained?
            heedb_trained_fusion = col.endswith("_heedb")
            comp_is_mimic_ecg = "prob_ecg_only_heedb" in df.columns  # externals have both
            if heedb_trained_fusion and comp_is_mimic_ecg:
                inconsistent += 1
                print("      >>> MIS-PAIRED: HEEDB-trained fusion vs MIMIC-trained ECG comparator")
            print()

    # Paired C-index has the same hardcoded comparator.
    print("=" * 100)
    print("Paired-C-index comparator check (Task 2b, same hardcoded prob_ecg_only)")
    print("=" * 100)
    for cohort, df in results.items():
        if "prob_fusion" not in df.columns or df["prob_fusion"].isna().all():
            continue
        t, e = _get_surv(df)
        if t is None:
            continue
        for model, col in FUSION_COLS:
            if col not in df.columns or df[col].isna().all():
                continue
            stored = stored_pcidx.get((cohort, model))
            out = []
            for comp in CANDIDATES:
                if comp not in df.columns or df[comp].isna().all():
                    continue
                dm, lo, hi, p = paired_cindex_test(t, e, df[comp].to_numpy(float),
                                                   df[col].to_numpy(float))
                mark = ""
                if stored is not None and abs(dm - stored["diff_cindex"]) < 5e-5:
                    mark = " <== STORED"
                out.append(f"{comp}: dC={dm:+.4f} p={p:.3e}{mark}")
            print(f"  {cohort:<12} {model:<24} " + " | ".join(out))
    print()
    return inconsistent > 0


if __name__ == "__main__":
    for s in ("MIMIC", "HEEDB"):
        broken = audit(s)
        print(f"\n### {s}: {'MIS-PAIRING PRESENT' if broken else 'no mis-pairing detected'}\n")
