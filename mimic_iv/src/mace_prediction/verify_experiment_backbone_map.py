"""verify_experiment_backbone_map.py — map the 12 planned experiments onto the
probability columns actually evaluated, and confirm which backbone produced each.

Read-only. Prints:
  A. per-experiment: cohort, arm, source column, backbone provenance
  B. whether the internal-HEEDB fusion head == the external HEEDB-trained head
  C. subgroup keys present anywhere in the metrics
"""
from __future__ import annotations

import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[3]

# ---------------------------------------------------------------------------
# Backbone provenance of every probability column, by context.
#   "M" = MIMIC/G4 backbone+head, "H" = HEEDB-v5 backbone+head
# ---------------------------------------------------------------------------
PROV = {
    "prob_ecg_only":        {("MIMIC", "internal"): "M", ("HEEDB", "internal"): "H",
                             ("*", "external"): "M"},
    "prob_ecg_only_heedb":  {("*", "external"): "H"},
    "prob_tabular31":       {("MIMIC", "internal"): "M"},
    "prob_tabular19":       {("MIMIC", "internal"): "M"},
    "prob_tabular16":       {("MIMIC", "internal"): "M", ("*", "external"): "M"},
    "prob_tabular_heedb16": {("HEEDB", "internal"): "H"},
    "prob_tabular_heedb9":  {("HEEDB", "internal"): "H"},
    "prob_tabular16_heedb": {("*", "external"): "H"},
    "prob_fusion":          {("MIMIC", "internal"): "M", ("HEEDB", "internal"): "H",
                             ("*", "external"): "M"},
    "prob_fusion_heedb":    {("*", "external"): "H"},
    "prob_fusion_777":      {("MIMIC", "internal"): "M", ("HEEDB", "internal"): "H",
                             ("*", "external"): "M"},
    "prob_fusion_777_heedb": {("*", "external"): "H"},
    "prob_fusion_labs":     {("MIMIC", "internal"): "M"},
}


def prov(col: str, side: str, cohort: str) -> str:
    ctx = "internal" if cohort in ("MIMIC", "HEEDB") else "external"
    m = PROV.get(col, {})
    return m.get((side, ctx)) or m.get(("*", ctx)) or "?"


# ---------------------------------------------------------------------------
# A. experiment map
# ---------------------------------------------------------------------------
EXPERIMENTS = [
    (1,  "MIMIC ECG-only + tabular-only (+/- labs)", ["MIMIC"], "MIMIC"),
    (2,  "HEEDB ECG-only + tabular-only",            ["HEEDB"], "HEEDB"),
    (3,  "MIMIC ECG-only -> DZHK/Heidelberg/Emory",  ["DZHK", "Heidelberg", "Emory"], "MIMIC"),
    (4,  "HEEDB ECG-only -> DZHK/Heidelberg/Emory",  ["DZHK", "Heidelberg", "Emory"], "HEEDB"),
    (5,  "Tabular-only -> external (both backbones)", ["DZHK", "Heidelberg", "Emory"], "both"),
    (6,  "Fusion 1 = ECG + demos + 14 ICD (internal)", ["MIMIC", "HEEDB"], "both"),
    (7,  "Fusion 1 -> external (both backbones)",     ["DZHK", "Heidelberg", "Emory"], "both"),
    (8,  "MIMIC Fusion 2 = 784 + labs + missing",     ["MIMIC"], "MIMIC"),
    (9,  "Fusion 1 with 7 ICD (internal)",            ["MIMIC", "HEEDB"], "both"),
    (10, "Fusion 1 (7 ICD) -> external (both)",       ["DZHK", "Heidelberg", "Emory"], "both"),
]

print("=" * 96)
print("A. THE 12 EXPERIMENTS -> COLUMNS ACTUALLY EVALUATED")
print("=" * 96)
tree = {}
for s in ("mimic", "heedb"):
    with open(ROOT / f"outputs/eval6full_{s}/results_dfs.pkl", "rb") as f:
        tree[s] = pickle.load(f)

for num, name, cohorts, side in EXPERIMENTS:
    print(f"\n[{num:>2}] {name}")
    for sd in ("mimic", "heedb"):
        for coh in cohorts:
            if coh not in tree[sd]:
                continue
            df = tree[sd][coh]
            live = [c for c in df.columns
                    if c.startswith("prob_") and not df[c].isna().all()]
            marks = " ".join(f"{c}({prov(c, sd.upper(), coh)})" for c in sorted(live))
            print(f"     {sd:<6} {coh:<11} n={len(df):<7} {marks}")

print("\n" + "=" * 96)
print("B. IS THE INTERNAL-HEEDB FUSION HEAD THE SAME MODEL AS THE EXTERNAL HEEDB ONE?")
print("=" * 96)
try:
    import joblib
    a = joblib.load(ROOT / "outputs/eval6full_heedb/fusion_model_heedb.pkl")
    b = joblib.load(ROOT / "heedb_v5/outputs/fusion_v5_rawnorm_784/lgbm_fusion.pkl")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 784)).astype(np.float32)
    pa, pb = a.predict_proba(X)[:, 1], b.predict_proba(X)[:, 1]
    print(f"  identical predictions on random X: {np.allclose(pa, pb, atol=1e-12)}")
    print(f"  max|pa-pb| = {np.abs(pa - pb).max():.3e}")
    print(f"  identical feature order: "
          f"{list(a.feature_name_) if a.feature_name_ else 'unnamed'} "
          f"vs {list(b.feature_name_) if b.feature_name_ else 'unnamed'}")
except Exception as e:
    print(f"  could not compare: {e}")

print("\n" + "=" * 96)
print("C. SUBGROUP KEYS PRESENT IN THE METRICS")
print("=" * 96)
for s in ("mimic", "heedb"):
    m = json.loads((ROOT / f"outputs/eval6full_{s}/all_metrics.json").read_text())
    sg = m.get("subgroup_fairness", [])
    print(f"  {s}: {len(sg)} rows, subgroup values = {dict(Counter(r['subgroup'] for r in sg))}")
