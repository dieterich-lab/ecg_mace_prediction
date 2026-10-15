#!/usr/bin/env python3
"""analyze_occlusion_significance.py — per-lead significance for the occlusion saliency.

The occlusion summary JSON records mean importance per lead, but the manuscript
needs to know WHICH leads are individually distinguishable from zero. This script
runs a one-sample t-test against 0 for each lead (per patient, n=200) and writes a
tidy table.

READS  outputs/occlusion_saliency/occlusion_{mimic,heedb}.npz
WRITES outputs/occlusion_saliency/lead_significance.{csv,json}

Sign convention: dP = p(x) - p(x with the lead occluded).
    dP > 0  -> the lead SUPPORTS the prediction (removing it lowers risk)
    dP < 0  -> the lead acts AGAINST the prediction (removing it raises risk)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/prj/acribis/ecg_mace_prediction")
OUT = ROOT / "outputs/occlusion_saliency"
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF",
         "V1", "V2", "V3", "V4", "V5", "V6"]


def main() -> None:
    rows = []
    for cohort in ["mimic", "heedb"]:
        f = OUT / f"occlusion_{cohort}.npz"
        if not f.exists():
            print(f"  SKIP {cohort}: {f} missing")
            continue
        li = np.load(f)["lead_imp"]                       # (N, 12)
        n = li.shape[0]
        for i, lead in enumerate(LEADS):
            v = li[:, i]
            m = float(v.mean())
            se = float(v.std(ddof=1) / np.sqrt(n))
            t, p = stats.ttest_1samp(v, 0.0)
            rows.append({
                "cohort": cohort, "lead": lead, "n": n,
                "mean_dp": round(m, 6),
                "ci95_lo": round(m - 1.96 * se, 6),
                "ci95_hi": round(m + 1.96 * se, 6),
                "t": round(float(t), 3), "p_value": float(p),
                "significant_p05": bool(p < 0.05),
                "direction": "supports" if m > 0 else "opposes",
            })
    df = pd.DataFrame(rows).sort_values(["cohort", "mean_dp"],
                                       ascending=[True, False])
    df.to_csv(OUT / "lead_significance.csv", index=False)

    summary = {}
    print(f"{'cohort':<8} {'lead':<6} {'dP':>10} {'95% CI':>22} {'p':>11}  dir")
    for _, r in df.iterrows():
        print(f"{r['cohort']:<8} {r['lead']:<6} {r['mean_dp']:>+10.5f} "
              f"[{r['ci95_lo']:+.5f},{r['ci95_hi']:+.5f}] {r['p_value']:>11.3e}  "
              f"{r['direction']}")
    for cohort, g in df.groupby("cohort"):
        sig = g[g["significant_p05"]]
        summary[cohort] = {
            "n_patients": int(g["n"].iloc[0]),
            "n_significant": int(len(sig)),
            "supports": sig[sig["mean_dp"] > 0]["lead"].tolist(),
            "opposes": sig[sig["mean_dp"] < 0]["lead"].tolist(),
            "top_supports": g[g["mean_dp"] > 0]["lead"].head(3).tolist(),
        }
        print(f"\n  {cohort}: {len(sig)}/12 significant | "
              f"supports {summary[cohort]['supports']} | "
              f"opposes {summary[cohort]['opposes']}")
    (OUT / "lead_significance.json").write_text(json.dumps(summary, indent=2))
    print(f"\n-> {OUT / 'lead_significance.csv'}")


if __name__ == "__main__":
    main()
