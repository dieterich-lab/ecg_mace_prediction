#!/usr/bin/env python3
"""plot_poster_km.py — poster Kaplan-Meier panels with a clean baked-in title.

WHY THIS EXISTS
---------------
`clinical_utility.py` titles its KM figure
    "{cohort} — 365-day MACE-free survival by AI risk tertile"
which is the raw, code-generated string the reviewer objected to. Rather than
re-run that script's full pipeline (it also recomputes the slow paired C-index
bootstraps and would re-read `results_dfs.pkl`), this regenerates only the KM
figure for the requested cohorts, with:

  * a clean figure title:      "Survival Trajectories by Predicted Risk Tier"
  * a factual subtitle:        "<cohort> — n=<N>, <E> events"
  * per-panel titles reduced to just the arm name + the log-rank p

It imports `km_panel` and `classes_for` from `clinical_utility` so the curves,
tertile definition, at-risk table and test statistics are byte-identical to the
existing figures — only the titling changes.

PROVENANCE WARNING
------------------
The panel comes from `outputs/eval6full_<side>/results_dfs.pkl`. That file's
EXTERNAL cohorts are stale (Emory predates the ICD temporal-leak fix; the
Heidelberg entry is the superseded 2,464-ECG cohort; the HEEDB-side DZHK
predates the sex-encoding fix). Only the INTERNAL cohorts are safe to publish
from it, which is why `--pairs` defaults to `mimic:MIMIC heedb:HEEDB`.

Usage
-----
    python plot_poster_km.py                          # MIMIC + HEEDB internal
    python plot_poster_km.py --pairs mimic:MIMIC mimic:DZHK
"""
from __future__ import annotations

import argparse
import pickle
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/prj/acribis/ecg_mace_prediction")
sys.path.insert(0, str(ROOT / "mimic_iv/src/mace_prediction"))

from clinical_utility import classes_for, km_panel            # noqa: E402
from fig_layout import paper_grid, flat_axes, hide_unused      # noqa: E402

TITLE = "Survival Trajectories by Predicted Risk Tier"

DISPLAY = {
    "MIMIC": "MIMIC-IV (internal test set)",
    "HEEDB": "HEEDB (internal test set)",
    "Emory": "Emory (external)",
    "DZHK": "DZHK (external)",
    "Heidelberg": "Heidelberg (external)",
}


def fmt_p(title: str) -> str:
    """Journal-style p-values.

    These log-rank statistics underflow to doubles so small that `%.2e` renders
    them as "0.00e+00", which reads as a bug rather than as overwhelming
    evidence. Anything below 1e-4 is reported as the conventional bound.
    """
    def rep(m: re.Match) -> str:
        v = float(m.group(1))
        return "p < 0.0001" if v < 1e-4 else f"p = {v:.3g}"
    return re.sub(r"p = ([0-9.eE+-]+)", rep, title)


def one(side: str, cohort: str, out_dir: Path) -> dict | None:
    rdf = ROOT / f"outputs/eval6full_{side}/results_dfs.pkl"
    if not rdf.exists():
        print(f"  skip {side}/{cohort}: no {rdf}")
        return None
    R = pickle.load(open(rdf, "rb"))
    if cohort not in R:
        print(f"  skip {side}/{cohort}: not in results_dfs (have {list(R)})")
        return None
    df = R[cohort]
    SIDE = side.upper()

    classes = classes_for(SIDE, cohort)
    if not classes:
        print(f"  skip {side}/{cohort}: no class columns registered")
        return None

    t = df["time_to_event"].to_numpy(float)
    e = df["event"].to_numpy(bool)

    fig, axes = paper_grid(len(classes), panel_w=6.4, panel_h=6.4)
    for ax, (cname, col) in zip(flat_axes(axes), classes.items()):
        # Panel title = the arm alone; km_panel appends the log-rank p.
        km_panel(ax, t, e, df[col].to_numpy(float), cname)
        ax.set_title(fmt_p(ax.get_title()), fontsize=10)
    hide_unused(axes, len(classes))

    fig.suptitle(TITLE, fontsize=16, fontweight="bold", y=0.995)
    fig.text(0.5, 0.945,
             f"{DISPLAY.get(cohort, cohort)} — n={len(df):,}, {int(e.sum()):,} events "
             f"({100 * e.mean():.1f}% 1-year MACE)",
             ha="center", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"poster_km_{side}_{cohort.lower()}.png"
    fig.savefig(png, dpi=300)
    fig.savefig(png.with_suffix(".svg"))   # vector copy for the poster
    plt.close(fig)
    print(f"  {side}/{cohort:<12} n={len(df):>7,}  events={int(e.sum()):>6,}  "
          f"panels={len(classes)}  -> {png.name}")
    return {"side": side, "cohort": cohort, "n": int(len(df)),
            "events": int(e.sum()), "panels": list(classes)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+", default=["mimic:MIMIC", "heedb:HEEDB"],
                    help="side:cohort entries, e.g. mimic:MIMIC")
    ap.add_argument("--out_dir", type=Path, default=ROOT / "outputs/poster_figs")
    args = ap.parse_args()

    print(f"title -> {TITLE!r}")
    rows = []
    for spec in args.pairs:
        side, _, cohort = spec.partition(":")
        r = one(side, cohort, args.out_dir)
        if r:
            rows.append(r)
    print(f"\n{len(rows)} figure(s) -> {args.out_dir}")


if __name__ == "__main__":
    main()
