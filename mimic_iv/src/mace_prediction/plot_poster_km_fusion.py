#!/usr/bin/env python3
"""plot_poster_km_fusion.py — single-panel Fusion-only Kaplan-Meier, poster format.

Matches the layout of the earlier risk-tertile KM figure:
  * ONE panel (not one-per-arm)
  * three risk tertiles from the FUSION model's predicted risk
  * CI shading on every curve
  * a legend carrying the per-tertile n
  * explicit "Survival Probability" / "Time (days)" axis labels

Differences from the older clinical_utility figure, on purpose:
  * only the Fusion arm is drawn
  * no number-at-risk table (the reference figure has none, so the curves get the
    full panel height)
  * the y-axis is zoomed to the data instead of 0-1, so the tertile separation is
    actually visible rather than compressed into the top quarter

Usage
-----
    python plot_poster_km_fusion.py                       # MIMIC + HEEDB internal
    python plot_poster_km_fusion.py --legend "lower right"
"""
from __future__ import annotations

import argparse
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test

ROOT = Path("/prj/acribis/ecg_mace_prediction")
sys.path.insert(0, str(ROOT / "mimic_iv/src/mace_prediction"))

from clinical_utility import classes_for                          # noqa: E402

HORIZON = 365.0
TICKS = [0, 60, 120, 180, 240, 300, 365]
TIER_COLOURS = ["#2E75B6", "#E8A33D", "#B22222"]     # low / medium / high
TIER_NAMES = ["Low Risk", "Medium Risk", "High Risk"]

TITLE = "Survival Trajectories by Predicted Risk Tier"
DISPLAY = {"MIMIC": "MIMIC-IV (internal test set)",
           "HEEDB": "HEEDB (internal test set)"}

# The poster brief asks for the subtitle in the title's own face and weight, so
# both use TITLE_FS/"bold" by default (override with --sub_fs).
TITLE_FS = 16.0


def fmt_p(p: float) -> str:
    return "p < 0.0001" if p < 1e-4 else f"p = {p:.4f}"


def _width_pt(s: str, size: float, weight: str = "bold") -> float:
    """Rendered width of `s` in points, without needing a live renderer."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath
    if not s:
        return 0.0
    tp = TextPath((0, 0), s, size=size, prop=FontProperties(weight=weight))
    return float(tp.get_extents().width)


def fit_subtitle(fig, one_liner: str, line1: str, line2: str, size: float,
                 weight: str = "bold", margin: float = 0.02):
    """Lay a subtitle out inside the canvas. Returns (lines, size).

    The one-line form is preferred. When it is wider than the figure the text is
    split over two lines rather than silently shrunk, so it keeps the title's
    face and weight; the size is only reduced as a last resort, i.e. when even
    the split lines would still overflow.
    """
    usable = fig.get_size_inches()[0] * 72.0 * (1.0 - margin)
    if _width_pt(one_liner, size, weight) <= usable:
        return [one_liner], size
    lines = [line1, line2]
    widest = max(_width_pt(s, size, weight) for s in lines)
    if widest > usable:
        size = size * usable / widest
    return lines, size


def one(side: str, cohort: str, out_dir: Path, legend: str, title: str | None,
        ci_scale: float = 5.0, ci_note: bool = True, svg_step_days: float = 0.0,
        sub_fs: float | None = None):
    rdf = ROOT / f"outputs/eval6full_{side}/results_dfs.pkl"
    if not rdf.exists():
        print(f"  skip {side}/{cohort}: no {rdf}")
        return None
    R = pickle.load(open(rdf, "rb"))
    if cohort not in R:
        print(f"  skip {side}/{cohort}: not in results_dfs")
        return None
    df = R[cohort]
    SIDE = side.upper()

    classes = classes_for(SIDE, cohort)
    if "Fusion" not in classes:
        print(f"  skip {side}/{cohort}: no Fusion column in {list(classes)}")
        return None
    col = classes["Fusion"]

    t = df["time_to_event"].to_numpy(float)
    e = df["event"].to_numpy(bool)
    p = df[col].to_numpy(float)

    # pd.qcut returns an ndarray for ndarray input and a Series for Series input;
    # normalise to ndarray so the masks below work either way.
    q = np.asarray(pd.qcut(p, 3, labels=False, duplicates="drop"))
    bands = sorted(pd.Series(q).dropna().unique())

    fig, ax = plt.subplots(figsize=(9.0, 7.0), dpi=300)
    lows = []
    for i, b in enumerate(bands):
        m = (q == b)
        kmf = KaplanMeierFitter()
        kmf.fit(t[m], e[m], label=f"{TIER_NAMES[i]} (n={int(m.sum()):,})")

        # Wide CI band. The true 95% CI is only a few thousandths of a survival
        # point wide at this n, so it renders as a hairline on a poster. Same
        # construction as survival/plot_km_results.py: keep the midpoint and
        # multiply the HALF-WIDTH by ci_scale (default 5x). The scale is a purely
        # visual device — the underlying interval is unchanged.
        ci = kmf.confidence_interval_
        x = ci.index.values.astype(float)
        lo_raw, hi_raw = ci.iloc[:, 0].values, ci.iloc[:, 1].values
        half_w, mid = (hi_raw - lo_raw) / 2, (lo_raw + hi_raw) / 2
        lo = np.clip(mid - half_w * ci_scale, 0, 1)
        hi = np.clip(mid + half_w * ci_scale, 0, 1)
        surv = np.nan_to_num(kmf.survival_function_.values.ravel(), nan=1.0)

        # Optional SVG slimming. An SVG stores every vertex, and a KM curve over
        # ~100k patients has one step per distinct event time, so the vector file
        # runs to a few MB. Resampling the step function onto a coarser grid cuts
        # that sharply, but it coarsens the treads of the steepest part of the
        # curve, so it is OFF by default: fidelity first, size second.
        if svg_step_days and len(x) == len(surv) and len(x) > 0:
            grid = np.arange(0.0, HORIZON + 1e-9, svg_step_days)
            j = np.clip(np.searchsorted(x, grid, side="right") - 1, 0, len(x) - 1)
            x, surv, lo, hi = grid, surv[j], lo[j], hi[j]

        ax.fill_between(np.repeat(x, 2), np.repeat(lo, 2), np.repeat(hi, 2),
                        step="post", color=TIER_COLOURS[i], alpha=0.28,
                        linewidth=0, zorder=2)
        ax.step(np.repeat(x, 2), np.repeat(surv, 2), where="post",
                color=TIER_COLOURS[i], linewidth=2.5, zorder=4,
                label=f"{TIER_NAMES[i]} (n={int(m.sum()):,})")
        lows.append(float(np.nanmin(lo)))

    lo_g, hi_g = (q == bands[0]), (q == bands[-1])
    lr = logrank_test(t[lo_g], t[hi_g],
                      event_observed_A=e[lo_g], event_observed_B=e[hi_g])

    # Zoom the y-axis to the data (never below 0) so the separation is legible;
    # a 0-1 axis squeezes all three curves into the top quarter.
    ylo = min(lows) if lows else 0.5
    ax.set_ylim(max(0.0, np.floor((ylo - 0.02) * 20) / 20), 1.0)
    ax.set_xlim(0, HORIZON)
    ax.set_xticks(TICKS)
    ax.set_xlabel("Time (days)", fontsize=14, fontweight="bold")
    ax.set_ylabel("Survival Probability", fontsize=14, fontweight="bold")
    ax.tick_params(labelsize=12)
    ax.grid(alpha=0.30)
    ax.legend(loc=legend, fontsize=12, frameon=True, framealpha=0.95)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # An unlabelled 5x-widened band reads as if the interval were that wide, so
    # state it on the figure unless explicitly suppressed.
    if ci_note and ci_scale != 1.0:
        ax.text(0.995, 0.015,
                f"Shaded bands = {ci_scale:g}× the 95% CI (widened for visibility)",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=8.5, style="italic", color="#666666")

    # --- title block -------------------------------------------------------
    # The subtitle carries the same face and weight as the title, so it is
    # measured against the canvas and allowed to wrap onto a second line rather
    # than run off the right-hand edge.
    fh = fig.get_size_inches()[1]
    head = f"{DISPLAY.get(cohort, cohort)} — Fusion (ECG + Tabular)"
    stats = (f"n={len(df):,}, {int(e.sum()):,} events   "
             f"T1 vs T3 log-rank {fmt_p(lr.p_value)}")
    sub_lines, sub_size = fit_subtitle(fig, f"{head}   {stats}", head, stats,
                                       TITLE_FS if sub_fs is None else sub_fs)
    lh = sub_size / 72.0 / fh              # height of one subtitle line

    if title:
        fig.suptitle(title, fontsize=TITLE_FS, fontweight="bold", y=0.975)
        top = 0.975 - TITLE_FS / 72.0 / fh - 0.010
    else:
        top = 0.975
    for k, ln in enumerate(sub_lines):
        fig.text(0.5, top - k * lh * 1.15, ln, ha="center", va="top",
                 fontsize=sub_size, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1,
                           top - (len(sub_lines) - 1) * lh * 1.15 - lh - 0.012))

    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"poster_km_fusion_{side}_{cohort.lower()}.png"
    fig.savefig(png, dpi=300)
    fig.savefig(png.with_suffix(".svg"))   # vector copy for the poster
    plt.close(fig)

    sizes = {TIER_NAMES[i]: int((q == b).sum()) for i, b in enumerate(bands)}
    evs = {TIER_NAMES[i]: int(e[(q == b)].sum()) for i, b in enumerate(bands)}
    print(f"  {side}/{cohort:<8} n={len(df):>7,}  events={int(e.sum()):>6,}  "
          f"logrank T1vT3={fmt_p(lr.p_value)}")
    for k in sizes:
        print(f"      {k:<14} n={sizes[k]:>7,}  events={evs[k]:>6,}")
    print(f"      -> {png.name}   ylim=({ax.get_ylim()[0]:.3f}, 1.000)")
    return {"side": side, "cohort": cohort, "n": int(len(df)),
            "events": int(e.sum()), "tertile_n": sizes, "tertile_events": evs,
            "logrank_t1_vs_t3_p": float(lr.p_value)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+", default=["mimic:MIMIC", "heedb:HEEDB"])
    ap.add_argument("--out_dir", type=Path, default=ROOT / "outputs/poster_figs")
    ap.add_argument("--legend", default="lower left",
                    help="matplotlib legend loc; e.g. 'lower left', 'lower right'")
    ap.add_argument("--ci_scale", type=float, default=5.0,
                    help="multiply the CI half-width by this for visibility "
                         "(1.0 = true 95%% CI). Matches plot_km_results.py's 5x.")
    ap.add_argument("--no_ci_note", action="store_true",
                    help="omit the footnote stating the bands are exaggerated")
    ap.add_argument("--no_title", action="store_true",
                    help="omit the figure title (for a PowerPoint text box instead)")
    ap.add_argument("--svg_step_days", type=float, default=0.0,
                    help="0 (default) keeps exact event-time resolution in the SVG. "
                         "Set to e.g. 1.0 to resample the step curves onto a daily "
                         "grid, cutting the SVG from ~2-4 MB to ~0.3 MB at the cost "
                         "of slightly coarser treads in the steepest part of a curve.")
    ap.add_argument("--sub_fs", type=float, default=None,
                    help="subtitle point size. Default = the title's own size "
                         "(16) in bold, matching its face and weight. The subtitle "
                         "wraps onto a second line if one line would overflow; "
                         "lower this to force it back onto a single line.")
    args = ap.parse_args()

    for spec in args.pairs:
        side, _, cohort = spec.partition(":")
        one(side, cohort, args.out_dir, args.legend,
            None if args.no_title else TITLE,
            ci_scale=args.ci_scale, ci_note=not args.no_ci_note,
            svg_step_days=args.svg_step_days, sub_fs=args.sub_fs)
    print(f"\n-> {args.out_dir}")


if __name__ == "__main__":
    main()
