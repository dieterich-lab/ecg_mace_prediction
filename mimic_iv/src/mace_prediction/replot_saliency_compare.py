#!/usr/bin/env python3
"""replot_saliency_compare.py — re-styled poster case-vs-control saliency figure.

WHY THIS EXISTS
---------------
Three defects in `saliency_compare_poster_<cohort>.png`:

1. **Wrong leads.** The three rows were the top-3 by mean |Δp| over the *two
   example patients* (MIMIC: V3, V6, V5). That ranked MIMIC's V6 — which is
   **12th of 12** by population effect — and V3 (7th) among the "top" leads.
   Single-case occlusion is ~10x smaller than the population mean (0.0005 vs
   0.009), so ranking leads from one or two patients is noise. The rows are now
   the population top-3, read from occlusion_summary_<cohort>.json.

       MIMIC  V2 (+0.00872), V1 (+0.00605), II  (-0.00569)
       HEEDB  II (-0.00849), aVR (-0.00543), V6 (+0.00443)

2. **Overlapping labels.** The big lead labels sat on top of the `mV` axis label.
   They are now pushed clear of it.

3. **Thin trace.** The ECG was drawn at lw=0.85, which is right for a 12-lead
   contact sheet but too faint once the panel is scaled up. Now thicker.

WHY IT NEEDS NO GPU
-------------------
`ecg_saliency_overlay.py` writes attention, occlusion, probabilities and case
indices to the npz, but not the waveforms — so re-styling the figure used to
require re-running the model. The two example waveforms are instead re-read
directly from the archived test manifest here, which is a plain `np.load` per
sample and runs in seconds on the login node.

Output
------
    outputs/ecg_saliency_poster/saliency_compare_poster_bold_<cohort>.png

Usage
-----
    python replot_saliency_compare.py                       # both cohorts
    python replot_saliency_compare.py --cohorts mimic --ecg_lw 1.6
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/prj/acribis/ecg_mace_prediction")
sys.path.insert(0, str(ROOT / "fairseq-signals"))
sys.path.insert(0, str(ROOT / "mimic_iv/src/mace_prediction"))

from ecg_saliency_overlay import draw_panel, panel_layout, LEAD_NAMES  # noqa: E402
from integrated_gradients_ecg import load_manifest, load_waveforms     # noqa: E402

N_POOL = 1500
SEED = 42

# archived source trees + the checkpoint-trained pooling order they came from
SOURCES = {
    "mimic": ROOT / "archives/allcause_horizon_365d_data.sqsh",
    "heedb": ROOT / "archives/heedb_fairseq_raw5s.sqsh",
}
NPZ = {
    "mimic": ROOT / "outputs/ecg_saliency_poster/ecg_saliency_mimic.npz",
    "heedb": ROOT / "outputs/ecg_saliency_poster/ecg_saliency_heedb.npz",
}
DISPLAY = {"mimic": "MIMIC-IV", "heedb": "HEEDB"}


@contextmanager
def mounted(sqsh: Path):
    mp = Path(tempfile.mkdtemp(prefix="sqsh_"))
    subprocess.run(["squashfuse", str(sqsh), str(mp)], check=True)
    try:
        yield mp
    finally:
        subprocess.run(["fusermount", "-u", str(mp)], check=False)
        shutil.rmtree(mp, ignore_errors=True)


def pool_paths(mount: Path, work: Path) -> list:
    """Rebuild the exact 1,500-sample pool the saliency run used.

    The archived `test.tsv` header is the ABSOLUTE pre-archive manifest path, and
    the loader joins each relative row onto it, so the header has to be rewritten
    to the mount first. The subsample is seeded (42) and identical to the one in
    ecg_saliency_overlay.main, which is what makes case_idx valid here.
    """
    tsv = mount / "test.tsv"
    rows = tsv.read_text().splitlines()
    fixed = work / "test.tsv"
    fixed.write_text("\n".join([str(mount / "test_manifest")] + rows[1:]) + "\n")
    all_paths = load_manifest(work, "test", 0)
    if len(all_paths) > N_POOL:
        keep = np.sort(np.random.default_rng(SEED).choice(
            len(all_paths), N_POOL, replace=False))
    else:
        keep = np.arange(len(all_paths))
    return [all_paths[i] for i in keep]


def population_top_leads(cohort: str, k: int = 3) -> list:
    """Top-k leads by |mean Δp| over the 200-patient occlusion study."""
    p = ROOT / f"outputs/occlusion_saliency/occlusion_summary_{cohort}.json"
    imp = json.loads(p.read_text())["lead_importance_mean"]
    return sorted(imp, key=lambda l: -abs(imp[l]))[:k]


def figure(cohort, x_mv, occ, attn, probs, leads, out_path,
           ecg_lw=1.4, lead_x=None, panel_h=3.2, width=12.5, header_h=1.6):
    """3 rows (leads) x 2 cols (high-risk | low-risk), poster-tuned typography.

    Geometry is entirely driven by `width` and `panel_h`:
        figsize = (width, panel_h * n_leads + header_h)
    so raising `width` and lowering `panel_h` gives a wide, short band — the shape
    that reads best across a room. `lead_x` defaults to a value that keeps the
    gap between the big lead label and the axes visually constant as the figure
    widens (it is an axes-fraction offset, so a fixed value would drift apart).
    """
    n = len(leads)
    if lead_x is None:
        lead_x = -0.30 * (12.5 / width)
    idx = [LEAD_NAMES.index(l) for l in leads]
    fig, axes = plt.subplots(n, 2, figsize=(width, panel_h * n + header_h),
                             sharex=True)
    t_end = 5.0
    t = np.linspace(0, t_end, x_mv.shape[2])
    ylo, yhi, occ_band = panel_layout([x_mv[0, c] for c in idx]
                                      + [x_mv[1, c] for c in idx])
    wmax = float(np.abs(occ).max())
    for k, c in enumerate(idx):
        for r in range(2):
            ax = axes[k, r]
            draw_panel(ax, t, x_mv[r, c], attn[r], occ[r][c], t_end, wmax,
                       ylo, yhi, occ_band, lw=ecg_lw)
            ax.grid(alpha=0.25, axis="x")
            ax.tick_params(labelsize=11)
            if r == 0:
                ax.set_ylabel("mV", fontsize=13)
            if k == n - 1:
                ax.set_xlabel("seconds", fontsize=13)
        # Big lead label clear of the mV label (was overlapping it before).
        axes[k, 0].text(lead_x, 0.5, LEAD_NAMES[c], transform=axes[k, 0].transAxes,
                        ha="center", va="center", fontsize=30, fontweight="bold",
                        color="#111111", clip_on=False)

    fig.tight_layout(rect=(0, 0, 1, 0.90))
    # Place the headers from the ACTUAL column centres after layout, so they stay
    # centred over their columns at any width/aspect (fixed figure fractions drift).
    def _cx(ax):
        p = ax.get_position()
        return (p.x0 + p.x1) / 2
    fig.text(_cx(axes[0, 0]), 0.965,
             f"High-Risk Case\n({100 * probs[0]:.1f}% Predicted Risk)",
             ha="center", va="center", fontsize=14, fontweight="bold",
             color="#a11610", linespacing=1.35)
    fig.text(_cx(axes[0, 1]), 0.965,
             f"Low-Risk Case\n({100 * probs[1]:.1f}% Predicted Risk)",
             ha="center", va="center", fontsize=14, fontweight="bold",
             color="#1f5fa9", linespacing=1.35)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".svg"), bbox_inches="tight")  # vector copy
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohorts", nargs="+", default=["mimic", "heedb"])
    ap.add_argument("--leads", nargs="+", default=None,
                    help="override; default = population top-3 by |mean dP|")
    ap.add_argument("--ecg_lw", type=float, default=1.4)
    ap.add_argument("--width", type=float, default=12.5,
                    help="figure width in inches (raise for a wider panel)")
    ap.add_argument("--panel_h", type=float, default=3.2,
                    help="height of ONE lead row in inches (lower = shorter)")
    ap.add_argument("--header_h", type=float, default=1.6,
                    help="extra height reserved for the two column headers")
    ap.add_argument("--lead_x", type=float, default=None,
                    help="axes-fraction x of the big lead label; default scales "
                         "with --width so the gap stays visually constant")
    ap.add_argument("--out_dir", type=Path,
                    default=ROOT / "outputs/ecg_saliency_poster")
    ap.add_argument("--suffix", default="_bold")
    args = ap.parse_args()

    for cohort in args.cohorts:
        z = np.load(NPZ[cohort], allow_pickle=True)
        occ, attn, probs = z["occlusion"], z["attention_rollout"], z["probs"]
        case = [int(i) for i in z["case_idx"]]
        leads = args.leads or population_top_leads(cohort)
        print(f"\n### {cohort}  case_idx={case}  probs={np.round(probs, 4)}")
        print(f"  leads (population top-3 by |mean dP|): {leads}")

        with mounted(SOURCES[cohort]) as mp, tempfile.TemporaryDirectory() as wd:
            paths = pool_paths(mp, Path(wd))
            print(f"  pool={len(paths):,}; loading waveforms for idx {case} ...")
            X = load_waveforms([paths[i] for i in case])   # (2, 12, 2500)

        out = args.out_dir / f"saliency_compare_poster{args.suffix}_{cohort}.png"
        args.out_dir.mkdir(parents=True, exist_ok=True)
        figure(cohort, X, occ, attn, probs, leads, out,
               ecg_lw=args.ecg_lw, lead_x=args.lead_x,
               panel_h=args.panel_h, width=args.width, header_h=args.header_h)
        print(f"  -> {out}  ({args.width}in wide, {args.panel_h}in per lead row)")


if __name__ == "__main__":
    main()
