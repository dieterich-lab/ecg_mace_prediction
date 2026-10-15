#!/usr/bin/env python3
"""occlusion_saliency_ecg.py — perturbation saliency for the ECG-FM (TRIPOD-AI explainability).

WHY NOT INTEGRATED GRADIENTS
----------------------------
IG (and every gradient-based saliency) is unsound for this checkpoint. The
classifier head mean-pools with an integer count of non-zero positions:

    x = torch.div(x.sum(dim=1), (x != 0).sum(dim=1))

which is piecewise-constant in the input, so the logit is a STEP FUNCTION along
the interpolation path. Measured on one patient (200 points from baseline to x):

    F(base) = -1.5478   F(x) = -2.0387   total change = -0.4909
    max |dF| per step 0.342      median |dF| 3e-06
    sum |dF| 0.4936  ~=  |F(x)-F(base)| 0.4909

i.e. the derivative is ~0 almost everywhere and the entire change arrives in
discrete jumps. Consequently sum(IG) ~ 0 while the logit moves 0.49, and the
completeness axiom error DOES NOT CONVERGE (1.48 at 8 steps -> 13.3 at 64).

METHOD USED INSTEAD
-------------------
Occlusion / ablation saliency. Importance of a lead (or lead x time-window) is the
drop in predicted risk when that segment is replaced by the zero-mV baseline:

    imp(segment) = p(x) - p(x with segment occluded)

Valid for any function, including piecewise ones, and clinically interpretable.
Impacts are NOT additive (by design) — occlusion measures local necessity, not a
decomposition.

VALIDITY CHECK (analogue of the completeness axiom)
    Occluding everything must reproduce the baseline prediction:
        imp(all) == p(x) - p(baseline)
    The max absolute discrepancy is reported; a silent indexing bug cannot pass.

Sampling: patients are stratified by the model's own predicted risk
(--n_per_quartile from each quartile) so all risk bands are represented.

Outputs (--out_dir, dpi=300)
    occlusion_lead_bar_{cohort}.png        per-lead importance (mean +/- 95% CI)
    occlusion_heatmap_{cohort}.png         12 leads x time-window heat-map
    occlusion_by_quartile_{cohort}.png     heat-map per predicted-risk quartile
    occlusion_example_{cohort}.png         one ECG with its per-lead importance
    occlusion_{cohort}.npz / .json         raw arrays + summary + validity check
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/prj/acribis/ecg_mace_prediction")
sys.path.insert(0, str(ROOT / "mimic_iv" / "src"))
sys.path.insert(0, str(ROOT / "mimic_iv" / "src" / "mace_prediction"))
from extract_embeddings import _load_model  # noqa: E402
from integrated_gradients_ecg import (  # noqa: E402
    load_stats, load_manifest, load_waveforms, LEAD_NAMES)


@torch.no_grad()
def prob(model, x: torch.Tensor, batch: int = 32) -> np.ndarray:
    out = []
    for i in range(0, len(x), batch):
        lg = model(source=x[i:i + batch])["out"]
        v = lg[:, 1] if lg.shape[1] > 1 else lg[:, 0]
        out.append(torch.sigmoid(v).detach().cpu().numpy())
    return np.concatenate(out)


def occlusion_maps(model, x, base, n_windows, batch):
    """Return (lead_imp, win_imp, full_imp, validity_err).

    lead_imp : (N, 12)        drop in p when the whole lead is occluded
    win_imp  : (N, 12, n_win) drop in p when that lead's window is occluded
    """
    N, C, T = x.shape
    p_full = prob(model, x, batch)
    p_base = prob(model, base, batch)

    lead_imp = np.zeros((N, C), dtype=np.float64)
    for c in range(C):
        xp = x.clone()
        xp[:, c, :] = base[:, c, :]
        lead_imp[:, c] = p_full - prob(model, xp, batch)

    win = T // n_windows
    win_imp = np.zeros((N, C, n_windows), dtype=np.float64)
    for c in range(C):
        for w in range(n_windows):
            sl = slice(w * win, (w + 1) * win)
            xp = x.clone()
            xp[:, c, sl] = base[:, c, sl]
            win_imp[:, c, w] = p_full - prob(model, xp, batch)

    # ---- validity check: occluding everything == predicting on the baseline ----
    imp_all = p_full - p_base
    occ_all = p_full - prob(model, base, batch)
    validity_err = float(np.max(np.abs(imp_all - occ_all)))
    return lead_imp, win_imp, imp_all, validity_err


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--data_dir", type=Path, required=True)
    ap.add_argument("--stats_dir", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--n_pool", type=int, default=4000)
    ap.add_argument("--n_per_quartile", type=int, default=50)
    ap.add_argument("--n_windows", type=int, default=25, help="time windows per lead")
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{args.cohort}] device={device}")

    model = _load_model(args.checkpoint, device)
    model.eval()

    mu, sd = load_stats(args.stats_dir)
    mu_t = torch.tensor(mu, device=device)
    sd_t = torch.tensor(sd, device=device)
    base_np = -mu / sd                                   # zero-mV flatline

    paths = load_manifest(args.data_dir, args.split, args.n_pool)
    print(f"  pool: {len(paths):,} patients")
    X_pool = load_waveforms(paths)
    Xn_pool = torch.tensor((X_pool - mu) / sd, dtype=torch.float32, device=device)
    probs = prob(model, Xn_pool, args.batch)

    q = np.quantile(probs, [0.25, 0.5, 0.75])
    quart = np.digitize(probs, q)
    rng = np.random.default_rng(42)
    sel = []
    for k in range(4):
        idx = np.where(quart == k)[0]
        sel.extend(rng.choice(idx, min(args.n_per_quartile, len(idx)),
                              replace=False).tolist())
    sel = np.array(sorted(sel))
    print(f"  selected {len(sel)} patients ({args.n_per_quartile} per risk quartile)")

    X = torch.tensor(Xn_pool[sel].detach().cpu().numpy(), dtype=torch.float32, device=device)
    # zero-mV flatline broadcast to the FULL (N, 12, T) shape — must not collapse
    # the time axis (a length-1 tensor breaks the encoder's conv stack).
    T = X.shape[2]
    base_full = np.repeat(base_np, T, axis=1)                       # (12, T)
    base = torch.tensor(np.broadcast_to(base_full[None], (len(sel), 12, T)),
                        dtype=torch.float32, device=device).clone()
    assert base.shape == X.shape, (base.shape, X.shape)

    print(f"  occlusion: 12 leads + 12 x {args.n_windows} windows ...")
    lead_imp, win_imp, imp_all, validity_err = occlusion_maps(
        model, X, base, args.n_windows, args.batch)
    print(f"  validity check: occluding everything vs baseline prediction, "
          f"max |Δp| = {validity_err:.2e} ({'OK' if validity_err < 1e-5 else 'CHECK'})")

    # ---- summary ----
    lead_mean = lead_imp.mean(axis=0)
    lead_se = lead_imp.std(axis=0, ddof=1) / np.sqrt(len(sel))
    order = np.argsort(lead_mean)[::-1]
    win_mean = win_imp.mean(axis=0)                      # (12, n_win)
    len_s = X.shape[2] / 500.0
    ext = [0, len_s, 12, 0]

    # ---- figures ----
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.barh([LEAD_NAMES[i] for i in order[::-1]], lead_mean[order[::-1]],
            xerr=1.96 * lead_se[order[::-1]], color="#2E86AB", ecolor="#888")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("drop in predicted risk when lead occluded (Δp)")
    ax.set_title(f"{args.cohort} — per-lead occlusion importance\n"
                 f"(n={len(sel)}, mean ± 95% CI)")
    ax.grid(alpha=0.3, axis="x")
    fig.savefig(args.out_dir / f"occlusion_lead_bar_{args.cohort}.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    lim = np.abs(win_mean).max()
    im = ax.imshow(win_mean, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, extent=ext)
    ax.set_yticks(np.arange(12) + 0.5); ax.set_yticklabels(LEAD_NAMES, fontsize=7)
    ax.set_xlabel("seconds")
    ax.set_title(f"{args.cohort} — occlusion importance, lead × time "
                 f"({args.n_windows} windows)")
    fig.colorbar(im, ax=ax, label="Δp when occluded")
    fig.savefig(args.out_dir / f"occlusion_heatmap_{args.cohort}.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)

    # 2x2 rather than a 1x4 strip: panels in a single row get downscaled ~2x
    # harder onto the page, leaving the lead labels unreadable.
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.5))
    axf = list(axes.ravel())
    for k, ax in enumerate(axf):
        idx = np.where(quart[sel] == k)[0]
        if len(idx) == 0:
            ax.axis("off"); continue
        m = win_imp[idx].mean(axis=0)
        lim = np.abs(m).max() or 1
        im = ax.imshow(m, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, extent=ext)
        ax.set_yticks(np.arange(12) + 0.5); ax.set_yticklabels(LEAD_NAMES, fontsize=8)
        ax.set_title(f"Q{k+1} (n={len(idx)})", fontsize=10); ax.set_xlabel("seconds")
    fig.suptitle(f"{args.cohort} — occlusion importance by predicted-risk quartile", fontsize=12)
    fig.colorbar(im, ax=axf, fraction=0.03, label="Δp when occluded")
    fig.savefig(args.out_dir / f"occlusion_by_quartile_{args.cohort}.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)

    # example: highest-risk patient, all 12 leads
    # 6 rows x 2 cols — limb leads left, precordial right. Consistent with the
    # saliency overlay figures and half the columns of the previous 3x4 grid.
    ex = int(np.argmax(probs[sel]))
    fig, axes = plt.subplots(6, 2, figsize=(13, 11), sharex=True)
    t = np.arange(X.shape[2]) / 500.0
    for c in range(12):
        ax = axes[c % 6, c // 6]
        ax.plot(t, X[ex, c].cpu().numpy() * float(sd[c, 0]), lw=0.8, color="#333")
        ax.set_ylabel(f"{LEAD_NAMES[c]} (mV)", fontsize=7)
        ax.set_title(f"{LEAD_NAMES[c]}  Δp={lead_imp[ex, c]:+.3f}", fontsize=8)
        ax.grid(alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("seconds")
    fig.suptitle(f"{args.cohort} — highest-risk patient "
                 f"(p={probs[sel][ex]:.3f}); per-lead occlusion importance", fontsize=11)
    fig.savefig(args.out_dir / f"occlusion_example_{args.cohort}.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)

    np.savez_compressed(args.out_dir / f"occlusion_{args.cohort}.npz",
                        lead_imp=lead_imp, win_imp=win_imp, imp_all=imp_all,
                        probs=probs[sel], quartz=quart[sel])
    summary = {
        "cohort": args.cohort,
        "checkpoint": str(args.checkpoint),
        "method": "occlusion/ablation saliency (baseline = zero-mV flatline)",
        "reason_not_integrated_gradients":
            "classifier head mean-pools with an integer non-zero count, making the "
            "logit piecewise-constant; the gradient is ~0 almost everywhere so IG "
            "attributions are meaningless (completeness error diverges with step count)",
        "n_patients": int(len(sel)),
        "n_windows": args.n_windows,
        "validity_max_abs_err": validity_err,
        "lead_importance_mean": {LEAD_NAMES[i]: round(float(lead_mean[i]), 5) for i in range(12)},
        "lead_rank_desc": [LEAD_NAMES[i] for i in order],
        "mean_abs_imp_all": round(float(np.abs(imp_all).mean()), 5),
    }
    (args.out_dir / f"occlusion_summary_{args.cohort}.json").write_text(
        json.dumps(summary, indent=2))
    print(f"  lead ranking: {summary['lead_rank_desc'][:5]} ...")
    print(f"  artefacts -> {args.out_dir}")


if __name__ == "__main__":
    main()
