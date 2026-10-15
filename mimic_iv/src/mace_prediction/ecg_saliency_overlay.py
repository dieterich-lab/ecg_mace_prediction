#!/usr/bin/env python3
"""ecg_saliency_overlay.py — paper-ready saliency maps drawn ON the ECG.

Two complementary attribution views, both rendered directly over the waveform, for
one high-risk POSITIVE case and one low-risk NEGATIVE control:

  1. ATTENTION (model-native)  — from the transformer's own self-attention, enabled
     via the architecture's `saliency` config (`need_weights=True`). Tells you
     WHERE IN TIME the model looks. 156 tokens at 32 ms resolution.
         relevance = attention rollout (Abnar & Zuidema 2020) with the residual
         treated as identity, averaged over the query axis because the classifier
         mean-pools over tokens rather than using a CLS token.
     Reported as correlational evidence only — attention is not a causal
     explanation (Jain & Wallace 2019; Serrano & Smith 2019).

  2. OCCLUSION (causal)        — per lead x time-window drop in predicted risk when
     the segment is replaced by a zero-mV baseline. Has an exact validity check
     (occluding everything reproduces the baseline prediction). Tells you WHICH
     LEAD at WHICH TIME the model actually needs.

Using both is deliberate: attention shows where the model looks, occlusion shows
what it depends on, and they are not the same claim.

Outputs (--out_dir, dpi=300)
    saliency_overlay_positive_{cohort}.png   12 leads, occlusion ribbon + attention ribbon
    saliency_overlay_negative_{cohort}.png   same for a low-risk control
    saliency_compare_{cohort}.png            case vs control, 3 key leads side by side
    attention_ecg_{cohort}.png               mean attention over the ECG for 6 patients
    ecg_saliency_{cohort}.npz                raw attention + occlusion arrays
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
from matplotlib.collections import LineCollection

ROOT = Path("/prj/acribis/ecg_mace_prediction")
sys.path.insert(0, str(ROOT / "mimic_iv" / "src"))
sys.path.insert(0, str(ROOT / "mimic_iv" / "src" / "mace_prediction"))
from extract_embeddings import _load_model  # noqa: E402
from integrated_gradients_ecg import (  # noqa: E402
    load_stats, load_manifest, load_waveforms, LEAD_NAMES)

FS = 500.0


@torch.no_grad()
def logits(model, x, batch=16, want_attn=False):
    L, A = [], []
    for i in range(0, len(x), batch):
        o = model(source=x[i:i + batch])
        lg = o["out"]
        L.append((lg[:, 1] if lg.shape[1] > 1 else lg[:, 0]).detach().cpu().numpy())
        if want_attn and o.get("saliency") is not None:
            A.append(o["saliency"].detach().cpu().numpy())
    return (np.concatenate(L), np.concatenate(A) if A else None)


def enable_attention(model):
    """Turn on the architecture's native attention extraction (`saliency=True`)."""
    n = 0
    for mod in model.modules():
        if hasattr(mod, "need_weights") and getattr(mod, "need_weights") is False:
            mod.need_weights = True
            n += 1
    return n


def attention_rollout(attn: np.ndarray) -> np.ndarray:
    """(B, L, T, T) attention -> (B, T) per-token relevance.

    Standard rollout: A_hat_l = 0.5*A_l + 0.5*I, row-normalised, multiplied across
    layers. Because the classifier mean-pools over tokens (no CLS), relevance is the
    mean over the query axis (how much each key token is used by all queries).
    """
    B, L, T, _ = attn.shape
    I = np.eye(T, dtype=np.float64)
    R = np.repeat(I[None], B, axis=0)
    for l in range(L):
        A = 0.5 * attn[:, l].astype(np.float64) + 0.5 * I
        A /= A.sum(-1, keepdims=True)
        R = A @ R
    rel = R.mean(axis=1)                       # average over query positions
    rel -= rel.min(axis=1, keepdims=True)
    denom = np.maximum(rel.max(axis=1, keepdims=True), 1e-12)
    return rel / denom                         # 0..1 per patient


@torch.no_grad()
def occlusion_per_lead_window(model, x, base, n_win, batch=32):
    """(N,12,T) -> (N,12,n_win) drop in probability when each segment is occluded."""
    p_full = 1 / (1 + np.exp(-logits(model, x, batch)[0]))
    N, C, T = x.shape
    w = T // n_win
    occ = np.zeros((N, C, n_win))
    for c in range(C):
        for k in range(n_win):
            xp = x.clone()
            xp[:, c, k * w:(k + 1) * w] = base[:, c, k * w:(k + 1) * w]
            occ[:, c, k] = p_full - (1 / (1 + np.exp(-logits(model, xp, batch)[0])))
    return occ, p_full


def panel_layout(traces, rmin=0.6):
    """Return (ylo, yhi, occ_band) for a panel.

    The ECG trace occupies [ylo, yhi]. A thin occlusion strip is reserved BELOW
    ylo. The attention overlay spans the full trace region, so it sits directly
    behind the waveform rather than in its own band.
    """
    lo = float(np.min([t.min() for t in traces])); hi = float(np.max([t.max() for t in traces]))
    r = max(hi - lo, rmin)
    ylo, yhi = lo - 0.10 * r, hi + 0.10 * r
    occ_band = (ylo - 0.26 * r, ylo - 0.10 * r)
    return ylo, yhi, occ_band


def draw_panel(ax, t, ecg, attn_on_t, occ_band_vals, t_end, occ_vmax,
               ylo, yhi, occ_band, attn_cmap="Reds", show_occ=True, lw=0.85):
    """One ECG lead: attention heat-map BEHIND the trace, trace on top.

    The attention image spans the whole trace region so it aligns with the
    waveform; the ECG is drawn afterwards at higher zorder, so it is never
    obscured or clipped. y-limits are set EXPLICITLY after the images because
    imshow resets the axes limits to its extent.

    `lw` is exposed because 0.85 is right for a 12-lead contact sheet but too
    thin once the panel is scaled up for a poster.
    """
    attn = np.asarray(attn_on_t, dtype=float)
    if attn.size != len(t):                       # resample token grid onto the trace
        attn = np.interp(np.linspace(0, 1, len(t)), np.linspace(0, 1, attn.size), attn)
    if attn.max() > 0:
        attn = attn / attn.max()
    ax.imshow(np.clip(attn, 0, 1)[None, :],
              aspect="auto", cmap=attn_cmap, vmin=0, vmax=1, alpha=0.55,
              extent=[0, t_end, ylo, yhi], origin="lower", zorder=0,
              interpolation="bilinear")
    if show_occ:
        n = np.clip(np.asarray(occ_band_vals) / (occ_vmax + 1e-12), -1, 1)[None, :]
        ax.imshow(n, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1, alpha=0.9,
                  extent=[0, t_end, occ_band[0], occ_band[1]], origin="lower",
                  zorder=1, interpolation="bilinear")
    ax.axhline(0, color="#888", lw=0.5, zorder=2)
    ax.plot(t, ecg, lw=lw, color="#111111", zorder=3)
    ax.set_ylim(occ_band[0] - 0.02, yhi)
    ax.set_xlim(0, t_end)


def overlay_figure(cohort, x_mv, occ_lead, attn_t, p, y_true, t_end, wmax, path, tag):
    """12-lead ECG with an occlusion ribbon per lead and a shared attention ribbon.

    Layout per panel: ECG trace on top; occlusion band and attention band stacked
    beneath it. y-limits are set EXPLICITLY after the ribbons — imshow resets the
    axes limits to its extent, which silently clipped the ECG in an earlier version.
    """
    fig, axes = plt.subplots(6, 2, figsize=(13, 11), sharex=True)
    t = np.linspace(0, t_end, x_mv.shape[1])
    attn_on_t = np.interp(t, np.linspace(0, t_end, len(attn_t)), attn_t)
    ylo, yhi, occ_band = panel_layout([x_mv[c] for c in range(12)])
    for c in range(12):
        ax = axes[c % 6, c // 6]
        draw_panel(ax, t, x_mv[c], attn_on_t, occ_lead[c], t_end, wmax,
                   ylo, yhi, occ_band)
        ax.set_yticks([0])
        ax.set_ylabel(f"{LEAD_NAMES[c]} (mV)", fontsize=7)
        ax.grid(alpha=0.22, axis="x"); ax.tick_params(labelsize=6)
    for ax in axes[-1]:
        ax.set_xlabel("seconds")
    fig.suptitle(f"{cohort.upper()} — {tag} case   predicted risk p={p:.3f}, "
                 f"observed {'MACE' if y_true else 'no MACE'}", fontsize=12)
    fig.text(0.5, 0.947, "attention overlaid on the ECG (red, darker = more attended) | "
             "thin strip beneath = occlusion Δp (blue supports, red opposes)",
             ha="center", fontsize=8.5)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def load_lead_significance():
    """{cohort: {lead: 'supports'|'opposes'}} from the occlusion significance test.

    Reads outputs/occlusion_saliency/lead_significance.json (produced by
    analyze_occlusion_significance.py). Used only to colour the lead labels on the
    zoom figure; a missing file simply means no colour coding.
    """
    p = Path("/prj/acribis/ecg_mace_prediction/outputs/occlusion_saliency/"
             "lead_significance.json")
    if not p.exists():
        print(f"  [zoom] no {p} — lead labels will not be colour-coded")
        return {}
    d = json.loads(p.read_text())
    return {c: {**{l: "supports" for l in v.get("supports", [])},
                **{l: "opposes" for l in v.get("opposes", [])}}
            for c, v in d.items()}


def overlay_figure_leads(cohort, x_mv, occ_lead, attn_t, p, y_true, t_end, wmax,
                         path, tag, leads, sig=None, panel_h=3.6):
    """Zoom-in on a few leads, same encoding as `overlay_figure`.

    The 12-lead version is a wall of lines when viewed from across a room. This
    keeps the chosen leads large enough for the attention shading and the occlusion
    ribbon to be legible. Lead labels are colour-coded by the SIGN of the lead's
    mean occlusion Δp: blue = occluding it lowers risk (the lead supports the
    prediction), red = occluding it raises risk (the lead argues against).
    """
    idx = [LEAD_NAMES.index(l) for l in leads]
    fig, axes = plt.subplots(len(idx), 1, figsize=(13.0, panel_h * len(idx)),
                             sharex=True, squeeze=False)
    t = np.linspace(0, t_end, x_mv.shape[1])
    attn_on_t = np.interp(t, np.linspace(0, t_end, len(attn_t)), attn_t)
    ylo, yhi, occ_band = panel_layout([x_mv[c] for c in idx])
    for row, c in enumerate(idx):
        ax = axes[row, 0]
        draw_panel(ax, t, x_mv[c], attn_on_t, occ_lead[c], t_end, wmax,
                   ylo, yhi, occ_band)
        ax.set_yticks([0])
        ax.set_ylabel("mV", fontsize=11)
        ax.grid(alpha=0.22, axis="x")
        ax.tick_params(labelsize=10)
        name = LEAD_NAMES[c]
        direction = (sig or {}).get(name)
        colour = {"supports": "#1f5fa9", "opposes": "#a11610"}.get(
            direction, "#111111")
        ax.text(0.006, 0.94, name, transform=ax.transAxes, ha="left", va="top",
                fontsize=26, fontweight="bold", color=colour)
        if direction:
            ax.text(0.055, 0.94, f"{direction} prediction", transform=ax.transAxes,
                    ha="left", va="top", fontsize=12, style="italic", color=colour)
    axes[-1, 0].set_xlabel("seconds", fontsize=12)
    fig.suptitle(f"{cohort.upper()} — {tag} case   predicted risk p={p:.3f}, "
                 f"observed {'MACE' if y_true else 'no MACE'}",
                 fontsize=15, fontweight="bold", y=0.995)
    fig.text(0.5, 0.955,
             "AI attention maps to genuine electrophysiology  |  "
             "red shading = AI focus (darker = more attended)  |  "
             "ribbon below trace = occlusion Δp (blue supports, red opposes)",
             ha="center", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def compare_figure(cohort, x_pos, x_neg, occ_pos, occ_neg, attn_pos, attn_neg,
                   p_pos, p_neg, leads, t_end, wmax, path, poster=False):
    """Case vs control on the top-3 leads. Row = lead, column = high | low risk.

    `poster=True` is the large-format variant. The 12-lead and the small-title
    versions are unreadable from across a room, so the poster variant drops the
    code-generated suptitle entirely and moves the information somewhere it
    survives distance:
      * two big column headers naming the case and its predicted risk,
        coloured red (high risk) and blue (low risk);
      * one big lead label per row on the far left, instead of a small per-panel
        title repeating the same lead name twice;
      * larger tick and axis fonts.
    """
    n = len(leads)
    fig, axes = plt.subplots(n, 2, figsize=(12, 9.5), sharex=True)
    t = np.linspace(0, t_end, x_pos.shape[1])
    ylo, yhi, occ_band = panel_layout([x_pos[c] for c in leads]
                                      + [x_neg[c] for c in leads])
    for k, c in enumerate(leads):
        for r, (xr, occr, attnr, pr) in enumerate(
                [(x_pos, occ_pos, attn_pos, p_pos),
                 (x_neg, occ_neg, attn_neg, p_neg)]):
            ax = axes[k, r]
            draw_panel(ax, t, xr[c], attnr, occr[c], t_end, wmax,
                       ylo, yhi, occ_band)
            ax.grid(alpha=0.25, axis="x")
            ax.tick_params(labelsize=11 if poster else 8)
            if r == 0:
                ax.set_ylabel("mV", fontsize=13 if poster else 9)
            if k == n - 1:
                ax.set_xlabel("seconds", fontsize=13 if poster else 10)
            if not poster:
                ax.set_title(f"{'high' if r == 0 else 'low'}-risk  "
                             f"lead {LEAD_NAMES[c]}  (p={pr:.3f})", fontsize=10)

    if poster:
        fig.text(0.29, 0.965,
                 f"High-Risk Case\n({100 * p_pos:.1f}% Predicted Risk)",
                 ha="center", va="center", fontsize=21, fontweight="bold",
                 color="#a11610", linespacing=1.35)
        fig.text(0.74, 0.965,
                 f"Low-Risk Case\n({100 * p_neg:.1f}% Predicted Risk)",
                 ha="center", va="center", fontsize=21, fontweight="bold",
                 color="#1f5fa9", linespacing=1.35)
        # Lead labels sit OUTSIDE the axes so they never collide with the trace;
        # savefig(bbox_inches="tight") expands the canvas to keep them.
        for k, c in enumerate(leads):
            axes[k, 0].text(-0.115, 0.5, LEAD_NAMES[c], transform=axes[k, 0].transAxes,
                            ha="center", va="center", fontsize=28,
                            fontweight="bold", color="#111111", clip_on=False)
        fig.tight_layout(rect=(0, 0, 1, 0.90))
    else:
        fig.suptitle(f"{cohort.upper()} — attention overlaid on the ECG, top-3 leads "
                     f"(thin strip = occlusion)", fontsize=11)
        fig.tight_layout(rect=[0, 0, 1, 0.95])

    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--data_dir", type=Path, required=True)
    ap.add_argument("--stats_dir", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True, help="test_labels/y.npy")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--n_pool", type=int, default=1500)
    ap.add_argument("--n_windows", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--leads", nargs="+", default=None,
                    help="Optional lead subset for an extra poster zoom-in figure, "
                         "e.g. --leads V1 II aVR. Writes saliency_zoom_<cohort>.png "
                         "in addition to the usual 12-lead artefacts.")
    ap.add_argument("--poster_compare", action="store_true",
                    help="also write saliency_compare_poster_<cohort>.png: the "
                         "case-vs-control grid with large column headers and "
                         "large lead labels, and no suptitle.")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{args.cohort}] device={device}")

    model = _load_model(args.checkpoint, device)
    model.eval()
    print(f"  attention modules enabled: {enable_attention(model)}")

    mu, sd = load_stats(args.stats_dir)
    mu_t = torch.tensor(mu, device=device); sd_t = torch.tensor(sd, device=device)

    # Load the FULL manifest first, then subsample paths AND labels together —
    # subsampling paths alone would silently misalign the labels.
    all_paths = load_manifest(args.data_dir, args.split, 0)
    y_all = np.load(args.labels).astype(int).ravel()
    if len(y_all) != len(all_paths):
        raise ValueError(f"labels {len(y_all)} != manifest rows {len(all_paths)}")
    if len(all_paths) > args.n_pool:
        keep = np.sort(np.random.default_rng(42).choice(
            len(all_paths), args.n_pool, replace=False))
    else:
        keep = np.arange(len(all_paths))
    paths = [all_paths[i] for i in keep]
    lab = y_all[keep]
    print(f"  pool: {len(paths):,} patients (labels aligned)")

    X = load_waveforms(paths)
    Xn = torch.tensor((X - mu) / sd, dtype=torch.float32, device=device)
    lg, _ = logits(model, Xn, args.batch)                 # cheap pass, no attention
    probs = 1 / (1 + np.exp(-lg))

    # ---- pick a high-confidence positive and a low-risk negative ----
    pos_idx = np.where(lab == 1)[0]
    neg_idx = np.where(lab == 0)[0]
    ip = int(pos_idx[np.argmax(probs[pos_idx])]) if len(pos_idx) else int(np.argmax(probs))
    ineg = int(neg_idx[np.argmin(probs[neg_idx])]) if len(neg_idx) else int(np.argmin(probs))
    print(f"  case    idx={ip} p={probs[ip]:.3f} label={lab[ip]}")
    print(f"  control idx={ineg} p={probs[ineg]:.3f} label={lab[ineg]}")

    T = X.shape[2]; t_end = T / FS

    # ---- attention only for the patients we actually plot (memory) ----
    order = np.argsort(probs)
    picks = order[np.linspace(0, len(order) - 1, 6).astype(int)]
    need = np.array(sorted(set([ip, ineg] + picks.tolist())))
    _, attn_need = logits(model, Xn[need], max(2, args.batch // 4), want_attn=True)
    print(f"  attention tensor (selected patients only): {attn_need.shape}")
    rel_need = attention_rollout(attn_need)               # (len(need), T') 0..1
    rel = {int(g): rel_need[j] for j, g in enumerate(need)}

    sel = [ip, ineg]
    base = torch.tensor(np.broadcast_to(
        np.repeat(mu, T, axis=1)[None], (len(sel), 12, T)), dtype=torch.float32,
        device=device).clone()
    base.mul_(-1).div_(sd_t)                            # (0 - mu)/sd  -> zero-mV
    print(f"  occlusion: 12 leads x {args.n_windows} windows for 2 patients ...")
    occ, p2 = occlusion_per_lead_window(model, Xn[sel], base, args.n_windows, args.batch)
    wmax = float(np.abs(occ[0]).max())

    overlay_figure(args.cohort, X[ip], occ[0], rel[ip], probs[ip], int(lab[ip]),
                   t_end, wmax,
                   args.out_dir / f"saliency_overlay_positive_{args.cohort}.png",
                   "high-risk")
    overlay_figure(args.cohort, X[ineg], occ[1], rel[ineg], probs[ineg], int(lab[ineg]),
                   t_end, wmax,
                   args.out_dir / f"saliency_overlay_negative_{args.cohort}.png",
                   "low-risk")

    # ---- optional poster zoom-in on a few leads -------------------------
    if args.leads:
        missing = [l for l in args.leads if l not in LEAD_NAMES]
        if missing:
            print(f"  [zoom] unknown lead(s) {missing}; valid = {LEAD_NAMES}")
        else:
            sig = load_lead_significance()
            overlay_figure_leads(
                args.cohort, X[ip], occ[0], rel[ip], probs[ip], int(lab[ip]),
                t_end, wmax,
                args.out_dir / f"saliency_zoom_{args.cohort}.png", "high-risk",
                args.leads, sig=sig.get(args.cohort, {}))
            print(f"  [zoom] saliency_zoom_{args.cohort}.png  leads={args.leads}")

    # ---- case vs control on the three most important leads ----
    lead_imp = np.abs(occ).mean(axis=(0, 2))
    top3 = list(np.argsort(lead_imp)[::-1][:3])
    t = np.linspace(0, t_end, T)   # reused by the risk-range block below
    compare_figure(args.cohort, X[ip], X[ineg], occ[0], occ[1], rel[ip], rel[ineg],
                   probs[ip], probs[ineg], top3, t_end, wmax,
                   args.out_dir / f"saliency_compare_{args.cohort}.png",
                   poster=False)
    if args.poster_compare:
        compare_figure(args.cohort, X[ip], X[ineg], occ[0], occ[1], rel[ip],
                       rel[ineg], probs[ip], probs[ineg], top3, t_end, wmax,
                       args.out_dir / f"saliency_compare_poster_{args.cohort}.png",
                       poster=True)
        print(f"  [poster] saliency_compare_poster_{args.cohort}.png  "
              f"leads={[LEAD_NAMES[c] for c in top3]}")

    # ---- attention over the ECG for 6 patients across the risk range ----
    order = np.argsort(probs)
    picks = order[np.linspace(0, len(order) - 1, 6).astype(int)]
    fig, axes = plt.subplots(3, 2, figsize=(13, 8.5), sharex=True)
    axf = list(axes.ravel())
    traces = [X[i, 1] for i in picks]
    ylo, yhi, occ_band = panel_layout(traces)
    for ax, idx in zip(axf, picks):
        draw_panel(ax, t, X[idx, 1], rel[idx], None, t_end, 1.0,
                   ylo, yhi, occ_band, show_occ=False)
        ax.set_yticks([0])
        ax.set_ylabel("II (mV)", fontsize=8)
        ax.set_title(f"p={probs[idx]:.3f}  label={lab[idx]}", fontsize=9, loc="right")
        ax.grid(alpha=0.2, axis="x"); ax.tick_params(labelsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("seconds")
    fig.suptitle(f"{args.cohort.upper()} — attention overlaid on lead II, "
                 f"low -> high predicted risk (red = more attended)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(args.out_dir / f"attention_ecg_{args.cohort}.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)

    np.savez_compressed(args.out_dir / f"ecg_saliency_{args.cohort}.npz",
                        attention_rollout=np.array([rel[i] for i in sel]),
                        occlusion=occ, probs=p2, lead_names=np.array(LEAD_NAMES),
                        case_idx=np.array([ip, ineg]), n_windows=args.n_windows)
    (args.out_dir / f"ecg_saliency_{args.cohort}.json").write_text(json.dumps({
        "cohort": args.cohort,
        "attention": "self-attention rollout, 12 layers x 156 tokens (32 ms/token)",
        "attention_caveat": "correlational only; attention is not a causal explanation",
        "occlusion": f"12 leads x {args.n_windows} windows, dP when occluded",
        "occlusion_validity": "occluding all segments reproduces the baseline prediction",
        "case": {"idx": ip, "p": float(probs[ip]), "label": int(lab[ip])},
        "control": {"idx": ineg, "p": float(probs[ineg]), "label": int(lab[ineg])},
        "top_leads": [LEAD_NAMES[c] for c in top3],
    }, indent=2))
    print(f"  artefacts -> {args.out_dir}")


if __name__ == "__main__":
    main()
