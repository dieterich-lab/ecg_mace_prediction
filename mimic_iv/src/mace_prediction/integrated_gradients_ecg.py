#!/usr/bin/env python3
"""integrated_gradients_ecg.py — 12-lead Integrated Gradients saliency for the ECG-FM.

TRIPOD-AI explainability for the ECG backbone (previously absent: the workspace had
no saliency/IG artefact and no IG source code).

Method
------
Integrated Gradients (Sundararajan et al., 2017) of the 365-day MACE logit with
respect to the RAW 12-lead waveform in mV:

    IG_i(x) = (x_i - b_i) * (1/m) * sum_{k=1..m} dF/dx_i ( b + (k/m)(x - b) )

  b = zero-mV baseline, implemented in normalised space as (0 - mu)/sigma so the
      model receives a true flatline ECG.
  m = --n_steps Riemann steps (default 64).

Attributions are returned in mV by dividing the normalised-space attribution by
sigma (exact chain rule), so the units are directly interpretable.

Correctness: the COMPLETENESS AXIOM sum_i IG_i == F(x) - F(b) is checked for every
patient and the max relative error is reported. A silent numerical failure would
otherwise be invisible in a saliency figure.

Sampling: patients are stratified by the model's own ECG-only risk and
--n_per_quartile are drawn from each quartile, so all risk bands are represented
(a random draw would be dominated by the low-risk majority).

Outputs (--out_dir, all dpi=300)
    ig_mean_abs_{cohort}.png       12-lead x time heat-map of mean |IG| + example ECG
    ig_by_quartile_{cohort}.png    same, per predicted-risk quartile
    ig_lead_bar_{cohort}.png       per-lead importance
    ig_example_{cohort}.png        high- vs low-risk patient with attribution overlay
    ig_attributions_{cohort}.npz   raw attributions + metadata
    ig_summary_{cohort}.json       completeness check, params, lead ranking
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

LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF",
              "V1", "V2", "V3", "V4", "V5", "V6"]


# ------------------------------------------------------------------ data loading
def load_stats(stats_dir: Path):
    mu = np.loadtxt(stats_dir / "mean.txt", dtype=np.float32).reshape(-1)
    sd = np.loadtxt(stats_dir / "std.txt", dtype=np.float32).reshape(-1)
    if mu.size != 12 or sd.size != 12:
        raise ValueError(f"expected 12 per-lead stats, got mu={mu.size} sd={sd.size}")
    return mu.reshape(12, 1), sd.reshape(12, 1)


def load_manifest(data_dir: Path, split: str, max_sample: int):
    """Return the list of waveform .npy paths, in manifest order, optionally capped.

    Handles both manifest conventions in this repo:
      * MIMIC squashfs  : first line is the manifest dir header, rows are ABSOLUTE
                          paths (data_root/<split>_manifest) that may need no fixup
      * external cohorts: first line is the manifest dir header, rows are paths
                          RELATIVE to that dir (e.g. sample_000000.npy)
    """
    tsv = data_dir / f"{split}.tsv"
    header_dir: Path | None = None
    paths: list[Path] = []
    with open(tsv) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            first = line.split("\t")[0].strip()
            if not first:
                continue
            # header line: a directory, not a waveform file
            if header_dir is None and not first.endswith(".npy"):
                header_dir = Path(first)
                continue
            p = Path(first)
            if not p.is_absolute() and header_dir is not None:
                p = header_dir / p
            paths.append(p)
    if max_sample and len(paths) > max_sample:
        idx = np.random.default_rng(42).permutation(len(paths))[:max_sample]
        paths = [paths[i] for i in sorted(idx)]
    missing = [p for p in paths[:50] if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)}/50 sampled waveform files do not exist, e.g. {missing[0]}")
    return paths


def load_waveforms(paths, n_leads=12, length=2500):
    X = np.zeros((len(paths), n_leads, length), dtype=np.float32)
    for i, p in enumerate(paths):
        a = np.load(p).astype(np.float32)
        if a.ndim == 1:
            a = a.reshape(n_leads, -1)
        if a.shape[0] != n_leads and a.shape[1] == n_leads:
            a = a.T
        t = min(length, a.shape[1])
        X[i, :, :t] = a[:, :t]
    return X


# ------------------------------------------------------------------- inference
@torch.no_grad()
def predict_logits(model, x_norm: torch.Tensor, batch=32) -> np.ndarray:
    out = []
    for i in range(0, len(x_norm), batch):
        o = model(source=x_norm[i:i + batch])
        lg = o["out"]
        out.append(lg[:, 1].detach().cpu().numpy() if lg.shape[1] > 1
                   else lg[:, 0].detach().cpu().numpy())
    return np.concatenate(out)


def enable_input_grad(model):
    """Open the ECG-FM's two autograd gates so dY/dX exists.

    fairseq_signals blocks input gradients in two independent places, and BOTH must
    be released or IG silently returns zeros / raises:

      1. ECGTransformerModel.forward:
             ft = freeze_finetune_updates <= num_updates
             with torch.no_grad() if not ft else contextlib.ExitStack():
         For a fine-tuned checkpoint num_updates=0 < freeze_finetune_updates, so
         ft is False and the encoder runs entirely under no_grad(). Setting
         num_updates = freeze_finetune_updates makes ft True and uses ExitStack.

      2. get_embeddings:
             if feature_grad_mult > 0: features = self.feature_extractor(source)
             else: with torch.no_grad(): features = self.feature_extractor(source)
         feature_grad_mult is 0.1 here, i.e. GradMultiply scales the INPUT gradient
         by 10x. Setting it to 1.0 removes that scale.

    Forward VALUES are unchanged by both edits (GradMultiply is identity in value;
    the ft gate only selects a context manager), which caller verifies explicitly.
    """
    enc = model.encoder
    prev = (getattr(model, "num_updates", None),
            getattr(enc, "feature_grad_mult", None))
    if hasattr(model, "freeze_finetune_updates"):
        model.num_updates = model.freeze_finetune_updates
    if hasattr(enc, "feature_grad_mult"):
        enc.feature_grad_mult = 1.0
    return prev


def restore_gates(model, prev):
    num_updates, fgm = prev
    if num_updates is not None:
        model.num_updates = num_updates
    if fgm is not None:
        model.encoder.feature_grad_mult = fgm


def integrated_gradients(model, x_norm: torch.Tensor, mu: torch.Tensor,
                         sd: torch.Tensor, n_steps: int, batch: int,
                         device: torch.device):
    """IG of the MACE logit wrt the raw waveform. Returns (attr_mV, completeness_err).

    IMPORTANT: the model parameters must NOT be frozen with requires_grad_(False).
    That makes autograd skip graph construction through those ops and the output
    silently loses grad_fn ("element 0 of tensors does not require grad"), which
    would produce an all-zero saliency map. Instead we keep params trainable and
    use torch.autograd.grad(logit, xi), which computes only the input gradient and
    never accumulates parameter gradients.
    """
    base = (-mu / sd).expand_as(x_norm).clone()        # zero-mV flatline, normalised
    attr_norm = torch.zeros_like(x_norm)
    # Chunk over patients in the OUTER loop and build a fresh leaf tensor for each
    # interpolation step. Slicing a leaf tensor and differentiating the slice is
    # not reliably traced by fairseq's encoder ("differentiated Tensors appears to
    # not have been used in the graph"), so never slice a requires_grad tensor.
    for i in range(0, len(x_norm), batch):
        xc = x_norm[i:i + batch]
        bc = base[i:i + batch]
        acc = torch.zeros_like(xc)
        for k in range(1, n_steps + 1):
            a = k / n_steps
            xi = (bc + a * (xc - bc)).detach().requires_grad_(True)
            o = model(source=xi)["out"]
            logit = o[:, 1].sum() if o.shape[1] > 1 else o[:, 0].sum()
            acc += torch.autograd.grad(logit, xi, retain_graph=False)[0]
        attr_norm[i:i + batch] = acc / n_steps * (xc - bc)
    attr_mV = attr_norm / sd                            # chain rule -> mV units

    # completeness: sum(IG) should equal F(x) - F(base)
    with torch.no_grad():
        fx = predict_logits(model, x_norm, batch)
        fb = predict_logits(model, base, batch)
    diff = fx - fb
    s = attr_norm.sum(dim=(1, 2)).cpu().numpy()
    denom = np.maximum(np.abs(diff), 1e-6)
    err = float(np.max(np.abs(s - diff) / denom))
    return attr_mV.cpu().numpy(), err, fx


# ---------------------------------------------------------------------- figures
def _heatmap(ax, mat, title):
    im = ax.imshow(mat, aspect="auto", cmap="magma",
                   extent=[0, mat.shape[1] / 500.0, 12, 0])
    ax.set_yticks(np.arange(12) + 0.5)
    ax.set_yticklabels(LEAD_NAMES, fontsize=6)
    ax.set_title(title, fontsize=8)
    return im


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--data_dir", type=Path, required=True)
    ap.add_argument("--stats_dir", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--n_pool", type=int, default=4000,
                    help="patients scored for quartile stratification")
    ap.add_argument("--n_per_quartile", type=int, default=50)
    ap.add_argument("--n_steps", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{args.cohort}] device={device}")
    print(f"  checkpoint : {args.checkpoint}")

    model = _load_model(args.checkpoint, device)
    model.eval()
    # NOTE: do NOT freeze parameters with requires_grad_(False) — see
    # integrated_gradients() for why that breaks the input gradient.

    # Open the no_grad gates and VERIFY the forward values are unchanged.
    x_probe = torch.zeros(2, 12, 2500, device=device)
    with torch.no_grad():
        before = predict_logits(model, x_probe, 2)
    prev_gates = enable_input_grad(model)
    after = predict_logits(model, x_probe, 2)
    if not np.allclose(before, after, atol=0, rtol=0):
        raise RuntimeError(
            f"enabling input gradients changed the forward pass "
            f"({before} vs {after}) — refuse to attribute a different function")
    print(f"  autograd gates opened (num_updates -> freeze_finetune_updates, "
          f"feature_grad_mult -> 1.0); forward values verified identical")

    mu_np, sd_np = load_stats(args.stats_dir)
    mu = torch.tensor(mu_np, device=device)
    sd = torch.tensor(sd_np, device=device)

    # ---- 1. score a pool of patients to stratify by predicted risk ----
    paths = load_manifest(args.data_dir, args.split, args.n_pool)
    print(f"  pool: {len(paths):,} patients")
    X_pool = load_waveforms(paths)
    Xn_pool = torch.tensor((X_pool - mu_np) / sd_np, device=device)
    probs = 1.0 / (1.0 + np.exp(-predict_logits(model, Xn_pool, args.batch)))

    q = np.quantile(probs, [0.25, 0.5, 0.75])
    quart = np.digitize(probs, q)                       # 0..3
    rng = np.random.default_rng(42)
    sel = []
    for k in range(4):
        idx = np.where(quart == k)[0]
        take = rng.choice(idx, min(args.n_per_quartile, len(idx)), replace=False)
        sel.extend(take.tolist())
    sel = np.array(sorted(sel))
    print(f"  selected {len(sel)} patients ({args.n_per_quartile} per risk quartile)")

    X = X_pool[sel]
    Xn = torch.tensor((X - mu_np) / sd_np, device=device)

    # ---- 2. Integrated Gradients ----
    print(f"  computing IG ({args.n_steps} steps) ...")
    attr_mV, comp_err, fx = integrated_gradients(
        model, Xn, mu, sd, args.n_steps, args.batch, device)
    print(f"  completeness max relative error = {comp_err:.2e} "
          f"({'OK' if comp_err < 1e-2 else 'CHECK'})")
    if comp_err >= 1e-2:
        print("  WARNING: completeness axiom violated — attributions unreliable")

    absattr = np.abs(attr_mV)                            # (N, 12, T)
    lead_rank = np.argsort(absattr.mean(axis=(0, 2)))[::-1]

    # ---- 3. figures ----
    # 3a. cohort-mean |IG| heat-map with an example ECG
    fig = plt.figure(figsize=(9, 7))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 2.2], hspace=0.3)
    ax0 = fig.add_subplot(gs[0])
    ex = int(np.argmax(fx))
    ax0.plot(np.arange(X.shape[2]) / 500.0, X[ex, 1], lw=1, color="#2E86AB", label="Lead II")
    ax0.set_title(f"{args.cohort} — example ECG (highest predicted risk)", fontsize=10)
    ax0.set_xlabel("seconds"); ax0.set_ylabel("mV"); ax0.grid(alpha=0.3); ax0.legend(fontsize=7)
    ax1 = fig.add_subplot(gs[1])
    im = _heatmap(ax1, absattr.mean(axis=0), f"mean |IG| over {len(sel)} patients (mV)")
    ax1.set_xlabel("seconds")
    fig.colorbar(im, ax=ax1, fraction=0.03, label="mean |IG| (mV)")
    fig.savefig(args.out_dir / f"ig_mean_abs_{args.cohort}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3b. per-quartile heat-maps
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.4))
    for k, ax in enumerate(axes):
        idx = np.where(quart[sel] == k)[0]
        if len(idx) == 0:
            ax.axis("off"); continue
        im = _heatmap(ax, absattr[idx].mean(axis=0),
                      f"Q{k+1} (n={len(idx)})")
        ax.set_xlabel("seconds")
    fig.suptitle(f"{args.cohort} — mean |IG| by predicted-risk quartile", fontsize=12)
    fig.colorbar(im, ax=axes, fraction=0.012, label="mean |IG| (mV)")
    fig.savefig(args.out_dir / f"ig_by_quartile_{args.cohort}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3c. per-lead importance
    lead_imp = absattr.mean(axis=(0, 2))
    order = np.argsort(lead_imp)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.barh([LEAD_NAMES[i] for i in order], lead_imp[order], color="#2E86AB")
    ax.set_xlabel("mean |IG| (mV)"); ax.set_title(f"{args.cohort} — per-lead IG importance")
    ax.grid(alpha=0.3, axis="x")
    fig.savefig(args.out_dir / f"ig_lead_bar_{args.cohort}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3d. example high vs low risk with attribution overlay
    hi = int(np.argmax(fx)); lo = int(np.argmin(fx))
    fig, axes = plt.subplots(2, 2, figsize=(12, 6), sharex=True)
    for col, (who, j) in enumerate([("highest", hi), ("lowest", lo)]):
        t = np.arange(X.shape[2]) / 500.0
        for row, lead in enumerate([1, 7]):           # lead II and V2
            ax = axes[row, col]
            ax.plot(t, X[j, lead], lw=1, color="#333333")
            ax.fill_between(t, 0, absattr[j, lead], color="#E4572E", alpha=0.5)
            ax.set_ylabel(f"{LEAD_NAMES[lead]} (mV)", fontsize=8)
            ax.grid(alpha=0.3)
            if row == 0:
                ax.set_title(f"{who} predicted risk (p={1/(1+np.exp(-fx[j])):.3f})",
                             fontsize=9)
        axes[1, col].set_xlabel("seconds")
    fig.suptitle(f"{args.cohort} — ECG (black) with |IG| attribution (orange)", fontsize=11)
    fig.savefig(args.out_dir / f"ig_example_{args.cohort}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ---- 4. artefacts ----
    np.savez_compressed(args.out_dir / f"ig_attributions_{args.cohort}.npz",
                        attr_mV=attr_mV, waveforms=X, quartz=quart[sel],
                        probs=1.0 / (1.0 + np.exp(-fx)), sel_idx=sel)
    summary = {
        "cohort": args.cohort,
        "checkpoint": str(args.checkpoint),
        "n_patients": int(len(sel)),
        "n_per_quartile": args.n_per_quartile,
        "n_ig_steps": args.n_steps,
        "baseline": "zero-mV flatline (normalised to (0-mu)/sigma)",
        "attribution_units": "mV",
        "completeness_max_rel_error": comp_err,
        "lead_importance_mV": {LEAD_NAMES[i]: round(float(lead_imp[i]), 5)
                               for i in range(12)},
        "lead_rank_desc": [LEAD_NAMES[i] for i in lead_rank],
    }
    (args.out_dir / f"ig_summary_{args.cohort}.json").write_text(json.dumps(summary, indent=2))
    print(f"  lead ranking: {summary['lead_rank_desc'][:5]} ...")
    print(f"  artefacts -> {args.out_dir}")


if __name__ == "__main__":
    main()
