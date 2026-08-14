#!/usr/bin/env python3
"""UMAP visualization of HEEDB MGH ECG embeddings per split.

Reads embeddings_{split}.npy and labels_{split}.npy from the fusion output dir
and produces 2D UMAP scatter plots coloured by MACE label.

Usage:
  python heedb_v5/src/plot_umap_heedb.py \
    --emb_dir heedb_v5/outputs/fusion_v5 \
    --out_dir heedb_v5/outputs/fusion_v5/umap \
    --max_samples 10000
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--emb_dir", required=True, help="Dir with embeddings_{split}.npy and labels_{split}.npy")
    parser.add_argument("--out_dir", default=None, help="Output dir for PNGs (default: <emb_dir>/umap/)")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--n_neighbors", type=int, default=15)
    parser.add_argument("--min_dist", type=float, default=0.1)
    parser.add_argument("--max_samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        import umap
    except ImportError:
        raise ImportError("Install umap-learn: pip install umap-learn")

    emb_dir = Path(args.emb_dir)
    out_dir = Path(args.out_dir) if args.out_dir else emb_dir / "umap"
    out_dir.mkdir(parents=True, exist_ok=True)

    reducer = umap.UMAP(
        n_neighbors=args.n_neighbors,
        min_dist=args.min_dist,
        random_state=args.seed,
        n_jobs=1,
    )

    for split in args.splits:
        emb = np.load(emb_dir / f"embeddings_{split}.npy")
        labs = np.load(emb_dir / f"labels_{split}.npy").ravel()

        # Subsample for speed
        if args.max_samples and len(emb) > args.max_samples:
            rng = np.random.RandomState(args.seed)
            idx = rng.choice(len(emb), args.max_samples, replace=False)
            emb = emb[idx]
            labs = labs[idx]

        n_pos = int(labs.sum())
        print(f"[{split}] Fitting UMAP on {len(emb):,} samples (pos={n_pos}, {100*n_pos/len(labs):.1f}%)...")
        coords = reducer.fit_transform(emb)

        # Plot
        fig, ax = plt.subplots(figsize=(8, 7))
        for label, color, name in [(0, "#1f77b4", "No MACE"), (1, "#d62728", "MACE")]:
            mask = labs == label
            ax.scatter(coords[mask, 0], coords[mask, 1],
                       c=color, label=name, s=1, alpha=0.5, rasterized=True)

        ax.set_title(f"{split.upper()} — MGH ECG Embeddings (V5)\nN={len(emb):,}  MACE={100*n_pos/len(labs):.1f}%")
        ax.legend(markerscale=8)
        ax.set_xticks([])
        ax.set_yticks([])

        out_path = out_dir / f"umap_{split}.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {out_path}")

    print("Done.")


if __name__ == "__main__":
    main()
