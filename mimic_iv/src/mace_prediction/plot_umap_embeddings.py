#!/usr/bin/env python3
"""UMAP visualization of ECG embeddings.

Reads embeddings.npy / labels.npy / splits.npy (and optionally mace_types.npy)
produced by extract_embeddings.py and produces a 2D UMAP scatter plot.

If mace_types.npy exists in emb_dir the points are coloured by MACE category:
  Blue   = No MACE
  Red    = AMI
  Orange = Stroke
  Black  = AllCause_Death

Otherwise falls back to binary MACE vs No-MACE colouring.

Usage:
  python mimic_iv/src/plot_umap_embeddings.py \
    --emb_dir outputs/embeddings_ogb_365d \
    --out     outputs/embeddings_ogb_365d/umap.png \
    --split   test          # or train/val/all (default: test)
    --n_neighbors 15        # UMAP n_neighbors (default: 15)
    --min_dist 0.1          # UMAP min_dist (default: 0.1)
    --max_samples 10000     # subsample for speed (default: no limit)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--emb_dir", type=Path, required=True,
                        help="Directory with embeddings.npy, labels.npy, splits.npy")
    parser.add_argument("--out", type=Path, default=None,
                        help="Output PNG path (default: <emb_dir>/umap_<split>.png)")
    parser.add_argument("--split", type=str, default="test",
                        choices=["train", "val", "test", "all"])
    parser.add_argument("--n_neighbors", type=int, default=15)
    parser.add_argument("--min_dist", type=float, default=0.1)
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Subsample this many points for speed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--aggregate", type=str, default="ecg", choices=["ecg", "patient"],
                        help="Plot one point per ECG (default) or one point per patient")
    parser.add_argument("--metadata_csv", type=Path, default=None,
                        help="Metadata CSV aligned to embeddings rows (required for --aggregate patient)")
    parser.add_argument("--patient_col", type=str, default=None,
                        help="Patient id column in metadata CSV (required for --aggregate patient)")
    parser.add_argument("--patient_agg", type=str, default="mean", choices=["mean", "median", "last"],
                        help="How to aggregate multiple ECG embeddings per patient")
    parser.add_argument("--time_col", type=str, default="ecg_time",
                        help="Timestamp column in metadata (used when --patient_agg last)")
    args = parser.parse_args()

    try:
        import umap
    except ImportError:
        raise ImportError("Install umap-learn: pip install umap-learn")

    emb = np.load(args.emb_dir / "embeddings.npy")
    labels = np.load(args.emb_dir / "labels.npy")
    splits = np.load(args.emb_dir / "splits.npy", allow_pickle=True)

    # Load mace_types if available
    mace_types_path = args.emb_dir / "mace_types.npy"
    mace_types = None
    if mace_types_path.exists():
        mace_types = np.load(mace_types_path, allow_pickle=True)
        print("Using mace_types.npy for colouring")

    # Filter by split
    if args.split != "all":
        mask = splits == args.split
        emb = emb[mask]
        labels = labels[mask]
        if mace_types is not None:
            mace_types = mace_types[mask]
        print(f"Split '{args.split}': {emb.shape[0]} samples")
    else:
        print(f"All splits: {emb.shape[0]} samples")

    # Optional patient-level aggregation (mean embedding per patient)
    if args.aggregate == "patient":
        if args.metadata_csv is None or args.patient_col is None:
            raise ValueError("--metadata_csv and --patient_col are required when --aggregate patient")
        meta = pd.read_csv(args.metadata_csv)

        # metadata can be either full rows (all splits) or already split-specific rows
        if args.split != "all" and len(meta) == len(splits):
            meta = meta[mask].reset_index(drop=True)

        if len(meta) != len(emb):
            raise ValueError(
                f"Metadata rows ({len(meta)}) do not match filtered embeddings rows ({len(emb)})"
            )

        if args.patient_col not in meta.columns:
            raise ValueError(f"Column '{args.patient_col}' not found in {args.metadata_csv}")

        patient_ids = meta[args.patient_col].astype(str).to_numpy()

        if args.patient_agg == "last":
            tmp = pd.DataFrame({
                "pid": patient_ids,
                "idx": np.arange(len(meta), dtype=np.int64),
            })
            if args.time_col in meta.columns:
                t = pd.to_datetime(meta[args.time_col], errors="coerce")
                tmp["t"] = t.fillna(pd.Timestamp.min)
                tmp = tmp.sort_values(["pid", "t", "idx"])
            else:
                tmp = tmp.sort_values(["pid", "idx"])

            last_idx = tmp.groupby("pid", sort=False)["idx"].last().to_numpy()
            emb = emb[last_idx]
            labels = labels[last_idx]
            n_patients = len(last_idx)
        else:
            unique_ids, inverse = np.unique(patient_ids, return_inverse=True)
            emb_agg = np.zeros((len(unique_ids), emb.shape[1]), dtype=np.float32)
            lbl_agg = np.zeros(len(unique_ids), dtype=labels.dtype)

            for i in range(len(unique_ids)):
                m = inverse == i
                if args.patient_agg == "median":
                    emb_agg[i] = np.median(emb[m], axis=0)
                else:
                    emb_agg[i] = emb[m].mean(axis=0)
                lbl_agg[i] = labels[m].max()

            emb = emb_agg
            labels = lbl_agg
            n_patients = len(unique_ids)

        mace_types = None
        print(f"Aggregated to patient-level: {n_patients} patients ({args.patient_agg})")

    # Optional subsample (stratified by category)
    if args.max_samples and len(emb) > args.max_samples:
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(len(emb), size=args.max_samples, replace=False)
        emb = emb[idx]
        labels = labels[idx]
        if mace_types is not None:
            mace_types = mace_types[idx]
        print(f"Subsampled to {args.max_samples} samples")

    print(f"Running UMAP (n_neighbors={args.n_neighbors}, min_dist={args.min_dist})...")
    reducer = umap.UMAP(
        n_neighbors=args.n_neighbors,
        min_dist=args.min_dist,
        n_components=2,
        random_state=args.seed,
        verbose=True,
    )
    coords = reducer.fit_transform(emb)

    fig, ax = plt.subplots(figsize=(8, 7))

    if mace_types is not None:
        # ── coloured by MACE category ──────────────────────────────────────
        category_style = {
            "None":          ("#4878CF", "No MACE"),
            "AMI":           ("#D65F5F", "AMI"),
            "Stroke":        ("#E88C2A", "Stroke"),
            "AllCause_Death": ("#222222", "All-Cause Death"),
        }
        # Plot No-MACE first so it forms the background layer
        order = ["None", "AMI", "Stroke", "AllCause_Death"]
        for cat in order:
            color, label_str = category_style[cat]
            m = mace_types == cat
            if not m.any():
                continue
            alpha = 0.25 if cat == "None" else 0.65
            size  = 3    if cat == "None" else 10
            ax.scatter(
                coords[m, 0], coords[m, 1],
                c=color, label=f"{label_str} (n={m.sum()})",
                alpha=alpha, s=size, linewidths=0,
                zorder=1 if cat == "None" else 2,
            )
        title = f"UMAP of ECG embeddings — split: {args.split}\n(coloured by MACE type)"
    else:
        # ── fallback: binary MACE label ────────────────────────────────────
        colors = {0: "#1F4E79", 1: "#8B0000"}
        cnames = {0: "No MACE", 1: "MACE"}
        for lbl in [0, 1]:
            m = labels == lbl
            ax.scatter(
                coords[m, 0], coords[m, 1],
                c=colors[lbl], label=f"{cnames[lbl]} (n={m.sum()})",
                alpha=0.7, s=8, linewidths=0,
            )
        unit = "patient" if args.aggregate == "patient" else "ECG"
        title = f"UMAP of {unit} embeddings — split: {args.split}"

    ax.legend(markerscale=4, fontsize=11)
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.set_xticks([])
    ax.set_yticks([])
    plt.tight_layout()

    out = args.out or (args.emb_dir / f"umap_{args.split}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
