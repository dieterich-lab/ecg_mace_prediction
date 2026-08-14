#!/usr/bin/env python3
"""Identify and analyze the isolated No-MACE cluster in UMAP embeddings.

1. Re-run UMAP on test split (10K subsample), save coordinates
2. Use DBSCAN to find the isolated small cluster
3. Extract metadata + waveform samples for those ECGs
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--emb_dir", default="heedb_v5/outputs/fusion_v5")
    parser.add_argument("--data_dir", default="heedb_v5/data/heedb_fairseq")
    parser.add_argument("--split", default="test")
    parser.add_argument("--max_samples", type=int, default=10000)
    parser.add_argument("--out_dir", default="heedb_v5/outputs/fusion_v5/anomalous")
    args = parser.parse_args()

    emb_dir = Path(args.emb_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(42)

    # ── Load embeddings ──────────────────────────────────────────────────────
    emb = np.load(emb_dir / f"embeddings_{args.split}.npy")
    labs = np.load(emb_dir / f"labels_{args.split}.npy").ravel()
    meta = pd.read_csv(f"{args.data_dir}/{args.split}_metadata.csv")

    # Subsample
    rng = np.random.RandomState(42)
    all_idx = np.arange(len(emb))
    if args.max_samples and len(emb) > args.max_samples:
        sub_idx = rng.choice(len(emb), args.max_samples, replace=False)
    else:
        sub_idx = all_idx
    emb_sub = emb[sub_idx]
    labs_sub = labs[sub_idx]

    # ── UMAP ──────────────────────────────────────────────────────────────────
    import umap
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42, n_jobs=1)
    coords = reducer.fit_transform(emb_sub)
    np.save(out_dir / f"umap_coords_{args.split}.npy", coords)
    np.save(out_dir / f"umap_indices_{args.split}.npy", sub_idx)

    # ── Find isolated cluster with DBSCAN ────────────────────────────────────
    from sklearn.cluster import DBSCAN
    clusters = DBSCAN(eps=0.5, min_samples=3).fit_predict(coords)

    unique, counts = np.unique(clusters, return_counts=True)
    print("All clusters:")
    for cl, cnt in sorted(zip(unique, counts), key=lambda x: x[1]):
        mask = clusters == cl
        pos = labs_sub[mask].sum()
        label = "noise" if cl == -1 else f"cluster_{cl}"
        print(f"  {label:12s}: {cnt:5d} pts, MACE={int(pos)}/{cnt} ({100*pos/cnt:.1f}%)")

    # ── Pick the smallest non-noise cluster ──────────────────────────────────
    non_noise = [(cl, cnt) for cl, cnt in zip(unique, counts) if cl != -1]
    non_noise.sort(key=lambda x: x[1])
    anomalous_cl = non_noise[0][0]
    anomaly_mask = clusters == anomalous_cl

    n_anom = anomaly_mask.sum()
    anom_labs = labs_sub[anomaly_mask]
    anom_coords = coords[anomaly_mask]
    anom_orig_idx = sub_idx[anomaly_mask]  # back to original embedding index
    print(f"\nAnomalous cluster: {n_anom} pts, MACE={int(anom_labs.sum())}/{n_anom}")

    # ── Compute isolation metric ─────────────────────────────────────────────
    main_mask = ~anomaly_mask
    tree_main = cKDTree(coords[main_mask])
    dists_to_main, _ = tree_main.query(anom_coords, k=1)
    mean_dist = np.mean(np.linalg.norm(coords - coords.mean(0), axis=1))
    print(f"Mean distance to main cloud: {np.mean(dists_to_main):.3f} (vs overall spread {mean_dist:.3f})")

    # ── Extract metadata for anomalous ECGs ──────────────────────────────────
    anom_meta = meta.iloc[anom_orig_idx].copy()
    anom_meta["umap_x"] = anom_coords[:, 0]
    anom_meta["umap_y"] = anom_coords[:, 1]
    anom_meta.to_csv(out_dir / f"anomalous_{args.split}.csv", index=False)

    print(f"\nAnomalous ECG metadata ({n_anom} samples):")
    print(f"  BDSPPatientIDs: {list(anom_meta['BDSPPatientID'].unique())}")
    print(f"  Record stems:")
    for _, row in anom_meta.iterrows():
        print(f"    {row['record_stem']}")

    # ── Plot with anomalous cluster highlighted ──────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 8))
    # Main cloud
    ax.scatter(coords[main_mask, 0], coords[main_mask, 1],
               c=["#1f77b4" if l == 0 else "#d62728" for l in labs_sub[main_mask]],
               s=1, alpha=0.4, rasterized=True)
    # Anomalous cluster
    ax.scatter(anom_coords[:, 0], anom_coords[:, 1],
               c="lime", s=20, edgecolors="black", linewidth=0.5,
               label=f"Anomalous ({n_anom} pts)", zorder=5)

    ax.set_title(f"{args.split.upper()} — Anomalous Cluster Highlighted")
    ax.legend(markerscale=2)
    ax.set_xticks([]); ax.set_yticks([])
    fig.savefig(out_dir / f"umap_{args.split}_highlighted.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nPlot saved: {out_dir / f'umap_{args.split}_highlighted.png'}")

    # ── Extract waveform stats for anomalous ECGs ────────────────────────────
    print("\nWaveform stats for anomalous ECGs:")
    import wfdb
    for _, row in anom_meta.iterrows():
        try:
            sig, fields = wfdb.rdsamp(row["record_stem"])
            sig = np.asarray(sig, dtype=np.float32)
            print(f"  {row['record_stem'].split('/')[-1]}: "
                  f"shape={sig.shape}, fs={fields.get('fs')}, "
                  f"range=[{sig.min():.2f}, {sig.max():.2f}], "
                  f"duration={sig.shape[0]/fields.get('fs',500):.1f}s")
        except Exception as e:
            print(f"  {row['record_stem'].split('/')[-1]}: ERROR - {e}")

    print(f"\nAll outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
