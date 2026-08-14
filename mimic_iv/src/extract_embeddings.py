#!/usr/bin/env python3
"""Extract 768-dim ECG embeddings from a finetuned ECGTransformerClassificationModel.

Outputs:
  <out_dir>/embeddings.npy   - float32 array (N, 768)
  <out_dir>/labels.npy       - int array (N,)  1=MACE, 0=no MACE
  <out_dir>/splits.npy       - str array (N,)  'train'/'val'/'test'
  <out_dir>/mace_types.npy   - str array (N,)  MACE category per sample
                               (only if --metadata_dir and --cohort_csv are provided)

Usage:
  python mimic_iv/src/extract_embeddings.py \
    --checkpoint  checkpoints/<run>/checkpoint_best.pt \
    --data_dir    <sqsh_mount>/ \
    --stats_dir   <sqsh_mount>/train_stats \
    --out_dir     outputs/embeddings_ogb_365d \
    --metadata_dir <sqsh_mount> \
    --cohort_csv  data/.../mimic_iv_mace_allcause_cohort_365d.csv \
    --splits train val test \
    --max_sample_size 2500
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

# ── fairseq-signals bootstrap ──────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
FS_PATH = ROOT / "fairseq-signals"
if str(FS_PATH) not in sys.path:
    sys.path.insert(0, str(FS_PATH))

from fairseq_signals.data.ecg.raw_ecg_dataset import FileECGDataset  # noqa: E402
from fairseq_signals.models.classification.ecg_transformer_classifier import (  # noqa: E402
    ECGTransformerClassificationModel,
)


# ── helpers ────────────────────────────────────────────────────────────────

def _load_model(checkpoint_path: Path, device: torch.device) -> ECGTransformerClassificationModel:
    from omegaconf import OmegaConf, DictConfig

    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = state["cfg"]

    # cfg may be a plain dict or OmegaConf DictConfig depending on the torch version used to save
    if isinstance(cfg, dict):
        cfg = OmegaConf.create(cfg)

    model_cfg = cfg.model

    # Allow mutation regardless of struct flag
    if isinstance(model_cfg, DictConfig):
        OmegaConf.set_struct(model_cfg, False)

    # Don't re-load the pretrained backbone from disk; the full finetuned
    # weights are in the checkpoint state dict and will be loaded below.
    model_cfg.no_pretrained_weights = True

    model = ECGTransformerClassificationModel.build_model(model_cfg, task=None)
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    if missing:
        print(f"[WARNING] missing keys: {missing[:5]}{'...' if len(missing) > 5 else ''}")
    if unexpected:
        print(f"[WARNING] unexpected keys: {unexpected[:5]}{'...' if len(unexpected) > 5 else ''}")
    model.to(device)
    model.eval()
    return model


def _mean_pool(encoder_out: torch.Tensor, padding_mask: torch.Tensor | None) -> torch.Tensor:
    """Replicate the classifier's mean-pool logic → (B, D)."""
    x = encoder_out
    if padding_mask is not None and padding_mask.any():
        x = x.clone()
        x[padding_mask] = 0
    denom = (x != 0).sum(dim=1).clamp(min=1)
    return x.sum(dim=1) / denom


def _build_mace_type_lookup(cohort_csv: Path) -> dict[int, str]:
    """Build subject_id → mace_type dict from the cohort CSV.

    For subjects with multiple MACE admissions (different types) the most
    severe category wins: AllCause_Death > AMI > Stroke.
    """
    severity = {"AllCause_Death": 3, "AMI": 2, "Stroke": 1}

    df = pd.read_csv(cohort_csv, usecols=["subject_id", "mace_label", "mace_type"])
    mace_df = df[df["mace_label"] == 1].copy()

    def _primary(mace_type_str: str) -> str:
        """Reduce a pipe-separated mace_type to the single most severe category."""
        parts = [p.strip() for p in str(mace_type_str).split("|")]
        return max(parts, key=lambda p: severity.get(p, 0))

    mace_df["primary_type"] = mace_df["mace_type"].apply(_primary)

    lookup: dict[int, str] = {}
    for _, row in mace_df.iterrows():
        sid = int(row["subject_id"])
        new_sev = severity.get(row["primary_type"], 0)
        if sid not in lookup or new_sev > severity.get(lookup[sid], 0):
            lookup[sid] = row["primary_type"]
    return lookup


def _extract_split(
    model: ECGTransformerClassificationModel,
    data_dir: Path,
    stats_dir: Path,
    split: str,
    max_sample_size: int,
    device: torch.device,
    batch_size: int,
    metadata_dir: Path | None = None,
    mace_type_lookup: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    label_file = data_dir / f"{split}_labels" / "y.npy"
    manifest = data_dir / f"{split}.tsv"

    dataset = FileECGDataset(
        manifest_path=str(manifest),
        sample_rate=500,
        max_sample_size=max_sample_size,
        min_sample_size=16,
        normalize=True,
        mean_path=str(stats_dir / "mean.txt"),
        std_path=str(stats_dir / "std.txt"),
        pad=False,
    )

    labels = np.load(label_file)

    # Build per-sample mace_type array if metadata + lookup provided
    mace_types: np.ndarray | None = None
    if metadata_dir is not None and mace_type_lookup is not None:
        meta_path = metadata_dir / f"{split}_metadata.csv"
        if meta_path.exists():
            meta = pd.read_csv(meta_path, usecols=["subject_id"])
            # metadata rows align with manifest rows (and therefore labels)
            mace_types = np.array([
                mace_type_lookup.get(int(sid), "None")
                for sid in meta["subject_id"]
            ])
        else:
            print(f"[WARNING] metadata not found at {meta_path}, skipping mace_types")

    embeddings = []

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=dataset.collator,
    )

    with torch.no_grad():
        for batch in loader:
            source = batch["net_input"]["source"].to(device)
            padding_mask = batch["net_input"].get("padding_mask")
            if padding_mask is not None:
                padding_mask = padding_mask.to(device)

            res = model.encoder(source=source, padding_mask=padding_mask)
            emb = _mean_pool(res["x"], res.get("padding_mask"))  # (B, 768)
            embeddings.append(emb.cpu().float().numpy())

    return np.concatenate(embeddings, axis=0), labels, mace_types


# ── main ───────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--stats_dir", type=Path, default=None,
                        help="Directory with mean.txt/std.txt; defaults to data_dir/train_stats")
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--max_sample_size", type=int, default=5000)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--metadata_dir", type=Path, default=None,
                        help="Directory with {split}_metadata.csv (typically the squashfs mount root)")
    parser.add_argument("--cohort_csv", type=Path, default=None,
                        help="Cohort CSV with subject_id + mace_type columns for MACE-category labelling")
    args = parser.parse_args()

    stats_dir = args.stats_dir or (args.data_dir / "train_stats")
    if not (stats_dir / "mean.txt").exists():
        raise FileNotFoundError(f"mean.txt not found in {stats_dir}")

    device = torch.device(args.device)
    print(f"Loading model from {args.checkpoint} on {device}")
    model = _load_model(args.checkpoint, device)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Build mace_type lookup if cohort CSV provided
    mace_type_lookup = None
    if args.cohort_csv is not None:
        if not args.cohort_csv.exists():
            raise FileNotFoundError(f"cohort_csv not found: {args.cohort_csv}")
        print(f"Building MACE-type lookup from {args.cohort_csv}")
        mace_type_lookup = _build_mace_type_lookup(args.cohort_csv)
        print(f"  {len(mace_type_lookup)} MACE-positive subjects indexed")

    all_emb, all_labels, all_splits, all_mace_types = [], [], [], []
    for split in args.splits:
        print(f"Extracting {split}...")
        emb, labels, mace_types = _extract_split(
            model, args.data_dir, stats_dir, split,
            args.max_sample_size, device, args.batch_size,
            metadata_dir=args.metadata_dir,
            mace_type_lookup=mace_type_lookup,
        )
        print(f"  {split}: {emb.shape[0]} samples, embedding shape {emb.shape}")
        all_emb.append(emb)
        all_labels.append(labels)
        all_splits.extend([split] * len(labels))
        if mace_types is not None:
            all_mace_types.append(mace_types)

    all_emb = np.concatenate(all_emb, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    all_splits = np.array(all_splits)

    np.save(args.out_dir / "embeddings.npy", all_emb)
    np.save(args.out_dir / "labels.npy", all_labels)
    np.save(args.out_dir / "splits.npy", all_splits)
    print(f"Saved to {args.out_dir}: {all_emb.shape[0]} total samples")

    if all_mace_types:
        all_mace_types_arr = np.concatenate(all_mace_types, axis=0)
        np.save(args.out_dir / "mace_types.npy", all_mace_types_arr)
        from collections import Counter
        print("MACE-type distribution:", dict(Counter(all_mace_types_arr)))


if __name__ == "__main__":
    main()
