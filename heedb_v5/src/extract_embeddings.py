#!/usr/bin/env python3
"""Extract 768-dim ECG embeddings from the V5 finetuned model for MGH splits.

Outputs per split:
  <out_dir>/embeddings_{split}.npy  — float32 (N, 768)
  <out_dir>/labels_{split}.npy      — float32 (N,)

Usage:
  python heedb_v5/src/extract_embeddings.py \
    --checkpoint heedb_v5/checkpoints/finetune_heedb_cosine_v5/checkpoint_best.pt \
    --data-dir  heedb_v5/data/heedb_fairseq \
    --out-dir   heedb_v5/outputs/fusion_v5 \
    --splits    train val test
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "fairseq-signals"))

from fairseq_signals.data.ecg.raw_ecg_dataset import FileECGDataset  # noqa: E402
from fairseq_signals.models.classification.ecg_transformer_classifier import (  # noqa: E402
    ECGTransformerClassificationModel,
)
from omegaconf import OmegaConf  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Extract ECG embeddings from finetuned model")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-sample-size", type=int, default=2500)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Load model ──────────────────────────────────────────────────────────
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = state["cfg"]
    if isinstance(cfg, dict):
        cfg = OmegaConf.create(cfg)
    model_cfg = cfg.model
    model_cfg.model_path = None
    model_cfg.no_pretrained_weights = False

    model = ECGTransformerClassificationModel.build_model(model_cfg, task=None)
    model.load_state_dict(state["model"], strict=False)
    model = model.to(device)
    model.eval()
    print("Model loaded.")

    # ── Extract per split ───────────────────────────────────────────────────
    for split in args.splits:
        tsv_path = f"{args.data_dir}/{split}.tsv"
        label_path = f"{args.data_dir}/{split}_labels/y.npy"

        dataset = FileECGDataset(tsv_path, sample_rate=500, max_sample_size=args.max_sample_size)

        loader = DataLoader(
            dataset, batch_size=args.batch_size, shuffle=False, num_workers=4,
            collate_fn=dataset.collator, pin_memory=True,
        )

        all_emb = []

        with torch.no_grad():
            for batch_idx, batch in enumerate(loader):
                ecg = batch["net_input"]["source"].to(device)
                emb = model.encoder(ecg, features_only=True)["x"]
                emb = emb.mean(dim=1)  # mean pooling → (B, 768)

                all_emb.append(emb.cpu().numpy())

                if batch_idx % 100 == 0:
                    print(f"  [{split}] batch {batch_idx}: ~{len(all_emb) * args.batch_size:,} samples")

        embs = np.concatenate(all_emb, axis=0).astype(np.float32)

        # Load labels from pre-saved y.npy (aligns 1:1 with manifest order)
        labs = np.load(label_path).astype(np.float32).ravel()
        assert len(embs) == len(labs), (
            f"Size mismatch: {len(embs)} embeddings vs {len(labs)} labels for {split}"
        )

        np.save(out_dir / f"embeddings_{split}.npy", embs)
        np.save(out_dir / f"labels_{split}.npy", labs)

        print(f"  [{split}] Saved: {len(embs):,} embeddings, pos={int(labs.sum())} ({100 * labs.mean():.2f}%)")

    print("Done.")


if __name__ == "__main__":
    main()
