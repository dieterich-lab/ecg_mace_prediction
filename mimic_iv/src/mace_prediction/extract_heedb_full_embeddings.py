#!/usr/bin/env python3
"""Extract 768-d ECG embeddings for the HEEDB full cohort (8.44 M ECGs) into memmaps.

Why not `extract_embeddings.py`
-------------------------------
That script collects every batch into a Python list and `np.concatenate`s at the
end. For the full cohort that is ~18 GB of list + ~18 GB of concatenated array for
the train split alone, then a single 26 GB `embeddings.npy` for all splits. Here
we preallocate one memmap per split and write each batch straight into it, so peak
RAM is one batch and the on-disk footprint is exactly the array.

Files created (deliberately few):
    <out>/embeddings_{split}.npy   float32 (N, 768)   ~26 GB total
    <out>/logits_{split}.npy       float32 (N,)       ~34 MB total  (ECG-only arm)
    <out>/labels_{split}.npy       int8    (N,)        ~13 MB total
    <out>/splits_{split}.npy       str     (N,)        ~17 MB total
    <out>/extraction_summary.json

Preprocessing is NOT reimplemented: it builds the same `FileECGDataset` used by
`_extract_split` (sample_rate 500, max_sample_size 2500, normalize=True with the
run's train_stats mean.txt/std.txt, pad=False) and the same model loader
(`_load_model`) and pooling (`_mean_pool`). The full-cohort store uses the
fairseq-signals sharded layout, which `FileECGDataset` supports natively.

Resumable: an existing memmap of the right shape is not rewritten unless --force,
so a killed job can be restarted without losing completed splits.

Usage:
   python mimic_iv/src/mace_prediction/extract_heedb_full_embeddings.py \
     --checkpoint heedb_v5/checkpoints/finetune_heedb_cosine_v5_full12_1xh100/checkpoint_best.pt \
     --data_dir heedb_v5/data/heedb_fairseq_full \
     --out_dir  heedb_v5/data/embeddings_full12 --splits train val test
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[3]
for p in (ROOT / "fairseq-signals", ROOT / "mimic_iv/src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from fairseq_signals.data.ecg.raw_ecg_dataset import FileECGDataset  # noqa: E402
from extract_embeddings import _load_model, _mean_pool  # noqa: E402


def log(msg=""):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def expected_rows(data_dir: Path, split: str) -> int:
    """Row count from the label array — the authoritative N for this split."""
    return int(np.load(data_dir / f"{split}_labels" / "y.npy").shape[0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--data_dir", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--stats_dir", type=Path, default=None,
                    help="dir with mean.txt/std.txt; defaults to <data_dir>/train_stats. "
                         "Pass the encoder's own training stats when encoding a cohort "
                         "other than the one it was fitted on.")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--max_sample_size", type=int, default=2500)
    ap.add_argument("--batch_size", type=int, default=1024)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit_batches", type=int, default=0,
                    help="smoke test: stop after N batches (0 = all)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stats_dir = args.stats_dir or (args.data_dir / "train_stats")
    if not (stats_dir / "mean.txt").exists():
        raise FileNotFoundError(f"mean.txt not found in {stats_dir}")
    log(f"device={device}  checkpoint={args.checkpoint.name}  stats={stats_dir}")
    model = _load_model(args.checkpoint, device)
    model.eval()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {"checkpoint": str(args.checkpoint), "data_dir": str(args.data_dir),
                     "splits": {}}

    for split in args.splits:
        n = expected_rows(args.data_dir, split)
        emb_path = args.out_dir / f"embeddings_{split}.npy"
        lab_path = args.out_dir / f"labels_{split}.npy"
        spl_path = args.out_dir / f"splits_{split}.npy"

        # labels (write once)
        if not lab_path.exists() or args.force:
            y = np.load(args.data_dir / f"{split}_labels" / "y.npy").ravel()
            np.save(lab_path, y.astype(np.int8))
            np.save(spl_path, np.array([split] * len(y)))

        log_path = args.out_dir / f"logits_{split}.npy"

        if emb_path.exists() and not args.force:
            done = np.load(emb_path, mmap_mode="r")
            if done.shape == (n, 768) and log_path.exists():
                log(f"{split}: already complete ({n:,} x 768), skipping")
                summary["splits"][split] = {"n": n, "status": "skipped_existing"}
                continue
            log(f"{split}: existing {done.shape} != {(n, 768)} (or logits missing); rewriting")

        log(f"{split}: extracting {n:,} ECGs -> {emb_path.name}")
        out = np.lib.format.open_memmap(emb_path, mode="w+", dtype=np.float32,
                                        shape=(n, 768))
        # The classifier head rides along in the same forward pass, so the
        # full-cohort ECG-only comparator costs no extra GPU time (34 MB).
        lg = np.lib.format.open_memmap(log_path, mode="w+", dtype=np.float32,
                                       shape=(n,))
        dataset = FileECGDataset(
            manifest_path=str(args.data_dir / f"{split}.tsv"),
            sample_rate=500,
            max_sample_size=args.max_sample_size,
            min_sample_size=16,
            normalize=True,
            mean_path=str(stats_dir / "mean.txt"),
            std_path=str(stats_dir / "std.txt"),
            pad=False,
        )
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, collate_fn=dataset.collator)

        written, t0 = 0, time.time()
        with torch.no_grad():
            for i, batch in enumerate(loader):
                src = batch["net_input"]["source"].to(device, non_blocking=True)
                pm = batch["net_input"].get("padding_mask")
                if pm is not None:
                    pm = pm.to(device, non_blocking=True)
                res = model(source=src, padding_mask=pm)
                emb = _mean_pool(res["encoder_out"], res.get("padding_mask"))
                b = emb.shape[0]
                out[written:written + b] = emb.cpu().float().numpy()
                # binary logit from the same forward pass (ECG-only comparator)
                lg[written:written + b] = res["out"].float().view(-1).cpu().numpy()
                written += b
                if i % 50 == 0:
                    rate = written / max(time.time() - t0, 1e-6)
                    eta = (n - written) / max(rate, 1e-6) / 60
                    log(f"  {split}: {written:,}/{n:,} ({100*written/n:5.1f}%)  "
                        f"{rate:7.0f}/s  ETA {eta:6.1f} min")
                if args.limit_batches and i + 1 >= args.limit_batches:
                    log(f"  {split}: smoke-test stop after {args.limit_batches} batches")
                    break
        out.flush()
        del out
        lg.flush()
        del lg
        log(f"{split}: wrote {written:,} embeddings in {(time.time()-t0)/60:.1f} min")
        summary["splits"][split] = {"n": n, "written": written,
                                    "status": "ok" if written == n else "PARTIAL",
                                    "minutes": round((time.time() - t0) / 60, 1)}

    (args.out_dir / "extraction_summary.json").write_text(json.dumps(summary, indent=1))
    log(f"summary -> {args.out_dir/'extraction_summary.json'}")


if __name__ == "__main__":
    main()
