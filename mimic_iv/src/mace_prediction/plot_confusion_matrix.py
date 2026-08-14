#!/usr/bin/env python3
"""
Plot a confusion matrix from hydra_validate extracted outputs.

Usage:
    python plot_confusion_matrix.py \
        --results-dir outputs/test_eval/some_eval \
        --split test \
        --threshold 0.5 \
        --output outputs/test_eval/some_eval/confusion_matrix.png
"""
import argparse
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


def load_blob(results_dir: Path, split: str):
    out_path = results_dir / f"outputs_{split}.npy"
    tgt_path = results_dir / f"targets_{split}.npy"
    out_hdr  = results_dir / f"outputs_{split}_header.pkl"
    tgt_hdr  = results_dir / f"targets_{split}_header.pkl"

    with open(out_hdr, "rb") as f:
        oh = pickle.load(f)
    with open(tgt_hdr, "rb") as f:
        th = pickle.load(f)

    logits = np.fromfile(out_path, dtype=np.dtype(oh["dtype"])).reshape(oh["shape"]).reshape(-1)
    y      = np.fromfile(tgt_path, dtype=np.dtype(th["dtype"])).reshape(th["shape"]).reshape(-1).astype(int)
    probs  = 1.0 / (1.0 + np.exp(-logits))
    return probs, y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--split",       default="test")
    parser.add_argument("--threshold",   default=0.5, type=float)
    parser.add_argument("--output",      default=None, type=Path,
                        help="Output PNG path. Defaults to <results-dir>/confusion_matrix_<split>.png")
    parser.add_argument("--title",       default=None,
                        help="Plot title. Derived from results-dir name if not set.")
    args = parser.parse_args()

    results_dir = args.results_dir.resolve()
    out_path    = args.output or results_dir / f"confusion_matrix_{args.split}.png"
    title       = args.title  or results_dir.name

    probs, y = load_blob(results_dir, args.split)
    preds    = (probs >= args.threshold).astype(int)

    cm = confusion_matrix(y, preds)
    tn, fp, fn, tp = cm.ravel()
    n_pos  = int(y.sum())
    n_neg  = len(y) - n_pos
    total  = len(y)

    precision   = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall      = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1          = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    acc         = (tp + tn) / total

    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No MACE", "MACE"])
    disp.plot(ax=ax, colorbar=True, cmap="Blues", values_format="d")

    subtitle = (
        f"threshold={args.threshold:.2f}  |  N={total} (pos={n_pos}, neg={n_neg})\n"
        f"Precision={precision:.3f}  Recall={recall:.3f}  Specificity={specificity:.3f}  F1={f1:.3f}  Acc={acc:.3f}"
    )
    ax.set_title(f"{title}\n{subtitle}", fontsize=9, pad=10)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {out_path}")
    print(f"  TP={tp}  TN={tn}  FP={fp}  FN={fn}")
    print(f"  Precision={precision:.4f}  Recall={recall:.4f}  Specificity={specificity:.4f}  F1={f1:.4f}")


if __name__ == "__main__":
    main()
