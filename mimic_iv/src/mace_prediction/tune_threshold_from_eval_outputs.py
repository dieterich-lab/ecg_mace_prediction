#!/usr/bin/env python3
"""
Tune decision threshold on the val set and report test-set metrics at the tuned threshold.

Usage:
    python tune_threshold_from_eval_outputs.py \
        --results-dir outputs/test_eval/some_eval \
        --tune-metric f1
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np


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


def metrics_at_threshold(p, y, thr):
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())

    precision   = tp / (tp + fp)       if (tp + fp) > 0           else 0.0
    recall      = tp / (tp + fn)       if (tp + fn) > 0           else 0.0
    specificity = tn / (tn + fp)       if (tn + fp) > 0           else 0.0
    f1          = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    acc         = (tp + tn) / max(1, len(y))

    return {
        "threshold":   float(thr),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "precision":   float(precision),
        "recall":      float(recall),
        "specificity": float(specificity),
        "f1":          float(f1),
        "accuracy":    float(acc),
    }


def choose_best(val_stats, tune_metric, min_precision=0.0):
    candidates = [s for s in val_stats if s["precision"] >= min_precision] if min_precision > 0 else val_stats
    if not candidates:
        print(f"WARNING: no threshold satisfies min_precision>={min_precision:.3f}, using all candidates")
        candidates = val_stats
    if tune_metric == "recall":
        return max(candidates, key=lambda x: (x["recall"], x["precision"], x["threshold"]))
    if tune_metric == "precision":
        return max(candidates, key=lambda x: (x["precision"], x["recall"], -x["threshold"]))
    # default: f1
    return max(candidates, key=lambda x: (x["f1"], x["recall"], -x["threshold"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--tune-metric", default="f1",
                        choices=["f1", "recall", "precision"])
    parser.add_argument("--min-precision", default=0.0, type=float,
                        help="Minimum acceptable precision when tuning for recall (ignored otherwise)")
    args = parser.parse_args()

    results_dir = args.results_dir.resolve()

    p_val, y_val   = load_blob(results_dir, "val")
    p_test, y_test = load_blob(results_dir, "test")

    thresholds = np.linspace(0.05, 0.95, 181)
    val_stats  = [metrics_at_threshold(p_val, y_val, t) for t in thresholds]
    best_val   = choose_best(val_stats, args.tune_metric, args.min_precision)

    best_thr  = best_val["threshold"]
    test_stats = metrics_at_threshold(p_test, y_test, best_thr)

    print(f"\nBest threshold (tuned on val by {args.tune_metric}): {best_thr:.4f}")
    print(f"  Val   — precision={best_val['precision']:.4f}  recall={best_val['recall']:.4f}"
          f"  specificity={best_val['specificity']:.4f}  f1={best_val['f1']:.4f}"
          f"  acc={best_val['accuracy']:.4f}"
          f"  TP={best_val['tp']}  TN={best_val['tn']}  FP={best_val['fp']}  FN={best_val['fn']}")
    print(f"  Test  — precision={test_stats['precision']:.4f}  recall={test_stats['recall']:.4f}"
          f"  specificity={test_stats['specificity']:.4f}  f1={test_stats['f1']:.4f}"
          f"  acc={test_stats['accuracy']:.4f}"
          f"  TP={test_stats['tp']}  TN={test_stats['tn']}  FP={test_stats['fp']}  FN={test_stats['fn']}")

    out = {
        "tune_metric":  args.tune_metric,
        "best_threshold": best_thr,
        "val_at_best":  best_val,
        "test_at_best": test_stats,
    }
    out_path = results_dir / f"threshold_tuning_{args.tune_metric}_minprec{args.min_precision:.2f}.json" \
               if args.min_precision > 0 else results_dir / f"threshold_tuning_{args.tune_metric}.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
