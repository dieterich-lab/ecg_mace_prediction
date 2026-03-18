#!/usr/bin/env python3
"""Compare two refined-model test evaluations and generate report visuals."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def _load_memmap_array(path: Path) -> np.ndarray:
    """Load fairseq memmap arrays saved with sidecar *_header.pkl metadata."""
    header_path = path.with_name(path.stem + "_header.pkl")
    with header_path.open("rb") as f:
        meta = pickle.load(f)

    arr = np.memmap(path, mode="r", shape=tuple(meta["shape"]), dtype=meta["dtype"])
    return np.asarray(arr)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _to_probabilities(scores: np.ndarray) -> np.ndarray:
    # If scores are logits, convert to probabilities for calibration and thresholded metrics.
    finite = np.isfinite(scores)
    if not np.all(finite):
        raise ValueError("Non-finite values found in model outputs.")
    if np.min(scores) < 0.0 or np.max(scores) > 1.0:
        return _sigmoid(scores)
    return scores


def _compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    y_pred = (y_prob >= threshold).astype(np.int32)
    return {
        "auprc": float(average_precision_score(y_true, y_prob)),
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "precision_at_0.5": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_at_0.5": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_at_0.5": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def _load_run(run_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    y = _load_memmap_array(run_dir / "targets_test.npy").reshape(-1)
    raw_scores = _load_memmap_array(run_dir / "outputs_test.npy").reshape(-1)
    y = y.astype(np.int32)
    probs = _to_probabilities(raw_scores.astype(np.float64))
    return y, probs


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare refined test-eval outputs and generate figures.")
    parser.add_argument("--run-a", required=True, type=Path, help="Path to first test_eval run folder")
    parser.add_argument("--run-b", required=True, type=Path, help="Path to second test_eval run folder")
    parser.add_argument("--name-a", default="refined_best", help="Display name for first run")
    parser.add_argument("--name-b", default="refined_second", help="Display name for second run")
    parser.add_argument("--out-dir", required=True, type=Path, help="Output directory for report files")
    parser.add_argument("--threshold", default=0.5, type=float, help="Decision threshold for confusion metrics")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    y_a, p_a = _load_run(args.run_a)
    y_b, p_b = _load_run(args.run_b)

    if y_a.shape != y_b.shape or not np.array_equal(y_a, y_b):
        raise ValueError("Targets differ between runs; cannot do direct paired comparison.")

    y_true = y_a

    rows = []
    rows.append({"run": args.name_a, **_compute_metrics(y_true, p_a, args.threshold)})
    rows.append({"run": args.name_b, **_compute_metrics(y_true, p_b, args.threshold)})
    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(args.out_dir / "metrics_comparison.csv", index=False)

    # ROC plot
    fpr_a, tpr_a, _ = roc_curve(y_true, p_a)
    fpr_b, tpr_b, _ = roc_curve(y_true, p_b)
    plt.figure(figsize=(7, 6))
    plt.plot(fpr_a, tpr_a, label=f"{args.name_a} (AUROC={roc_auc_score(y_true, p_a):.3f})")
    plt.plot(fpr_b, tpr_b, label=f"{args.name_b} (AUROC={roc_auc_score(y_true, p_b):.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve (Test Set)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(args.out_dir / "roc_curve_comparison.png", dpi=220)
    plt.close()

    # PR plot
    prec_a, rec_a, _ = precision_recall_curve(y_true, p_a)
    prec_b, rec_b, _ = precision_recall_curve(y_true, p_b)
    plt.figure(figsize=(7, 6))
    plt.plot(rec_a, prec_a, label=f"{args.name_a} (AUPRC={average_precision_score(y_true, p_a):.3f})")
    plt.plot(rec_b, prec_b, label=f"{args.name_b} (AUPRC={average_precision_score(y_true, p_b):.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve (Test Set)")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(args.out_dir / "pr_curve_comparison.png", dpi=220)
    plt.close()

    # Calibration plot
    frac_pos_a, mean_pred_a = calibration_curve(y_true, p_a, n_bins=10, strategy="quantile")
    frac_pos_b, mean_pred_b = calibration_curve(y_true, p_b, n_bins=10, strategy="quantile")
    plt.figure(figsize=(7, 6))
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Perfect calibration")
    plt.plot(mean_pred_a, frac_pos_a, marker="o", label=args.name_a)
    plt.plot(mean_pred_b, frac_pos_b, marker="o", label=args.name_b)
    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Observed Fraction Positive")
    plt.title("Calibration Curve (Test Set)")
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(args.out_dir / "calibration_curve_comparison.png", dpi=220)
    plt.close()

    # Confusion matrices at fixed threshold
    yhat_a = (p_a >= args.threshold).astype(np.int32)
    yhat_b = (p_b >= args.threshold).astype(np.int32)
    cm_a = confusion_matrix(y_true, yhat_a)
    cm_b = confusion_matrix(y_true, yhat_b)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    ConfusionMatrixDisplay(cm_a).plot(ax=axes[0], colorbar=False)
    axes[0].set_title(f"{args.name_a} @ {args.threshold:.2f}")
    ConfusionMatrixDisplay(cm_b).plot(ax=axes[1], colorbar=False)
    axes[1].set_title(f"{args.name_b} @ {args.threshold:.2f}")
    fig.suptitle("Confusion Matrices (Test Set)")
    plt.tight_layout()
    plt.savefig(args.out_dir / "confusion_matrix_comparison.png", dpi=220)
    plt.close(fig)

    # Score distribution plot
    plt.figure(figsize=(8, 5))
    plt.hist(p_a, bins=50, alpha=0.45, label=args.name_a, density=True)
    plt.hist(p_b, bins=50, alpha=0.45, label=args.name_b, density=True)
    plt.xlabel("Predicted Probability")
    plt.ylabel("Density")
    plt.title("Score Distribution (Test Set)")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(args.out_dir / "score_distribution_comparison.png", dpi=220)
    plt.close()

    # Lightweight markdown summary
    summary_md = ["# Refined Model Test Comparison", "", metrics_df.to_markdown(index=False)]
    (args.out_dir / "summary.md").write_text("\n".join(summary_md), encoding="utf-8")

    print(f"Saved report files under: {args.out_dir}")
    print(metrics_df)


if __name__ == "__main__":
    main()
