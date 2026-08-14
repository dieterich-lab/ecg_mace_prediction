#!/usr/bin/env python3
"""Analyze Heidelberg external validation results and compare with MIMIC internal
and DZHK external validation.

Produces:
  - pr_curves_all_cohorts.png/pdf         — PR curves (3 datasets × 2 models)
  - auroc_auprc_barplot_all_cohorts.png   — AUROC/AUPRC bar chart
  - summary_table.txt                     — redmine-style table
"""

import argparse
import json
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

# ---------------------------------------------------------------------------
# Thresholds from MIMIC validation (transferred directly)
# ---------------------------------------------------------------------------
OGB_THRESHOLD = 0.155   # tuned on MIMIC val (max recall, minPrec=0.30)
GRIDE_THRESHOLD = 0.645  # tuned on MIMIC val (max recall, minPrec=0.35)

# MIMIC internal test metrics (from previous evaluation — hard-coded reference)
MIMIC_INTERNAL = {
    "OGB": {
        "N": 101543, "prevalence": 0.125,
        "auroc": 0.790, "auprc": 0.408,
        "recall": 0.622, "precision": 0.302,
        "specificity": 0.795, "f1": 0.407,
    },
    "GridE": {
        "N": 101543, "prevalence": 0.125,
        "auroc": 0.773, "auprc": 0.388,
        "recall": 0.452, "precision": 0.362,
        "specificity": 0.886, "f1": 0.402,
    },
}

# DZHK external metrics (from previous evaluation — hard-coded reference)
DZHK_EXTERNAL = {
    "OGB": {
        "N": 995, "prevalence": 0.04724,
        "auroc": 0.725, "auprc": 0.100,
        "recall": 0.617, "precision": 0.096,
        "specificity": 0.712, "f1": 0.166,
    },
    "GridE": {
        "N": 995, "prevalence": 0.04724,
        "auroc": 0.696, "auprc": 0.085,
        "recall": 0.340, "precision": 0.100,
        "specificity": 0.848, "f1": 0.155,
    },
}


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x.astype(np.float64)))


def _load_eval_outputs(eval_dir: str, split: str = "test"):
    """Load fairseq-signals eval outputs (raw binary + header pickle)."""
    out_path = os.path.join(eval_dir, f"outputs_{split}.npy")
    tgt_path = os.path.join(eval_dir, f"targets_{split}.npy")
    out_hdr  = os.path.join(eval_dir, f"outputs_{split}_header.pkl")
    tgt_hdr  = os.path.join(eval_dir, f"targets_{split}_header.pkl")
    with open(out_hdr, "rb") as f:
        oh = pickle.load(f)
    with open(tgt_hdr, "rb") as f:
        th = pickle.load(f)
    logits = np.fromfile(out_path, dtype=np.dtype(oh["dtype"])).reshape(oh["shape"]).reshape(-1)
    targets = np.fromfile(tgt_path, dtype=np.dtype(th["dtype"])).reshape(th["shape"]).reshape(-1).astype(int)
    return logits, targets


def compute_metrics(outputs_path: str, targets_path: str, threshold: float) -> dict:
    # outputs_path is the directory containing the eval outputs
    eval_dir = os.path.dirname(outputs_path)
    logits, targets = _load_eval_outputs(eval_dir)
    probs = sigmoid(logits)

    auroc = float(roc_auc_score(targets, probs))
    auprc = float(average_precision_score(targets, probs))

    preds = (probs >= threshold).astype(int)
    tp = int(((preds == 1) & (targets == 1)).sum())
    fp = int(((preds == 1) & (targets == 0)).sum())
    fn = int(((preds == 0) & (targets == 1)).sum())
    tn = int(((preds == 0) & (targets == 0)).sum())

    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    n_pos = int(targets.sum())
    n_total = len(targets)
    prevalence = n_pos / n_total

    return {
        "N": n_total,
        "prevalence": prevalence,
        "n_pos": n_pos,
        "n_neg": n_total - n_pos,
        "auroc": auroc,
        "auprc": auprc,
        "recall": recall,
        "precision": precision,
        "specificity": specificity,
        "f1": f1,
        "probs": probs,
        "targets": targets,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-base", required=True)
    parser.add_argument("--ogb-eval-dir", required=True)
    parser.add_argument("--gride-eval-dir", required=True)
    parser.add_argument("--heidelberg-data", required=True)
    parser.add_argument("--dzhk-eval-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Load and compute Heidelberg metrics
    # ------------------------------------------------------------------
    print("Computing Heidelberg metrics ...")
    heidelberg_ogb = compute_metrics(
        os.path.join(args.ogb_eval_dir, "outputs_test.npy"),
        os.path.join(args.ogb_eval_dir, "targets_test.npy"),
        OGB_THRESHOLD,
    )
    heidelberg_gride = compute_metrics(
        os.path.join(args.gride_eval_dir, "outputs_test.npy"),
        os.path.join(args.gride_eval_dir, "targets_test.npy"),
        GRIDE_THRESHOLD,
    )

    print(f"  OGB  — AUROC: {heidelberg_ogb['auroc']:.3f}  AUPRC: {heidelberg_ogb['auprc']:.3f}")
    print(f"  GridE — AUROC: {heidelberg_gride['auroc']:.3f}  AUPRC: {heidelberg_gride['auprc']:.3f}")

    # Also load DZHK eval outputs for PR curves
    dzhk_ogb_logits, dzhk_ogb_targets = _load_eval_outputs(
        os.path.join(args.dzhk_eval_dir, "dzhk_ext_eval_oldbest"))
    dzhk_ogb_probs = sigmoid(dzhk_ogb_logits)
    dzhk_gride_logits, dzhk_gride_targets = _load_eval_outputs(
        os.path.join(args.dzhk_eval_dir, "dzhk_ext_eval_gridE"))
    dzhk_gride_probs = sigmoid(dzhk_gride_logits)

    # ------------------------------------------------------------------
    # PR-curve plot — 3 datasets × 2 models
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("PR Curves — MIMIC (internal) vs DZHK vs Heidelberg", fontsize=13)

    datasets = [
        ("MIMIC internal test", None, None, None, None),       # reference from hard-coded
    ]

    colours_ogb = "#1f77b4"
    colours_gride = "#ff7f0e"

    def _plot_pr(ax, probs, targets, label, colour, linestyle="-", threshold=None, marker="D"):
        precision, recall, thresholds = precision_recall_curve(targets, probs)
        auprc = average_precision_score(targets, probs)
        ax.plot(recall, precision, color=colour, linestyle=linestyle,
                linewidth=1.8, label=f"{label} (AUPRC={auprc:.3f})")
        # Mark operating point
        if threshold is not None:
            preds = (probs >= threshold).astype(int)
            tp = ((preds == 1) & (targets == 1)).sum()
            fp = ((preds == 1) & (targets == 0)).sum()
            fn = ((preds == 0) & (targets == 1)).sum()
            rec_pt = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            prec_pt = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            ax.scatter([rec_pt], [prec_pt], color=colour, marker=marker, s=80, zorder=5)
        baseline = targets.mean()
        ax.axhline(baseline, color="grey", linestyle="--", linewidth=0.8, alpha=0.6)

    # Panel 0: MIMIC — use hard-coded reference, no prob arrays available
    axes[0].set_title("MIMIC internal test\n(N=101,543, prev=12.5%)", fontsize=10)
    # Draw placeholder markers for AUPRC reference
    axes[0].text(0.5, 0.6, f"OGB AUPRC = 0.408", ha="center", fontsize=10,
                 color=colours_ogb, transform=axes[0].transAxes)
    axes[0].text(0.5, 0.5, f"Grid E AUPRC = 0.388", ha="center", fontsize=10,
                 color=colours_gride, transform=axes[0].transAxes)
    axes[0].text(0.5, 0.35, "(PR curves from training eval\nnot stored here)", ha="center",
                 fontsize=8, color="grey", transform=axes[0].transAxes)
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_xlim([0, 1]); axes[0].set_ylim([0, 1])
    axes[0].grid(True, alpha=0.3)
    axes[0].axhline(0.125, color="grey", linestyle="--", linewidth=0.8, alpha=0.6,
                    label="Random baseline (12.5%)")
    axes[0].legend(fontsize=8)

    # Panel 1: DZHK
    axes[1].set_title(
        f"DZHK external (N={len(dzhk_ogb_targets)}, "
        f"prev={dzhk_ogb_targets.mean()*100:.1f}%)", fontsize=10
    )
    _plot_pr(axes[1], dzhk_ogb_probs, dzhk_ogb_targets, "Old Grid Best", colours_ogb,
             threshold=OGB_THRESHOLD)
    _plot_pr(axes[1], dzhk_gride_probs, dzhk_gride_targets, "Grid E", colours_gride,
             linestyle="--", threshold=GRIDE_THRESHOLD)
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_xlim([0, 1]); axes[1].set_ylim([0, 1])
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    # Panel 2: Heidelberg
    axes[2].set_title(
        f"Heidelberg external (N={heidelberg_ogb['N']}, "
        f"prev={heidelberg_ogb['prevalence']*100:.1f}%)", fontsize=10
    )
    _plot_pr(axes[2], heidelberg_ogb["probs"], heidelberg_ogb["targets"],
             "Old Grid Best", colours_ogb, threshold=OGB_THRESHOLD)
    _plot_pr(axes[2], heidelberg_gride["probs"], heidelberg_gride["targets"],
             "Grid E", colours_gride, linestyle="--", threshold=GRIDE_THRESHOLD)
    axes[2].set_xlabel("Recall")
    axes[2].set_ylabel("Precision")
    axes[2].set_xlim([0, 1]); axes[2].set_ylim([0, 1])
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        out = os.path.join(args.output_dir, f"pr_curves_all_cohorts.{ext}")
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"  Saved: {out}")
    plt.close(fig)

    # ------------------------------------------------------------------
    # AUROC + AUPRC bar chart
    # ------------------------------------------------------------------
    datasets_labels = ["MIMIC\ninternal", "DZHK\nexternal", "Heidelberg\nexternal"]
    ogb_aurocs = [MIMIC_INTERNAL["OGB"]["auroc"], DZHK_EXTERNAL["OGB"]["auroc"],
                  heidelberg_ogb["auroc"]]
    gride_aurocs = [MIMIC_INTERNAL["GridE"]["auroc"], DZHK_EXTERNAL["GridE"]["auroc"],
                    heidelberg_gride["auroc"]]
    ogb_auprcs = [MIMIC_INTERNAL["OGB"]["auprc"], DZHK_EXTERNAL["OGB"]["auprc"],
                  heidelberg_ogb["auprc"]]
    gride_auprcs = [MIMIC_INTERNAL["GridE"]["auprc"], DZHK_EXTERNAL["GridE"]["auprc"],
                    heidelberg_gride["auprc"]]
    prevalences = [0.125, 0.04724, heidelberg_ogb["prevalence"]]

    x = np.arange(len(datasets_labels))
    width = 0.35

    fig2, (ax_roc, ax_prc) = plt.subplots(1, 2, figsize=(12, 5))
    fig2.suptitle("AUROC and AUPRC — Internal vs External Validation", fontsize=13)

    ax_roc.bar(x - width/2, ogb_aurocs, width, label="Old Grid Best", color=colours_ogb, alpha=0.85)
    ax_roc.bar(x + width/2, gride_aurocs, width, label="Grid E", color=colours_gride, alpha=0.85)
    ax_roc.axhline(0.5, color="grey", linestyle="--", linewidth=0.8, alpha=0.6, label="Random")
    ax_roc.set_xticks(x); ax_roc.set_xticklabels(datasets_labels, fontsize=10)
    ax_roc.set_ylim([0.4, 0.85])
    ax_roc.set_ylabel("AUROC")
    ax_roc.set_title("AUROC")
    for i, (v1, v2) in enumerate(zip(ogb_aurocs, gride_aurocs)):
        ax_roc.text(i - width/2, v1 + 0.004, f"{v1:.3f}", ha="center", va="bottom", fontsize=9)
        ax_roc.text(i + width/2, v2 + 0.004, f"{v2:.3f}", ha="center", va="bottom", fontsize=9)
    ax_roc.legend(fontsize=9)
    ax_roc.grid(True, axis="y", alpha=0.3)

    ax_prc.bar(x - width/2, ogb_auprcs, width, label="Old Grid Best", color=colours_ogb, alpha=0.85)
    ax_prc.bar(x + width/2, gride_auprcs, width, label="Grid E", color=colours_gride, alpha=0.85)
    ax_prc.bar(x, prevalences, 0.08, label="Random baseline (prevalence)",
               color="grey", alpha=0.5, zorder=3)
    ax_prc.set_xticks(x); ax_prc.set_xticklabels(datasets_labels, fontsize=10)
    ax_prc.set_ylim([0, 0.48])
    ax_prc.set_ylabel("AUPRC")
    ax_prc.set_title("AUPRC (with random baseline)")
    for i, (v1, v2) in enumerate(zip(ogb_auprcs, gride_auprcs)):
        ax_prc.text(i - width/2, v1 + 0.004, f"{v1:.3f}", ha="center", va="bottom", fontsize=9)
        ax_prc.text(i + width/2, v2 + 0.004, f"{v2:.3f}", ha="center", va="bottom", fontsize=9)
    ax_prc.legend(fontsize=9)
    ax_prc.grid(True, axis="y", alpha=0.3)

    fig2.tight_layout()
    for ext in ("png", "pdf"):
        out = os.path.join(args.output_dir, f"auroc_auprc_barplot_all_cohorts.{ext}")
        fig2.savefig(out, dpi=150, bbox_inches="tight")
        print(f"  Saved: {out}")
    plt.close(fig2)

    # ------------------------------------------------------------------
    # Summary table
    # ------------------------------------------------------------------
    def _row(model_label, dataset_label, m):
        baseline = m["prevalence"]
        auprc_rel = m["auprc"] / baseline if baseline > 0 else 0.0
        return (
            f"| *{model_label}* | {dataset_label} "
            f"| {m['N']:,} | {m['prevalence']*100:.1f}% "
            f"| {m['auroc']:.3f} | {m['auprc']:.3f} | {auprc_rel:.2f}× "
            f"| {m['recall']:.3f} | {m['precision']:.3f} "
            f"| {m['specificity']:.3f} | {m['f1']:.3f} |"
        )

    h_ogb_line = _row("Old Grid Best", "Heidelberg external",
                       {**heidelberg_ogb})
    h_gride_line = _row("Grid E", "Heidelberg external",
                         {**heidelberg_gride})

    summary = f"""h2. External Validation Summary — 365-day All-Cause MACE Prediction (Updated with Heidelberg)

h3. Model configurations

|_.  |_. Old Grid Best |_. Grid E |
| LR scheduler | Tri-stage | Cosine |
| pos_weight | None | 7.035 |
| label_smoothing | 0.05 | 0.05 |
| dropout | 0.20 | 0.08 |
| freeze_updates | 500 | 2000 |
| Tuned threshold (MIMIC val) | 0.155 (max recall, minPrec=0.30) | 0.645 (max recall, minPrec=0.35) |

h3. Performance table

|_.  |_. Dataset |_. N |_. Prevalence |_. AUROC |_. AUPRC |_. AUPRC / baseline |_. Recall |_. Precision |_. Specificity |_. F1 |
| *Old Grid Best* | MIMIC internal test | 101,543 | 12.5% | *0.790* | *0.408* | 3.26× | 0.622 | 0.302 | 0.795 | 0.407 |
| *Old Grid Best* | DZHK external | 995 | 4.7% | *0.725* | *0.100* | 2.12× | 0.617 | 0.096 | 0.712 | 0.166 |
{h_ogb_line}
| Grid E | MIMIC internal test | 101,543 | 12.5% | 0.773 | 0.388 | 3.10× | 0.452 | 0.362 | 0.886 | 0.402 |
| Grid E | DZHK external | 995 | 4.7% | 0.696 | 0.085 | 1.79× | 0.340 | 0.100 | 0.848 | 0.155 |
{h_gride_line}

Notes:
* Recall/Precision/Spec/F1 reported at the MIMIC-tuned threshold transferred directly (no recalibration).
* AUPRC/baseline = AUPRC / prevalence; allows prevalence-adjusted comparison across cohorts.
* DZHK: N=995 (47 positive, 948 negative). Heidelberg: N={heidelberg_ogb['N']:,} ({heidelberg_ogb['n_pos']} positive, {heidelberg_ogb['n_neg']} negative).
* Heidelberg data cutoff: 2026-03-30. Follow-up ≥365d required for label=0 assignment.
* Both models trained on MIMIC-IV; no external cohort samples used in training or threshold tuning.

h3. Heidelberg cohort breakdown (positives)

* AMI (I21/I22): 255.  Stroke (I60–I64): 48.  All-cause death: 114.
* 596 patients excluded (insufficient follow-up AND no MACE event).

h3. Plots

* pr_curves_all_cohorts.pdf    — PR curves for both models across all three datasets
* auroc_auprc_barplot_all_cohorts.pdf — AUROC and AUPRC bar chart

h3. Key findings

* OGB AUROC on Heidelberg: {heidelberg_ogb['auroc']:.3f}  (MIMIC: 0.790, DZHK: 0.725)
* OGB AUPRC on Heidelberg: {heidelberg_ogb['auprc']:.3f}  (rel: {heidelberg_ogb['auprc']/heidelberg_ogb['prevalence']:.2f}x vs baseline {heidelberg_ogb['prevalence']*100:.1f}%)
* Grid E AUROC on Heidelberg: {heidelberg_gride['auroc']:.3f}
* Grid E AUPRC on Heidelberg: {heidelberg_gride['auprc']:.3f}  (rel: {heidelberg_gride['auprc']/heidelberg_gride['prevalence']:.2f}x)
"""

    summary_path = os.path.join(args.output_dir, "redmine_summary.txt")
    with open(summary_path, "w") as f:
        f.write(summary)
    print(f"\nSummary written: {summary_path}")
    print(summary)

    # Save JSON for programmatic use
    results_json = {
        "heidelberg": {
            "OGB": {k: v for k, v in heidelberg_ogb.items()
                    if not isinstance(v, np.ndarray)},
            "GridE": {k: v for k, v in heidelberg_gride.items()
                      if not isinstance(v, np.ndarray)},
        }
    }
    with open(os.path.join(args.output_dir, "heidelberg_results.json"), "w") as f:
        json.dump(results_json, f, indent=2)


if __name__ == "__main__":
    main()
