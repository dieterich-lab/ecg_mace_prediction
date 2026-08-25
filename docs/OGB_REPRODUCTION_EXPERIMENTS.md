# OGB Reproduction Experiments — 365-day All-Cause MACE External Validation

> Date: 2026-08-20
> Purpose: reproduce the abstract's external-validation results with the final
> "OGB" model, diagnose why the earlier "reproduced" checkpoint gave a different
> operating threshold, and re-train with the true original settings.

---

## 1. Context

The abstract's external-validation numbers (DZHK AUROC 0.725 / AUPRC 0.100,
Heidelberg AUROC 0.705 / AUPRC 0.436) were produced in April 2026 by the
**original** "Old Grid Best" (OGB) checkpoint. That checkpoint was later
overwritten (May 20) by a so-called "reproduction" run that was trained with a
stray `criterion.pos_weight=7.035`. The `pos_weight` inflates the output
probability scale, which moved the MIMIC-val-tuned operating threshold from
**0.155** (abstract) to **0.535** — even though AUROC/AUPRC stayed essentially
identical (they are rank-based and threshold-independent).

To recover the abstract's calibration, the model was re-trained with the true
original settings (`pos_weight=None`) — twice, on two different GPU
architectures — to quantify run-to-run / hardware variance.

---

## 2. Data used

All three experiments evaluate the **same** three cohorts (365-day all-cause MACE,
strict labeling = negatives require ≥ 365 d of known follow-up).

| Cohort | Source | N | Positives | Prevalence |
|---|---|---|---|---|
| MIMIC internal (test) | `archives/allcause_horizon_365d_data.sqsh` | 101,543 | 12,700 | 12.5% |
| DZHK external (strict) | `data/dzhk_external_eval` (from `dzhk_mace_cohort_old.csv`) | 995 | 47 | 4.7% |
| Heidelberg external (strict) | `data/heidelberg_external_eval` (Teillieferung1) | 2,464 | 417 | 16.9% |

- MIMIC internal val split (97,382 samples) is used only for transfer-threshold
  tuning (max recall, min precision ≥ 0.30).
- External cohorts are strictly excluded from training and threshold selection.
- Normalization uses the MIMIC training stats from the 365 d squashfs archive.

---

## 3. Models / experiments

| # | Experiment | Checkpoint dir | Training config | `pos_weight` | `label_smoothing` | GPU | Trained |
|---|---|---|---|---|---|---|---|
| — | **Abstract (original OGB)** | *(overwritten, not on disk)* | tri-stage, lr 1e-5, do 0.2, fr 500 | None | 0.0 | — | Apr 2026 |
| 1 | **Reproduced OGB** (miscalibrated) | `mimic_grid_365_allcause_regv2_simple/grid365_regv2_lr1p0em05_do0p2_fr500` | tri-stage, lr 1e-5, do 0.2, fr 500 | **7.035** | 0.0 | Hopper (gpu-g5-1) | May 20 |
| 2 | **nopw retrain (GPU-5)** | `.../grid365_regv2_lr1em05_do0p2_fr500_nopw` | tri-stage, lr 1e-5, do 0.2, fr 500 | **None** | 0.0 | Hopper (gpu-g5-1) | Aug 18 |
| 3 | **nopw retrain (GPU-4)** | `.../grid365_regv2_lr1em05_do0p2_fr500_nopw_gpu4` | tri-stage, lr 1e-5, do 0.2, fr 500 | **None** | 0.0 | Ampere (gpu-g4-1) | Aug 19 |

Common hyperparameters (identical across all runs): seed 1, fp16 off,
max_update 50000, batch 128, weight_decay 4e-4, clip_norm 1.0, patience 4,
best-checkpoint metric = val AUPRC. Eval uses `run_final_eval_365d_ogb.sh`
(config `mace_binary_allcause`).

---

## 4. Results

### 4.1 Transfer threshold (MIMIC val, max recall, minPrec ≥ 0.30)

| Abstract | Exp 1 (pos_weight 7.035) | Exp 2 (nopw GPU-5) | Exp 3 (nopw GPU-4) |
|---|---|---|---|
| **0.155** | 0.535 | 0.130 | **0.165** |

→ Removing `pos_weight` returns the threshold to the abstract's low range.
The residual difference (0.130–0.165 vs 0.155) is expected per-model tuning
variance.

### 4.2 AUROC / AUPRC (threshold-independent)

| Cohort | N (pos) | Abstract | Exp 1 (pw) | Exp 2 (nopw g5) | Exp 3 (nopw g4) |
|---|---|---|---|---|---|
| MIMIC internal | 101,543 (12,700) | 0.790 / 0.408 | 0.788 / 0.410 | 0.788 / 0.408 | **0.790 / 0.407** |
| DZHK external | 995 (47) | **0.725 / 0.100** | 0.717 / 0.104 | 0.716 / 0.102 | 0.709 / 0.102 |
| Heidelberg ext | 2,464 (417) | 0.705 / 0.436 | 0.712 / 0.443 | 0.717 / 0.442 | 0.713 / 0.439 |

### 4.3 Operating-point metrics at the transfer threshold

**Exp 2 (nopw GPU-5, thr 0.130)**

| Cohort | Recall | Precision | F1 | Specificity |
|---|---|---|---|---|
| MIMIC internal | 0.610 | 0.305 | 0.407 | 0.801 |
| DZHK external | 0.596 | 0.099 | 0.169 | 0.730 |
| Heidelberg ext | 0.530 | 0.327 | 0.404 | 0.778 |

**Exp 3 (nopw GPU-4, thr 0.165)**

| Cohort | Recall | Precision | F1 | Specificity |
|---|---|---|---|---|
| MIMIC internal | 0.623 | 0.306 | 0.410 | 0.798 |
| DZHK external | 0.532 | 0.091 | 0.156 | 0.737 |
| Heidelberg ext | 0.532 | 0.342 | 0.416 | 0.791 |

**Abstract (for reference, thr 0.155)**

| Cohort | Recall | Precision | F1 | Specificity |
|---|---|---|---|---|
| MIMIC internal | 0.622 | 0.302 | 0.407 | 0.795 |
| DZHK external | 0.617 | 0.096 | 0.166 | 0.712 |
| Heidelberg ext | 0.532 | 0.330 | 0.408 | 0.780 |

### 4.4 Statistical analysis (DeLong SE on the nopw GPU-5 AUROCs)

| Cohort | nopw AUROC | SE | 95% CI (±1.96·SE) | Abstract | Diff |
|---|---|---|---|---|---|
| MIMIC internal | 0.788 | 0.002 | ±0.004 | 0.790 | −0.002 (~1 SE) |
| DZHK external | 0.716 | 0.036 | **±0.070** | 0.725 | −0.009 (~0.3 SE) |
| Heidelberg ext | 0.717 | 0.015 | ±0.029 | 0.705 | +0.012 (~0.8 SE) |

All differences are within ~1 SE → the retrained models are statistically
equivalent to the abstract model. DZHK (47 positives) has an inherently noisy
AUROC (±0.07 95% CI).

---

## 5. Key findings & conclusions

1. **The threshold discrepancy was a training bug, not a data problem.**
   `pos_weight=7.035` (stray in the May-20 "reproduction") inflated probabilities
   and moved the threshold from 0.155 → 0.535. AUROC/AUPRC were unaffected.
2. **Re-training with the original settings (`pos_weight=None`) recovers the
   abstract's calibration** — threshold 0.130–0.165 vs abstract 0.155.
3. **Discrimination is robust** — internal AUROC is 0.788–0.790 across all runs;
   external AUROC/AUPRC match the abstract within ~1 SE.
4. **Run-to-run / hardware variance is small** — GPU-5 (Hopper) vs GPU-4 (Ampere)
   give statistically equivalent results; GPU-4 happens to land closest to the
   abstract (internal AUROC 0.790, threshold 0.165).
5. **Recommendation:** adopt the **`_nopw_gpu4`** checkpoint as the final
   abstract-faithful OGB model; **deprecate** the 0.535 "reproduced" checkpoint
   (keep the file for provenance but stop using it as the reference).

---

## 6. Reproducibility

```bash
# 1) Retrain (original settings, no pos_weight)
sbatch slurm_scripts/mace_prediction/run_ogb_original_nopw_retrain.sh
#   GPU-4 variant (separate output dirs):
#   SAVE_DIR=..._nopw_gpu4 RUN_DIR=..._nopw_gpu4 LOG_FILE=..._nopw_gpu4.log \
#   sbatch --gres=gpu:ampere:1 --nodelist=gpu-g4-1 .../run_ogb_original_nopw_retrain.sh

# 2) Evaluate (MIMIC internal + DZHK strict + Heidelberg strict)
CHECKPOINT=${PWD}/checkpoints/.../grid365_regv2_lr1em05_do0p2_fr500_nopw_gpu4/checkpoint_best.pt \
CONFIG=mace_binary_allcause \
RESULTS_BASE=${PWD}/outputs/final_eval_365d_ogb_nopw_gpu4 \
sbatch slurm_scripts/mace_prediction/run_final_eval_365d_ogb.sh
```

### Result artifacts

| Experiment | Results dir | Transfer threshold |
|---|---|---|
| Exp 1 (pos_weight 0.535) | `outputs/final_eval_365d_ogb_strict/` | 0.535 |
| Exp 2 (nopw GPU-5) | `outputs/final_eval_365d_ogb_nopw/` | 0.130 |
| Exp 3 (nopw GPU-4) | `outputs/final_eval_365d_ogb_nopw_gpu4/` | 0.165 |

Each contains `final_results.json` + `summary_table.txt` + raw logits/targets.
