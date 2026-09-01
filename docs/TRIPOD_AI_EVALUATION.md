# TRIPOD-AI Compliant Evaluation of 1-Year MACE Models

Status: **COMPLETE (binary-classification tasks)** · Updated: 2026-08-28

This document describes the final evaluation pipeline used to compare the
**MIMIC GPU4 ECG-FM model** vs. the **HEEDB rawnorm model** for 1-year
all-cause MACE prediction, across four cohorts (MIMIC, DZHK, Heidelberg,
Emory), following the TRIPOD-AI reporting guidelines for clinical prediction
models.

---

## 1. Goal

Produce the statistical analysis, figures, and explainability artifacts for a
top-tier clinical cardiology manuscript on 1-year Major Adverse Cardiovascular
Events (MACE = AMI [I21/I22], Stroke [I60–I64], all-cause death), with:

1. **Head-to-head** comparison of the two ECG foundation models under an
   **identical normalization scheme** and **identical fusion (777-dim)**.
2. A **MIMIC-only enhancement** with labs (785-dim) showing added value.
3. **External validation** on three independent cohorts (DZHK, Heidelberg,
   Emory) — ECG-only (no fusion performed externally by design).
4. **Subgroup fairness** (sex, age ≥ 65) using external demographics.

---

## 2. Methods

### 2.1 Unified ECG normalization (head-to-head requirement)

Both models now consume **raw-mV 10-second ECGs** normalized **at runtime**
with per-lead `(x − μ)/σ` using training-set per-lead statistics:

- MIMIC: `normalize=true` + `mean_path`/`std_path` = MIMIC train stats (12 values)
- HEEDB: `normalize=true` + HEEDB-raw stats (generated with `--no-zscore`
  population std in `prep_heedb_fairseq.py`)

This removes the prior mismatch (HEEDB used stored z-scores, MIMIC used raw
mV + runtime stats), so the AUROC comparison is fair.

### 2.2 Models

| Model | Checkpoint | Notes |
|---|---|---|
| MIMIC ECG-FM | `checkpoints/mimic_grid_365_allcause_regv2_simple/grid365_regv2_lr1em05_do0p2_fr500_nopw_gpu4/checkpoint_best.pt` | fine-tuned fairseq-signals |
| HEEDB rawnorm | `heedb_v5/checkpoints/finetune_heedb_cosine_v5_rawnorm/checkpoint_best.pt` | retrained with rawnorm (val AUPRC 0.4273 vs old 0.4241) |

### 2.3 Fusion design

- **Fusion (777)**: 768 ECG embeddings + age + sex + 7 ICD comorbidities
  (heart failure, CKD, diabetes, hypertension, prior MI, AFib, stroke) —
  identical for both models → **head-to-head**.
- **Fusion + labs (785)**: 777 + 8 labs (creatinine, hemoglobin, WBC,
  potassium, glucose, sodium, NT-proBNP, troponin T) — MIMIC-only enhancement.
- **No explicit missingness indicators**: LightGBM handles NaN internally
  (matches the original best LGBM 785-dim design).
- Fusion trained with LightGBM (`LGBMClassifier`, `scale_pos_weight`, early
  stopping on val). External cohorts use **ECG-only** predictions only.

### 2.4 Cohorts & external demographics

- Patient-level stratified split (train/val/test), no leakage.
- External demographics added to enable subgroup analysis:
  - DZHK: 100% coverage (joined on export/studien/zentrum/baseline date)
  - Heidelberg: 100% coverage (broad-consent export, deduped by pid)
  - Emory: 99.6% age coverage (row-aligned via sample_id)

---

## 3. Evaluation tasks

Runs on the `general` (CPU) SLURM partition. Each side (MIMIC, HEEDB)
produces `all_metrics.json` plus plots in `outputs/eval6_{mimic,heedb}/`.

| # | Task | Metric / Output | File |
|---|---|---|---|
| 1 | Bootstrap 95% CI | AUROC + AUPRC (1,000 resamples, seed 42) | `all_metrics.json` |
| 2 | DeLong test | ECG-only vs fusion, Sun & Xu covariance | `all_metrics.json` |
| 3 | Subgroup fairness | sex / age≥65 × model, AUROC/AUPRC CI (500 resamples) | `all_metrics.json` |
| 3b | Forest plot | subgroup AUROC forest, overall reference line | `forest_plot_fairness.png` |
| 4 | Calibration | Brier + 10-bin reliability diagram (fusion internal, ECG-only external) | `calibration_plots.png` |
| 5 | DCA | net benefit vs treat-all / treat-none (thresholds 0.01–0.50) | `dca_plots.png` |
| 6 | SHAP | top-20 bar (embeddings collapsed) + beeswarm (renamed features) | `shap_summary_plots.png`, `shap_summary_fusion_{side}.png` |
| 7 | Confusion matrices | F1-optimal threshold (dev cohort) applied to all cohorts | `supplementary_cms/*.png` |

### 3.1 F1-optimal thresholds (chosen on development cohort)

| Side | ECG-only | Fusion (777) | Fusion + labs (785) |
|---|---|---|---|
| MIMIC | 0.232 | 0.677 | 0.668 |
| HEEDB | 0.331 | 0.699 | — |

---

## 4. Reproduction (SLURM)

All runs are submitted via SLURM for reproducibility and tracking.

```bash
# 1. Build results_dfs.pkl (per side) + fusion models
sbatch slurm_scripts/mace_prediction/run_build_results_mimic.sh   # -> outputs/eval6_mimic/
sbatch slurm_scripts/mace_prediction/run_build_results_heedb.sh   # -> outputs/eval6_heedb/

# 2. Run the evaluation (both sides; ~25 min each)
sbatch slurm_scripts/mace_prediction/run_eval6_mimic.sh
sbatch slurm_scripts/mace_prediction/run_eval6_heedb.sh
```

HEEDB fusion prerequisites (before `run_build_results_heedb.sh`):

```bash
sbatch heedb_v5/slurm_scripts/run_prep_fusion_heedb_rawnorm.sh    # split rawnorm emb + train LGBM fusion
sbatch slurm_scripts/mace_prediction/run_submit_evals_heedb_rawnorm.sh  # ECG-only evals
```

Key scripts:
- `mimic_iv/src/mace_prediction/build_binary_results_dfs.py` — builds
  `results_dfs.pkl` (cohort → y_true, prob_ecg_only, prob_fusion,
  prob_fusion_labs, age, sex_binary), fusion models, SHAP feature matrices.
- `mimic_iv/src/mace_prediction/binary_evaluation.py` — the 7-task evaluator.
- `mimic_iv/src/mace_prediction/external_demographics.py` — external age/sex.

---

## 5. Key results

### 5.1 Internal (development) cohorts — Task 1 bootstrap CI

| Model | MIMIC AUROC [95% CI] | AUPRC [CI] | HEEDB AUROC [CI] | AUPRC [CI] |
|---|---|---|---|---|
| ECG-only | 0.7903 [0.786–0.795] | 0.4067 [0.398–0.416] | 0.8404 [0.837–0.843] | 0.4009 [0.393–0.409] |
| Fusion (777) | 0.8021 [0.798–0.806] | 0.4258 [0.417–0.435] | **0.8718** [0.869–0.874] | **0.4549** [0.446–0.463] |
| Fusion + labs (785) | **0.8201** [0.816–0.824] | **0.4654** [0.456–0.475] | — | — |

### 5.2 External cohorts (ECG-only)

| Cohort | MIMIC model AUROC | HEEDB model AUROC |
|---|---|---|
| DZHK | 0.7070 [0.626–0.778] | 0.7341 [0.650–0.807] |
| Heidelberg | 0.7126 [0.684–0.744] | 0.6194 [0.589–0.649] |
| Emory | 0.7745 [0.773–0.776] | 0.7783 [0.776–0.780] |

### 5.3 DeLong (ECG-only vs fusion)

- MIMIC: 0.790 → 0.802 (777) and → 0.820 (785); both p < 1e-5
- HEEDB: 0.840 → 0.872 (777); p < 1e-5

### 5.4 Calibration (Brier)

| Cohort | MIMIC | HEEDB |
|---|---|---|
| Internal fusion | 0.1669 | 0.1442 |
| DZHK (ECG-only) | 0.0651 | 0.0829 |
| Heidelberg (ECG-only) | 0.1230 | 0.1567 |
| Emory (ECG-only) | 0.0866 | 0.0948 |

### 5.5 Confusion matrices (F1-optimal threshold, Task 7)

| Side | Model | Sens | Spec | PPV | NPV | F1 |
|---|---|---|---|---|---|---|
| MIMIC | ECG-only | 0.514 | 0.869 | 0.359 | 0.926 | 0.423 |
| MIMIC | Fusion (777) | 0.478 | 0.898 | 0.401 | 0.923 | 0.436 |
| MIMIC | Fusion+labs (785) | 0.521 | 0.896 | 0.417 | 0.929 | 0.463 |
| HEEDB | ECG-only | 0.547 | 0.896 | 0.389 | 0.942 | 0.455 |
| HEEDB | Fusion (777) | 0.611 | 0.890 | 0.403 | 0.950 | 0.486 |

---

## 6. Outputs & artifacts

```
outputs/eval6_mimic/   outputs/eval6_heedb/
├── all_metrics.json               # all task numbers (7 tasks)
├── results_dfs.pkl                # per-cohort prediction DataFrames
├── fusion_model_{side}.pkl        # LightGBM fusion (SHAP)
├── X_fusion_{side}_test.npz       # feature matrix + feature_names (SHAP)
├── calibration_plots.png          # 4 panels (internal fusion + external ECG-only)
├── dca_plots.png                  # 4 panels
├── forest_plot_fairness.png       # subgroup AUROC forest
├── shap_summary_plots.png         # top-20 bar (embeddings collapsed)
├── shap_summary_fusion_{side}.png # beeswarm, publication-ready names
└── supplementary_cms/             # confusion matrices per cohort × model
```

---

## 7. Deferred / next steps (survival analysis)

Survival / time-to-event analyses are intentionally deferred:

- C-index (bootstrap 95% CI + paired bootstrap test vs ECG-only)
- Time-dependent AUROC (Day 1 → 365) via `sksurv.metrics.cumulative_dynamic_auc`
- 365-day calibration curve
- Integrated Gradients ECG saliency maps (`captum`, 1 GB model on GPU)

Prerequisites: install `sksurv` (+ `captum` for IG), add a `time_to_event`
(days) column to the build, and store raw ECG tensors (12 × 2500) for the
saliency task.

---

## 8. Known issues & fixes (this week)

- **External normalization**: DZHK/Heidelberg raw-mV understated with
  `normalize=false` → fixed with `normalize=true` + MIMIC stats.
- **Emory incremental write**: eval writes `outputs_test.npy` incrementally;
  reading before job completion gives wrong AUROC (0.21 → 0.77) — always wait
  for the SLURM job to finish.
- **DeLong bug**: covariance lacked the (n−1) denominator → inflated variance;
  fixed to Sun & Xu form, validated vs reference.
- **SHAP dimension crash**: X had missing-indicator columns (793) while SHAP
  assumed 777 → dropped `_missing` columns and saved `feature_names` in npz.
- **Heidelberg demographics**: initial file 84% coverage → switched to the
  broad-consent export (comma-separated, deduped) = 100%.
- **Emory join explosion**: duplicate (BDSPPatientID, ECGAcquisitionTime) keys →
  row-alignment by sample_id (0 failures).
