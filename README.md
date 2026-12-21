# ECG MACE Prediction

Prediction of one-year major adverse cardiovascular events (MACE) from the 12-lead ECG with an ECG foundation
model (ECG-FM), alone and combined with routine electronic health record (EHR) data.

## Overview

- **Outcome:** first MACE (acute myocardial infarction, stroke or death from any cause) within 365 days of the ECG.
- **Development cohorts:** MIMIC-IV and HEEDB-MGH (Boston, USA).
- **External validation:** HEEDB-EUH (Atlanta, USA), UKHD (Heidelberg, Germany) and DZHK (Germany); models are
  applied without retraining.
- **Models:**

| Model | Inputs | Method |
|---|---|---|
| ECG-only | 12-lead ECG | ECG-FM, pre-trained and fine-tuned |
| EHR-only | age, sex, 14 comorbidities | LightGBM |
| ECG+EHR | ECG-FM embedding + the same EHR features | LightGBM |

## Data

No data, labels or model weights are included. MIMIC-IV and MIMIC-IV-ECG are available on
[PhysioNet](https://physionet.org/) (credentialed access); HEEDB through the Brain Data Science Platform. UKHD and
DZHK are not public. The pre-trained ECG-FM weights are described in arXiv:2408.05178.

## Code

```
mimic_iv/src/mace_prediction/   cohorts, preprocessing, EHR features, LightGBM models, evaluation
heedb_v5/src/                   HEEDB cohorts, preprocessing, EHR features, embeddings
fairseq-signals/                fine-tuning and inference of ECG-FM
configs/final/                  fine-tuning configurations of the two ECG-only models
```

Main steps:

1. **Cohorts and labels:** `build_mimic_cohort_v3.py`, `heedb_v5/src/build_heedb_cohort.py`,
   `heedb_v5/src/build_emory_cohort.py`, `derive_heedb_full_tte.py`, `prepare_heidelberg_external_eval.py`,
   `prepare_dzhk_external_eval.py`, `build_ukhd_mask_v3.py`, `build_euh_mask_v3.py`; `verify_cohort_rules_v3.py`
   checks the labelling rule.
2. **ECG preprocessing:** raw ECGs in mV, per-lead normalisation with training-set statistics
   (`prepare_mimic_mace_data_allcause.py`, `generate_train_stats.py`, `prepare_mimic_v3_training.py`,
   `heedb_v5/src/prep_heedb_fairseq.py`, `heedb_v5/src/scan_flat_leads.py`).
3. **Fine-tuning and embeddings:** `fairseq-signals/fairseq_cli/hydra_train.py` with `configs/final/`, then
   `hydra_validate.py`, `extract_embeddings.py`, `extract_heedb_full_embeddings.py`, `apply_external_fusion.py`.
4. **EHR features:** `extract_icd_features.py`, `stream_heedb_tabular.py`, `heedb_v5/src/build_tabular_features.py`,
   `extract_emory_fusion_features.py`, `extract_heidelberg_fusion_features.py`, `extract_dzhk_fusion_features.py`.
5. **Models:** `build_final_v3_tree.py` (EHR-only and ECG+EHR LightGBM for MIMIC-IV, results for all cohorts),
   `heedb_v5/src/train_fusion_lgbm.py`, `eval_heedb_full_fusion.py`.
6. **Evaluation:** `build_paper_assets.py` (AUROC, AUPRC and paired differences with a patient-clustered
   bootstrap), `calibrate_all_arms.py` and `recalibration_in_the_large.py` (calibration and local intercept update).

Paths in the scripts point to our compute cluster and need to be adapted.

## Environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt   # includes ./fairseq-signals
export PYTHONPATH=$PWD/fairseq-signals
```
