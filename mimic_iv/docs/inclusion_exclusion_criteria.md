# Inclusion and Exclusion Criteria

This document describes criteria applied when building model-ready ECG datasets from the MACE cohorts (CV-death and all-cause variants).

## Inclusion criteria

### Cohort-level

- Subject has at least one admission row in the admission-level cohort table with required fields:
  - `subject_id`, `mace_label`, `admittime`, `dischtime`, `deathtime`, `mace_type`

### ECG-level

- ECG record exists in MIMIC ECG `record_list.csv` with required fields:
  - `subject_id`, `study_id`, `file_name`, `ecg_time`
- ECG subject is present in cohort subjects.
- WFDB record can be successfully read and standardized.
- All 12 expected leads are present:
  - I, II, III, aVR, aVL, aVF, V1-V6

## Exclusion criteria

### Labeling-time exclusions

- ECG has no valid timestamp (`ecg_time` missing) -> treated as non-event (label 0)
- ECG belongs to a subject with MACE history but has no future MACE anchor (only past events relative to ECG time) -> excluded
- If an exclusion window is enabled (e.g., 24h), ECGs inside that pre-event window are excluded

### Signal-quality and schema exclusions

- WFDB read failures (record is skipped and counted)
- Missing required leads
- Non-2D or malformed signal arrays

## Standardization and preprocessing assumptions

- Lead order is enforced to a fixed 12-lead sequence.
- Signals are resampled to 500 Hz if needed.
- Signals are fixed to 5 seconds by truncation or zero-padding.

## Split policy (leakage control)

- Train/validation/test split is performed at the **subject level**, not ECG level.
- Multiple candidate random seeds are tested (`split_trials`, default 30).
- Final seed is selected by minimizing prevalence imbalance across train/val/test at the ECG level.

## Artifacts written per split

- Manifest directory (`*_manifest/`) with `.npy` samples
- Labels (`*_labels/y.npy`)
- Label definition (`label_def.csv`)
- Positive-class weighting (`pos_weight.txt`)
- Split metadata (`*_metadata.csv`)
