# Current Pipeline Summary (MIMIC-IV ECG MACE)

This page summarizes the current pipeline at a high level and points to the detailed docs.

## Cohort creation

- Two variants: CV-death and all-cause.
- Admission aggregation uses `(subject_id, hadm_id)` with timestamps via `first`.
- Details: see `cohort_creation.md`.

## ECG labeling

- Event anchors: death uses `deathtime`, AMI/Stroke use `admittime`.
- Nearest future anchor determines label relative to horizon.
- Details: see `mace_timepoints.md` and `inclusion_exclusion_criteria.md`.

## Splitting and outputs

- Subject-level train/val/test splits with prevalence-balanced seed search.
- Outputs include manifests, labels, metadata, dataset_summary, and optional train_stats.

## Known constraints

- ECG labels are time-varying per subject.
- Repeated ECGs can introduce sample-imbalance; use subject-weighted evaluation when needed.
