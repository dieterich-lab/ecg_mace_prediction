# MIMIC-IV MACE Publication Notes

This folder contains method-ready documentation for cohort construction and labeling.

## Document map

- `cohort_creation.md`: how the admission-level MACE cohorts are built (CV-death and all-cause variants)
- `inclusion_exclusion_criteria.md`: record-level and split-level inclusion/exclusion rules used for model-ready datasets
- `mace_timepoints.md`: event anchoring and prediction horizon definitions (30/90/365/730/1095 days)
- `pipeline_summary.md`: concise current-state overview of cohort + ECG labeling pipeline

## Suggested manuscript mapping

- Methods / Study population: `cohort_creation.md`
- Methods / Label definition and exclusions: `inclusion_exclusion_criteria.md`
- Methods / Prediction task and horizons: `mace_timepoints.md`
- Supplementary reproducibility details: all three files as a technical appendix
