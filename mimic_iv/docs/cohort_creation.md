# Cohort Creation (MIMIC-IV)

## Objective

Create admission-level composite MACE cohorts with event-type annotations that can be aligned to ECG acquisition times.

This project maintains two variants:
- CV-death cohort (legacy MACE definition)
- All-cause cohort (death component is all-cause in-hospital death)

## Input tables

- Diagnoses: `hosp/diagnoses_icd.csv`
- Admissions and death timestamps: `hosp/admissions.csv`

## Shared processing pipeline

1. Load diagnoses and admission rows, then merge on `(subject_id, hadm_id)`.
2. Standardize ICD strings to uppercase and parse admission timestamps (`admittime`, `dischtime`, `deathtime`).
3. Derive event flags at the diagnosis-row level:
   - `is_ami`
   - `is_stroke`
  - `is_cv_death` (CV-death cohort only)
  - `is_allcause_death` (all-cause cohort only)
4. Aggregate to admission level by boolean OR over diagnosis rows.
5. Create composite label `mace_label` (1 if any event occurred; else 0).
6. Store all triggered event types in `mace_type` using `|`-separated strings (for example `CV_Death|AMI`).

## CV-death cohort (build_cohort.py)

MACE definition: AMI or Stroke or CV death.

Admission-level aggregation uses `(subject_id, hadm_id)` and assigns timestamps via `first` because
they are uniform within an admission.

### Cardiovascular death

- Primary diagnosis only (`seq_num == 1`)
- Plus in-hospital death (`deathtime` not null)
- Primary CV diagnosis definition:
  - ICD-10 starts with `I`
  - ICD-9 in `390-459` range (regex implementation in code)

## All-cause cohort (build_cohort_allcause.py)

MACE definition: AMI or Stroke or all-cause in-hospital death.

Admission-level aggregation uses `(subject_id, hadm_id)` and assigns timestamps via `first` because
they are uniform within an admission.

### All-cause death

- In-hospital death (`deathtime` not null)

## Shared event definitions (AMI/Stroke)

### AMI

- ICD-10 starts with `I21` or `I22`
- ICD-9 starts with `410`

### Stroke

- ICD-10 starts with `I60`, `I61`, `I62`, `I63`, or `I64`
- ICD-9 starts with `430`, `431`, or `436`
- ICD-9 also includes specific `433.x1` and `434.x1` patterns (startswith 433/434 and endswith 1, code length 5)

## Practical notes for publication

- Labeling is admission-centric (not subject-centric) at this stage.
- Event-type granularity is preserved in `mace_type`, which is later used to choose event anchors for ECG labeling.
- Because ICD-based phenotyping can vary by institution coding practices, report these exact code-prefix rules in Methods.
