# Data Preprocessing Documentation

**Project:** ECG-FM based Major Adverse Cardiovascular Event (MACE) prediction
**Scope:** Binary 365-day all-cause MACE classification — TRIPOD-AI external validation
**Last updated:** 2026-08-25

---

## 1. MACE Composite Definition (shared across all cohorts)

The outcome is the **first future MACE event occurring within 365 days after the ECG**:

| Component | Coding |
|-----------|--------|
| Acute Myocardial Infarction (AMI) | ICD-10 `I21.x`, `I22.x` (HEEDB/MGH also ICD-9 `410.x`) |
| Stroke | ICD-10 `I60.x`–`I64.x` (HEEDB/MGH also ICD-9 `430, 431, 436`, and `433/434` with 5th digit `=1`) |
| All-cause death | Date of death from registry / vital-status source |

- **Positive (1):** earliest future MACE event within 365 days of the ECG.
- **Negative (0):** no MACE within 365 days, with adequate follow-up (≥365 d known follow-up under the *strict* rule; no minimum under the *DZHK-style* rule — see §5).
- **Excluded:** MACE already occurred before the ECG, censored before 365 d with no MACE (strict rule only), or ambiguous event timing.

---

## 2. MIMIC-IV (Development Cohort)

**Sources**
- ECGs: MIMIC-IV ECG *Diagnostic Electrocardiogram Matched Subset v1.0* (WFDB `.dat/.hea`), `record_list.csv`.
- Admissions / diagnoses: `hosp/admissions.csv`, `hosp/diagnoses_icd.csv`, `hosp/d_icd_diagnoses.csv`.

**Scripts**
- Cohort build: `mimic_iv/src/mace_prediction/build_cohort_allcause.py`
- Data prep: `mimic_iv/src/mace_prediction/prepare_mimic_mace_data_allcause.py` → `prepare_mimic_mace_data.py`
- Stats: `mimic_iv/src/mace_prediction/generate_train_stats.py`

**ECG preprocessing (per ECG)**
1. `wfdb.rdsamp` → `(n_samples, n_leads)` → transposed `(12, n_samples)`, `float32`.
2. `NaN/Inf → 0`.
3. Reorder leads to standard order `I, II, III, aVR, aVL, aVF, V1–V6`; reject records missing leads.
4. Resample to **500 Hz** (if needed) via `scipy.signal.resample`.
5. Crop / zero-pad to **2500 samples (5 s)**.
6. Quality filter — drop if: all-zero, constant (`std < 1e-4`), or any `|value| > 5 mV` (artifact).
7. Store **raw mV** `float32` `(12, 2500)`.

**Normalization** — NOT baked in. Applied **at runtime** (`normalize=true`) with **per-lead** `train_stats/mean.txt` & `std.txt` (12 values, population mean/std over all raw train sample×time values):
$$x'_i = \frac{x_i - \mu_i}{\sigma_i} \qquad i = 1 \dots 12$$

**Split** — patient-level stratified 70/15/15; 30 random seeds tried; the seed giving the most balanced ECG-level prevalence across splits is kept (`random_state` base 42).

**Final numbers (365-day horizon)**

| Split | ECGs | Positive | Negative | Prevalence | pos_weight |
|-------|-----:|---------:|---------:|-----------:|-----------:|
| train | 471,117 | 58,633 | 412,484 | 12.45 % | 7.04 |
| val | 97,382 | 12,095 | 85,287 | 12.42 % | 7.05 |
| test | 101,543 | 12,700 | 88,843 | 12.51 % | 7.00 |
| **total** | **670,042** | 83,428 | 586,614 | 12.45 % | — |

*Exclusions recorded at cohort build: 68,653 records within the 365-d exclusion window / past event; 0 pre-event-window.*

---

## 3. HEEDB — MGH (Development Cohort)

**Source**
- Raw WFDB ECGs: `/prj/acribis/heedb_v5.0/ECG` (site `I0001` = MGH).
- Cleaned cohort: `heedb_v5/files/heedb_clean_cohort.csv` (1,009,939 ECGs).

**Scripts**
- Cohort build: `heedb_v5/src/build_heedb_cohort.py`
- Data prep: `heedb_v5/src/prep_heedb_fairseq.py`
- Stats: same script (`_compute_train_stats`), now per-lead population stats matching MIMIC.

**ECG preprocessing (per ECG)**
1. `wfdb.rdsamp` → `(12, n_samples)`, `float32`; `NaN/Inf → 0`.
2. Reorder leads to `I, II, III, aVR, aVL, aVF, V1–V6`.
3. Resample to **500 Hz**; crop / zero-pad to **2500 samples (5 s)**.
4. Store `float32` `(12, 2500)`.

**Normalization — CHANGED 2026-08-25 (unified with MIMIC)**
- **Old (v5, retired for comparison):** per-ECG, per-lead z-score baked in at build time (`ecg[i]=(ecg[i]-mean)/std` per lead, flatline→0); `normalize=false` at runtime; `train_stats` were near-identity (0/1).
- **New (v5-rawnorm, in progress):** **raw mV on disk** (`--no-zscore`) + runtime per-lead population stats, identical concept to MIMIC.

**Split** — patient-level stratified 70/15/15, seed 42.

**Final numbers**

| Split | ECGs | Positive | Negative | Prevalence | pos_weight |
|-------|-----:|---------:|---------:|-----------:|-----------:|
| train | 712,239 | 77,462 | 634,777 | 10.88 % | 8.19 |
| val | 147,170 | 15,772 | 131,398 | 10.72 % | 8.33 |
| test | 150,530 | 16,278 | 134,252 | 10.81 % | 8.25 |
| **total** | **1,009,939** | 109,512 | 900,427 | 10.84 % | — |

---

## 4. External Cohorts — Common ECG-to-.npy pipeline

All three external cohorts are stored in the **same fairseq-signals manifest format** as the development cohorts:
`test_manifest/*.npy` + `test.tsv` + `test_labels/y.npy` (+ `metadata.csv`, `dataset_summary.json`).

All store **raw mV** `(12, 2500)` `float32` arrays; **no normalization baked in**. Under the unified scheme (MIMIC-style), each is normalized **at runtime** with `normalize=true` using the **training set's** per-lead stats (each development model applied with its own stats).

---

## 5. DZHK (External)

**Source:** DICOM ECG per subject (`dzhk_mace_cohort.csv`, `ecg_baseline_paths`).

**Script:** `mimic_iv/src/mace_prediction/prepare_dzhk_external_eval.py`

**ECG preprocessing**
1. DICOM → raw `int16` waveform → × per-channel `ChannelSensitivity` (µV) → **÷1000 → mV**.
2. Lead-name normalisation (strip `"Lead "` prefix) → reorder to standard 12-lead order.
3. Resample to 500 Hz if needed; **first 2500 samples (5 s)**; zero-pad if shorter.
4. Store `float32` raw mV. *(Verified: per-lead std ≈ 0.05–0.35 mV → raw.)*

**Labeling (365-d horizon)**
- **Strict** (default; reproduces published external numbers): negatives require **≥365 d known follow-up**; excludes pre-baseline MACE, censored-no-MACE, ambiguous timing.
- **DZHK-style** (`--labeling dzhk_style`): no minimum follow-up for negatives (mirrors MIMIC training logic).

**Final numbers**

| Labeling | ECGs | Positive | Negative | Prevalence | pos_weight |
|----------|-----:|---------:|---------:|-----------:|-----------:|
| strict | **995** | 47 | 948 | 4.72 % | 20.17 |
| dzhk_style | **1,651** | 49 | 1,602 | 2.97 % | 32.69 |

---

## 6. Heidelberg (External)

**Source:** DICOM EKGs (`EKGs/`) + `01-Faelle.csv`, `02-Demografie.csv`, `04-Diagnosen.csv`. **One ECG per patient — the chronologically earliest.**

**Script:** `mimic_iv/src/mace_prediction/prepare_heidelberg_external_eval.py`

**MACE sources:** AMI `I21/I22`, Stroke `I60–I64`, death from `02-Demografie` (`deathdate_day`). Excludes rows with `sicherheit ∈ {A, AV, VA}` (excluded diagnosis); keeps confirmed/differential/history codes.

**ECG preprocessing**
1. DICOM → `int16` → × `ChannelSensitivity` (µV) × correction factor → **÷1000 → mV**.
2. Lead-name normalisation (strip `"Lead "`, trailing parentheticals) → standard 12-lead order.
3. Resample **1000 Hz → 500 Hz**; **first 2500 samples**; zero-pad.
4. Store `float32` raw mV. *(Verified: per-lead std ≈ 0.04–0.45 mV → raw.)*

**Labeling:** `follow_up_end = min(death_date, DATA_CUTOFF=2026-03-30)`; `time_to_event` = earliest MACE strictly after ECG date; label 1 if `TTE ≤ 365 d`, 0 if `TTE > 365 d` or no MACE + `follow-up ≥ 365 d`, else exclude.

**Final numbers**

| Labeling | ECGs | Positive | Negative | Prevalence | pos_weight |
|----------|-----:|---------:|---------:|-----------:|-----------:|
| strict | **2,464** | 417 | 2,047 | 16.92 % | 4.91 |
| dzhk_style | **3,060** | 417 | 2,643 | 13.63 % | 6.34 |

---

## 7. Emory (External)

**Source:** HEEDB Emory site `I0006` (WFDB): `/prj/acribis/heedb_v5.0/ECG`. Cohort built with `heedb_v5/src/build_emory_cohort.py` → `files/heedb_emory_cohort.csv` (651,460 ECGs).

**Script:** `heedb_v5/src/prep_heedb_fairseq.py` with `--test-only` (all data → single test split).

**MACE definition:** identical to HEEDB (AMI `410.x`/`I21-22`, Stroke `I60-64`/ICD-9, death `DateOfDeath`). Exclusions: `Days_to_Event < 0` (pre-baseline MACE) and negative-class ECGs with `Days_Followed < 365` and alive.

**ECG preprocessing** — same as HEEDB MGH: `wfdb.rdsamp` → clean → reorder leads → resample 500 Hz → crop/pad 2500 → `float32`.
- **Old:** per-lead z-score baked in (verified per-lead std = 1.0).
- **New (in progress):** **raw mV** re-prep → `data/emory_external_eval_raw` (runtime per-lead normalization, MIMIC-style).

**Final numbers (test-only)**

| ECGs | Positive | Negative | Prevalence | pos_weight |
|-----:|---------:|---------:|-----------:|-----------:|
| **651,460** | 69,730 | 581,730 | 10.70 % | 8.34 |

---

## 8. Summary Table

| Cohort | Role | ECGs | Positives | Prevalence | ECG format on disk | Normalization |
|--------|------|-----:|----------:|-----------:|--------------------|---------------|
| MIMIC-IV | Development | 670,042 | 83,428 | 12.45 % | raw mV | runtime per-lead stats (MIMIC) |
| HEEDB MGH | Development | 1,009,939 | 109,512 | 10.84 % | **raw mV (new)** | runtime per-lead stats (HEEDB-raw) |
| DZHK (strict) | External | 995 | 47 | 4.72 % | raw mV | runtime per-lead stats |
| Heidelberg (strict) | External | 2,464 | 417 | 16.92 % | raw mV | runtime per-lead stats |
| Emory | External | 651,460 | 69,730 | 10.70 % | **raw mV (new)** | runtime per-lead stats |

*DZHK-style variants: DZHK 1,651 (2.97 %), Heidelberg 3,060 (13.63 %).*

---

