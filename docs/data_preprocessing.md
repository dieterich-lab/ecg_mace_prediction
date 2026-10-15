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

**Source:** DICOM EKGs (`EKGs/`) + `01-Faelle.csv`, `02-Demografie.csv`, `04-Diagnosen.csv`,
under `/prj/acribis/Study/exports/all_heidelberg_cardio/broad_consent_acribis/`
(23,000 ECGs, 3,060 patients).

**Script:** `mimic_iv/src/mace_prediction/prepare_heidelberg_external_eval.py`
**SLURM:** `slurm_scripts/mace_prediction/run_prepare_heidelberg_ecglevel.sh`

> **USE ONLY THE ECG-LEVEL COHORT.** The patient-only cohort is SUPERSEDED: it is
> 1 ECG/patient, uses the legacy (date-level) label rule, and its feature CSV
> (`outputs/heidelberg_fusion_features_14flag/`, written 2026-09-21) still carries the
> pre-fix temporal ICD leak. It is retained only so the published numbers remain
> reproducible. Every paper result must come from `data/heidelberg_external_eval_ecglevel/`.

| Cohort | Directory | ECG selection | Label rule | Status |
|---|---|---|---|---|
| **ECG-level** | `data/heidelberg_external_eval_ecglevel/` | **all ECGs / patient** | **HEEDB/Emory** | **IN USE** |
| published | `data/heidelberg_external_eval/` | 1 earliest ECG / patient | legacy | superseded |

### 6.1 HEEDB/Emory-parity processing (applied 2026-10-01)

Run as `--ecg_selection all --label_rule heedb --quality_gate heedb`. The point is that
**every external cohort (Emory, DZHK, Heidelberg) now uses one rule**, so their metrics are
comparable. It is the rule shared by `heedb_v5/src/build_heedb_cohort.py` and
`build_emory_cohort.py`:

```
anchor        = min(earliest AMI/stroke datetime, death datetime)
                -- ONE anchor per patient: the FIRST event ever
Days_to_Event = anchor - ecg_datetime                 (days)
[5a] drop ECGs with Days_to_Event < 0                 (MACE already happened)
has_mace_1yr  = 0 <= Days_to_Event <= 365             (INCLUSIVE of 0)
[5b] drop if not has_mace_1yr AND Days_Followed < 365 AND not died
label         = has_mace_1yr
```

1. **ECG level.** Every ECG, not one baseline ECG per patient. The published cohort had
exactly **1.00** ECG/patient while MIMIC trains on 5.41, HEEDB on 5.67 and Emory on
2.80 — the external cohorts were not comparable in unit of analysis. This **requires
patient-clustered inference** downstream (§9.2).
2. **NO blind spot.** An anchor at delta 0 — or any delta under 24 h — **is** a positive.
This matches the MIMIC internal cohort **as actually built**: the training archive
`archives/allcause_horizon_365d_data.sqsh` records `exclude_hours_around_mace: 0.0`, so
MIMIC has no blind spot either. (`prepare_mimic_mace_data.py` *defaults* to 24 h, but the
run that produced the training data passed 0 — do not infer the rule from the default.)
3. **Negatives require >= 365 d of known follow-up** (`Days_Followed`). HEEDB/Emory measure
this from `LastKnownVisitDate`; the closest Heidelberg equivalent is
`min(death_date, DATA_CUTOFF = 2026-03-30)`.
4. **The anchor is the patient's FIRST event.** An ECG taken after it is dropped outright,
so only a patient's pre-event period survives. Deliberately reproduced.
5. **Full-datetime anchors.** `mace_datetime = datum + zeit` and `death_datetime =
deathdate_day + deathdate_time`, compared as wall-clock datetimes against `ecg_datetime`,
so a code recorded later the same day is not silently treated as prior history.
6. **Quality gate** — HEEDB/Emory `_check_no_flat_leads`: every one of the 12 leads must
have peak-to-peak range >= 0.001 mV. (The 12-lead requirement is enforced by the DICOM
reader, which raises when a lead is missing.)

`--label_rule mimic` (MIMIC's 24 h blind spot, no follow-up requirement) and
`--label_rule strict` (the original published rule; reproduces 2,464/417 exactly) are both
retained in code but are **not** used for this cohort.
3. Resample **1000 Hz → 500 Hz**; **first 2500 samples**; zero-pad.
4. Store `float32` raw mV. *(Verified: per-lead std ≈ 0.04–0.45 mV → raw.)*

### 6.3 Reproducibility — the published rule reproduces exactly

The published cohort (`data/heidelberg_external_eval/`, generated 2026-04-14) was built from
`all_heidelberg_cardio/Teillieferung1`, which is now extracted under the name
`broad_consent_acribis/`. **The underlying data is unchanged:**

- all 2,464 published `dcm_path` basenames are present in `broad_consent_acribis/EKGs`
  (**2,464 / 2,464**);
- `Teillieferung1.zip` (dated 2026-03-30) contains `01-Faelle.csv`, `02-Demografie.csv` and
  `04-Diagnosen.csv` at byte sizes identical to the current files.

`--label_rule strict` therefore reproduces the published numbers **exactly** on this data:

| | included | positive | excluded |
|---|---:|---:|---:|
| `strict` rebuild (2026-10-01) | **2,464** | **417** | 596 |
| published `dataset_summary.json` | 2,464 | 417 | 596 |

The legacy rule differs from the HEEDB/Emory rule in three ways, all of them *rule*
differences rather than data differences: it compares **strictly after** (`>`), so an anchor
falling *on* the ECG date is not a future event; it uses the *nearest future* anchor where
HEEDB/Emory use the patient's *first ever* anchor; and it keeps post-first-event ECGs as
negatives when follow-up permits, where HEEDB/Emory drop them.

### 6.4 Final numbers

| Cohort | ECGs | Patients | Positive | Negative | Prevalence | pos_weight |
|--------|-----:|---------:|---------:|---------:|-----------:|-----------:|
| published (earliest / legacy) | **2,464** | 2,464 | 417 | 2,047 | 16.92 % | 4.91 |
| dzhk_style (earliest, 3,060 baseline) | **3,060** | 3,060 | 417 | 2,643 | 13.63 % | 6.34 |
| **ECG-level (HEEDB/Emory rule)** | **12,724** | **2,154** | **1,845** | 10,879 | **14.50 %** | 5.90 |

Built by job `727162`, features by job `727187` (both 2026-10-01). Writes only to
`data/heidelberg_external_eval_ecglevel/` and
`outputs/heidelberg_fusion_features_14flag_ecglevel/`.

Exclusions as reported by the build: **5,263** ECGs after the patient's first MACE,
**4,951** under-followed negatives, **0** blind-spot, **62** rejected by the HEEDB/Emory
flat-lead quality gate. 0 failed ECG reads.

Verification (`verify_ecg_level_windows.py --label_rule heedb`):

| Check | Result |
|---|---|
| `label=1` outside `[0, 365] d` | **0** |
| `label=1` tte range | **0.00 .. 364.45 d** — starts at exactly 0, confirming there is no blind spot |
| `label=1` with `tte < 1 d` | **243** (expected and allowed under this rule; see §6.5) |
| `label=0` with no anchor | 9,927 (91.2 % of negatives) |
| **I1** — a history flag decreasing within a patient | **0 violations across all 14 flags** |
| **I2** — flags varying across a patient's ECGs | **passes** (`prior_mi` varies for 465 / 1,779 multi-ECG patients) |
| Labs varying across a patient's ECGs | **passes** (potassium 49.1 %, WBC 46.9 %, creatinine 46.8 %) |

I2 is the decisive check: under a per-patient collapse every one of those counts would be 0.

The cohort covers 2,154 patients at **5.91 ECGs/patient** (max 65; 82.6 % contribute more
than one ECG) and **requires patient-clustered inference** (§9.2).

### 6.4.1 Feature prevalences (final, strict wall-clock ICD rule)

| flag | % | flag | % |
|---|---:|---|---:|
| hypertension | 64.4 | afib | 42.9 |
| coronary_artery_disease | 58.1 | valvular_heart_disease | 36.5 |
| heart_failure | 55.5 | cancer | 27.6 |
| prior_mi | 53.1 | diabetes | 20.3 |
| hyperlipidemia | 53.0 | ckd | 19.4 |
| pad | 8.4 | congenital_heart_disease | 6.3 |
| stroke | 5.5 | abdominal_aortic_aneurysm | 3.8 |

Labs (non-missing): creatinine 38.9 %, potassium 39.5 %, sodium 39.4 %, WBC 38.6 %,
glucose 33.7 %, NT-proBNP 17.8 %, hemoglobin 11.9 %, **troponin_t 0.0 %**.

Prevalences are higher than in the earliest-ECG cohort because later ECGs have accumulated
more history — which is exactly the effect the per-sample windows exist to model.

### 6.5 Chosen-rule impact (label logic, before the ECG quality gate)

| Selection | Rule | Total ECGs | Excluded | Included | Positive | Prevalence |
|---|---|---:|---:|---:|---:|---:|
| earliest | legacy (`strict`) | 3,060 | 596 | **2,464** | **417** | **16.92 %** |
| earliest | **HEEDB/Emory** | 3,060 | 906 | 2,154 | 352 | 16.34 % |
| all | legacy (`strict`) | 23,000 | 6,413 | 16,587 | 2,669 | 16.09 % |
| **all** | **HEEDB/Emory** | 23,000 | 10,214 | **12,786** | **1,857** | **14.52 %** |

The `earliest` + `strict` row reproducing the published cohort exactly is what makes the
other rows trustworthy: the implementation is verified, so any difference is attributable to
the rule rather than to a coding error.

HEEDB excludes more than the legacy rule because its anchor is the patient's **first**
event, so every ECG taken after it is dropped outright, whereas the legacy rule kept those
as negatives when follow-up permitted.

At ECG level HEEDB gives **~5.2x the samples and ~4.5x the events** of the published cohort,
which is the point of the rebuild: the external cohort can now support subgroup and DeLong
comparisons rather than only a headline AUROC.

**Where MIMIC and HEEDB/Emory actually differ — one rule, not two.** The only divergence is
what happens to a patient with **no MACE event and short follow-up**: MIMIC labels those
**0 with no follow-up requirement**, whereas HEEDB/Emory **drop** them when
`Days_Followed < 365` and the patient did not die.

The blind spot is **not** a difference. The MIMIC training archive
(`archives/allcause_horizon_365d_data.sqsh`, splits 471,117 / 97,382 / 101,543) records
`exclude_hours_around_mace: 0.0` — MIMIC internal has no blind spot, the same as
HEEDB/Emory/DZHK/Heidelberg. So the same-day-event property (13.2 % of positive ECGs,
27.0 % of event patients at patient level, §6.6) is a **uniform study-wide design
characteristic**, not an inconsistency introduced by this rebuild.

`--label_rule mimic` is retained only to reproduce MIMIC's no-follow-up-requirement variant
if a MIMIC-side sensitivity analysis is ever wanted.

### 6.6 Event timing (report this, do not hide it)

Because no cohort applies a blind spot, a positive may be an ECG recorded the same day as
the MACE. This is true for **MIMIC internal, HEEDB, Emory, DZHK and Heidelberg alike**.

| Positive timing | ECG-level | Patient-level |
|---|---:|---:|
| same day (<1 d) | 13.2 % | 27.0 % |
| <7 d | 31.1 % | 46.7 % |
| <30 d | 46.3 % | 62.8 % |
| <90 d | 60.1 % | 79.8 % |
| <=365 d | 100 % | 100 % |

Median tte 43 d (mean 94 d). **State this once in the methods** and report it as a
supplementary figure; do not present the task as pure 1-year risk stratification without
it. A minimum-lead-time sensitivity analysis is cheap if a reviewer asks (ECG counts at
>=7/30/90 d are 12,150 / 11,870 / 11,615).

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

## 9. Comorbidity extraction — the temporal rule, and where the cohorts diverge

> Migrated from `EXPERIMENTS.md` §3.1/§3.2 (`docs/_quarantine_20260929/`), which was
the only record of this.
> **Status: FIXED (2026-10-01)** in both external extractors — see §9.1.

Comorbidity flags are meant to describe the patient's history *before* the index ECG.
MIMIC anchors on discharge time and excludes the index admission entirely:

```python
# extract_icd_features.py:200  — excludes the ENTIRE index admission
merged["dischtime"].isna() | (merged["dischtime"] < merged["ecg_time"])
```

**The external extractors were more permissive (now fixed):**

| Cohort | Rule as implemented (before) | Resolution | Now |
|---|---|---|---|
| MIMIC | `dischtime < ecg_time`, index admission excluded | true datetime | reference |
| Heidelberg | `datum <= ecg_date` | **date only, inclusive** | `datum + zeit < ecg_datetime` |
| Emory | `RECORDED_DT <= ecg_time`; `RECORDED_DT` is date-only (0.0 % of 200,000 sampled rows carry a time) | **date only, inclusive** | `code_day < ecg_day` |

For a cardiology cohort whose ECG is often recorded *during* the index admission, this
admits **index-encounter codes as "prior" comorbidity** — i.e. the outcome can be encoded
as history. Quantified on Heidelberg by recomputing under a strict `<` rule
(`check_external_icd_dates.py`):

| flag | current (`<=`) | strict (`<`) | same-day-only |
|---|---|---|---|
| coronary_artery_disease | 43.6 % | 34.7 % | 8.9 pp |
| prior_mi | 39.7 % | 31.2 % | 8.5 pp |
| heart_failure | 32.8 % | 27.4 % | 5.4 pp |
| valvular_heart_disease | 19.1 % | 14.3 % | 4.8 pp |
| hyperlipidemia | 36.9 % | 32.1 % | 4.8 pp |
| hypertension | 49.1 % | 44.4 % | 4.7 pp |
| afib | 21.2 % | 16.8 % | 4.4 pp |
| cancer | 28.5 % | 28.0 % | 0.5 pp |

**Consequences.** (i) The 7-ICD set is leaky too — `prior_mi`, `heart_failure`,
`hypertension`, `afib` are all in it, so this is not "7 clean vs 14 leaky". (ii)
`coronary_artery_disease`, by far the worst offender, is one of the *added* 7, so part of
the 7 → 14 external gain is plausibly artefact rather than information. (iii) External
values are therefore **inflated relative to MIMIC**, which biases **in favour of external
fusion**.

### 9.1 Fix applied (2026-10-01)

Heidelberg's source has a `zeit` column, so `datum` + `zeit` are combined into a true
wall-clock datetime and compared against `ecg_datetime` with strict `<` — safer *and* less
lossy, because a same-day-but-before-ECG code still counts as history. A missing or
unparsable `zeit` (0.01 % of rows) falls back to `23:59:59`, so such a code can only ever
be **excluded**, never wrongly kept as prior. Emory's `RECORDED_DT` carries no time
component at all, so a strict calendar-day `<` is the only option there.

Measured effect on Heidelberg (old `<=` date rule → new strict datetime rule):

| flag | old | new | Δ | blunt strict-date rule |
|---|---|---|---|---|
| coronary_artery_disease | 43.6 % | **38.8 %** | −4.8 pp | 34.7 % |
| prior_mi | 39.7 % | **35.2 %** | −4.5 pp | 31.2 % |
| valvular_heart_disease | 19.1 % | 15.4 % | −3.7 pp | 14.3 % |
| afib | 21.2 % | 18.7 % | −2.5 pp | 16.8 % |
| heart_failure | 32.8 % | 30.7 % | −2.1 pp | 27.4 % |
| hypertension | 49.1 % | 48.6 % | −0.5 pp | 44.4 % |
| cancer | 28.5 % | 28.2 % | −0.3 pp | 28.0 % |

### 9.2 ECG-level trap — never collapse to one time per patient

Going ECG-level (`--ecg_selection all`) re-opens the *same* leak through a different door
if any stage keeps a single timestamp per patient. The extractors originally did exactly
that:

```python
pid_to_ecg_time = dict(zip(meta["pid"], meta["ecg_time"]))  # keeps ONE ECG per patient
ecg_t = c["pid"].map(pid_to_ecg_time)                      # every ECG compared against it
```

With one ECG per patient this is harmless. With ~7 ECGs per patient it means every ECG is
compared against an arbitrary single time, so codes and labs belonging to a **later** ECG
count as history for an **earlier** one — the leak, restored.

Both extractors are now **per-sample**:

- **ICD flags** — code datetimes are stored per patient per flag and resolved with
  `np.searchsorted(..., side="left")` against each sample's own `ecg_datetime`.
- **Labs** — *every* qualifying measurement is kept per patient and the `[ecg − 72 h, ecg]`
  window is resolved per sample by binary search. Keeping only the latest value per patient
  would hand later ECGs a lab drawn *after* them and earlier ECGs an unrelated one.

**Verification:** for patients contributing more than one ECG, flag values must **vary**
across their ECGs. A per-patient collapse would make each patient's flags constant.

**Labs — the same trap, already handled.** Under the strict MIMIC rule (most-recent draw
`≤ ecg_datetime` within 72 h) Heidelberg lab coverage is only **~17 %** (creatinine 17 %,
K/Na/WBC 17–19 %, glucose 16 %, Hb 7 %, NT-proBNP 8 %, troponin ~0 %). An earlier **82 %**
figure used calendar-date logic and therefore **included labs drawn after the ECG** —
leaky, discarded.

**Other external-data caveats.**

1. **DZHK — semantic shift *and* a flag gap.** Comorbidities come from the baseline
   *questionnaire* (`basis_*`), not ICD codes; only **10 / 14** flags exist (valvular,
   congenital, AAA, cancer → NaN); and the cohort is heart-failure–enriched
   (`basis_insuffizienz` ≈ 90 %). The ICD-trained model does not transfer → DZHK is
   **exploratory only**, and its 784 row is *not* a like-for-like 14-flag model.
2. **HEEDB `prior_mi` looks implausibly low** — test prevalence **0.5 %** vs Heidelberg
   39.7 % and Emory 13.7 %. Verify the ICD-9 `410/412` + ICD-10 `I21/I22/I251` patterns
   capture MGH coding before quoting the HEEDB 784 number.
3. **Emory extractor bugs (fixed).** (a) `raw.reindex(fn)` returns a **FileName-indexed**
   frame; assigning into a RangeIndex `meta` silently produced **all-NaN** — fixed with
   `reset_index(drop=True)`. (b) 26 k ECGs lack a time in `test_metadata` → age/sex/time
   are taken from the **raw metadata** via the `FileName` join. (c) `FileName`
   prefix/whitespace stripping required.
4. **Emory: 4.0 % of records have no ECG time** → all 14 flags forced to 0 for that slice
   (systematic negative bias).

**Flag prevalences (%).** Heidelberg: HF 33 · HTN 49 · prior-MI 40 · CAD 44 ·
hyperlipidemia 37 · cancer 29 · AF 21 · valvular 19 · DM 15 · CKD 10 · stroke 9 · PAD 7 ·
congenital 4 · AAA 3. Emory: HTN 61 · hyperlipidemia 47 · CAD 32 · valvular 30 · DM 23 ·
cancer 21 · AF 20 · HF 20 · PAD 16 · CKD 16 · prior-MI 14 · stroke 11 · congenital 7 ·
AAA 5. DZHK: HF 90 · HTN 46 · hyperlipidemia 44 · AF 30 · CAD 27 · CKD 17 · prior-MI 14 ·
DM 12 · stroke 7 · PAD 3 (4 flags NaN). The spread in the *core* flags — `prior_mi`
39.7 % (Heidelberg) vs 13.7 % (Emory) vs 0.5 % (HEEDB) — tracks coding practice more than
biology.

---

## 10. Feature sets and the ACRIBIS case-report-form mapping

> Migrated from `EXPERIMENTS.md` §1–§2 (`docs/_quarantine_20260929/`).

### 10.1 ACRIBIS case-report-form coverage (57 items listed)

**18 / 57 used in the final (deployable) model** (2 more — troponin / BNP — used only in
the research variant and excluded from deployment):

| ACRIBIS item | Our feature | Group |
|---|---|---|
| Alter / Geburtsdatum | `anchor_age` | demographic |
| Biologisches Geschlecht | `sex` | demographic |
| Natrium | lab `sodium` | lab (72 h window) |
| Hämoglobin | lab `hemoglobin` | lab (72 h window) |
| Herzinsuffizienz | ICD `heart_failure` | comorbidity (lifetime) |
| Myokardinfarkt | ICD `prior_mi` | comorbidity (lifetime) |
| Diagnose pAVK | ICD `pad` | comorbidity (lifetime) |
| Embolischer Gefäßverschluss cerebro-vaskulär | ICD `stroke` | comorbidity (lifetime) |
| Vorhofflimmern | ICD `afib` | comorbidity (lifetime) |
| Arterielle Hypertonie | ICD `hypertension` | comorbidity (lifetime) |
| Diabetes Mellitus | ICD `diabetes` | comorbidity (lifetime) |
| Herzklappenerkrankung | ICD `valvular_heart_disease` | comorbidity (lifetime) |
| Angeborener Herzfehler | ICD `congenital_heart_disease` | comorbidity (lifetime) |
| Bauchaortenaneurysma | ICD `abdominal_aortic_aneurysm` | comorbidity (lifetime) |
| Koronare Herzerkrankung (KHK) | ICD `coronary_artery_disease` | comorbidity (lifetime) |
| Aktive / Terminale Krebserkrankung | ICD `cancer` | comorbidity (lifetime) |
| Krankenhausaufenthalt < 12 Monate | `any_admission_12m` | admission history |
| Anzahl Krankenhausaufenthalte < 12 Monate | `n_admissions_12m` | admission history |

**Research-only (excluded from deployable set):** Troponin T → `troponin_t` ·
NT-proBNP → `ntprobnp` (94 % / 91 % missing; removed by deployment constraint).

**Not used under the no-leakage / no-structured-source constraint (representative):**
systolic BP (33 % in-window), LVEF & NYHA & valve-type / disease-type / intervention type
& device type (free text), diagnosis dates (duration features not yet built), cAVK &
Aortenplaques & mRS & Raucher & smoking (no structured MIMIC field), all medications
(inpatient `prescriptions`/`emar` only, no home-med list), eGFR (no in-window values; raw
`creatinine` used instead), ST2 (no lab item), total-cholesterol / HDL / hsCRP (≤ 2 %
in-window coverage).

> Extra features **not** in the ACRIBIS form: 768 ECG embeddings + labs `creatinine`,
> `wbc`, `potassium`, `glucose` + ICDs `ckd`, `hyperlipidemia` + `n_admissions_prior`.

### 10.2 Final feature sets ("v3", deployable)

| Feature group | Features | Count |
|---|---|---|
| ECG embeddings | `ecg_0 … ecg_767` | 768 |
| Demographics | `anchor_age`, `sex` | 2 |
| Labs (most-recent in `[ecg−72h, ecg]`, outlier-cleaned) | creatinine, hemoglobin, wbc, potassium, glucose, sodium | 6 |
| Lab missing indicators | `<lab>_missing` × 6 | 6 |
| ICD comorbidity flags (lifetime lookback) | heart_failure, ckd, diabetes, hypertension, prior_mi, afib, stroke, hyperlipidemia, pad, valvular_heart_disease, congenital_heart_disease, abdominal_aortic_aneurysm, coronary_artery_disease, cancer | 14 |
| Admission history (prior admissions, `dischtime < ecg_time`) | n_admissions_12m, any_admission_12m, n_admissions_prior | 3 |
| **Fusion total** | | **799** |
| **Tabular-only total** | | **31** |

**Excluded:** `ntprobnp` (BNP), `troponin_t`, `troponin_i` (100 % missing); vitals, lipids,
direct eGFR, CRP/hs-CRP (in-window coverage 0–33 %).

**Data-quality verification (2026-09-04):** lab extraction implements the 72 h inclusive
window / most-recent-value / hard-stop rule; independent `merge_asof` recompute on test →
**0 future-leak**, 100 % missingness agreement, 99.9–100 % value match; 780
physiologically impossible lab values set to NaN (`LAB_RANGES` in
`extract_lab_features.py`; raw backup `lab_features.csv_raw_backup.csv`); lab / ICD /
admission CSVs key-aligned (670,042 rows; test = 101,543).

### 10.3 Artifacts and code

- **Results (14 ICDs):** `outputs/{dzhk,heidelberg,emory}_external_fusion784/` — each
  contains `external_fusion_results.json` (incl. `feature_set` + deltas),
  `prob_ecg_only.npy`, `prob_fusion784.npy`, `targets.npy`.
- **Results (7 ICDs, with CIs):** `outputs/{dzhk,heidelberg,emory}_external_fusion777/`
  (`prob_fusion777.npy`) + `outputs/external_fusion777_bootstrap_ci.json`.
- **Feature CSVs:** `outputs/{dzhk,heidelberg,emory}_fusion_features_14flag/*_fusion_features.csv`
  (17 cols: `sample_id`, `anchor_age`, `sex` + 14 flags; DZHK's 4 unavailable flags are
  NaN). The original 7-flag CSVs are preserved under
  `outputs/{...}_fusion_features/`.
- **Embeddings (shared):** `outputs/embeddings_{dzhk,heidelberg,emory}_gpu4/`.
- **Scripts:** `mimic_iv/src/mace_prediction/extract_{heidelberg,dzhk,emory}_fusion_features.py`,
  `apply_external_fusion.py`, `check_external_icd_dates.py` (temporal-rule audit),
  `slurm_scripts/mace_prediction/run_external_fusion_784.sh`,
  `run_external_gpu4_embeddings.sh`.

---

