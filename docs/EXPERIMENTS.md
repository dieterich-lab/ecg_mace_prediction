# Experiment Registry — "Which model was best?"

> Single source of truth for every model, its checkpoints, and the evaluations it
> was used in. **Update this file whenever you run a new experiment.**
>
> The metrics below were extracted automatically from saved evaluation outputs
> (`outputs_test.npy` + `targets_test.npy`) by `docs/scan_experiments.py`.
> Raw scan output: `docs/EXPERIMENTS_scan.json` (regenerate with
> `python docs/scan_experiments.py`).
>
> AUROC / AUPRC are threshold-independent. "Recall / Precision / F1" are reported
> at the MIMIC-val-tuned threshold transferred to each cohort.
---

## 1. Final / primary models (answer: which one won)

### MIMIC — 365-day all-cause MACE ✅ FINAL
- **Checkpoint:** `checkpoints/mimic_grid_365_allcause_regv2_simple/grid365_regv2_lr1p0em05_do0p2_fr500/checkpoint_best.pt`
- **Config:** `configs/mimic/mace_binary_allcause_365d_cosinelr.yaml`
- **Aliases:** "OGB reproduced checkpoint", "Old Grid Best"
- **Launcher:** `slurm_scripts/mace_prediction/run_final_eval_365d_ogb.sh`
- **External cohorts use STRICT labeling** (negatives require ≥365d follow-up), matching the abstract.

| Cohort | N | Prev | AUROC | AUPRC | Recall* | Precision* | F1* |
|---|---|---|---|---|---|---|---|
| MIMIC internal (test) | 101,543 | 12.5% | 0.790 | 0.408 | 0.622 | 0.302 | 0.407 |
| DZHK external (strict) | 995 | 4.7% | 0.725 | 0.100 | 0.617 | 0.096 | 0.166 |
| Heidelberg external (strict) | 2,464 | 16.9% | 0.705 | 0.436 | 0.532 | 0.330 | 0.408 |

* at the MIMIC-val-tuned threshold (OGB: 0.155, max recall, minPrec≥0.30) transferred to each cohort.

Source: `outputs/dzhk_external_eval/redmine_summary.txt` (Apr 13) and `outputs/heidelberg_external_eval/redmine_summary.txt` (Apr 14).

**Data naming (external cohorts):** `dzhk_external_eval` / `heidelberg_external_eval` = STRICT (abstract);
`dzhk_external_eval_dzhk_style` / `heidelberg_external_eval_dzhk_style` = DZHK-style (no minimum follow-up).

### MIMIC — comparison model "Grid E" (not chosen)
- **Checkpoint:** `checkpoints/grid_cosinelr_lrgfm/grid_clr_E_lr2em05_fgm0p5_wd1em03/checkpoint_best.pt`

| Cohort | N | AUROC | AUPRC |
|---|---|---|---|
| MIMIC internal (test) | 101,543 | 0.773 | 0.388 |
| DZHK external | 995 (labeled) | 0.696 | 0.085 |

Source: `outputs/dzhk_external_eval/redmine_summary.txt`.

### MIMIC — ECG + tabular fusion (365d) ⚠️ highest internal AUPRC, not yet used externally
- **Result file:** `outputs/ecg_tabular_fusion_365d/ecg_tabular_fusion_results.json`
- **Backbone:** `checkpoints/mace_finetune_mace_binary_v6_best_allcause_bs128_365d_allcause_bs128_tuned/checkpoint_best.pt`

| Split | AUROC | AUPRC |
|---|---|---|
| val | 0.8133 | 0.432 |
| test | 0.8124 | 0.4375 |

> ⚠️ Decision needed: this beats the ECG-only final model on internal test
> (AUPRC 0.438 vs 0.410). Decide whether it replaces or supplements the OGB model.

### MIMIC — short horizons (cosine-LR tuned)
| Run | Horizon | N | Prev | AUROC | AUPRC |
|---|---|---|---|---|---|
| `test_eval/30d_allcause_cosinelr_tuned` | 30d | 101,189 | 7.0% | 0.805 | 0.317 |
| `test_eval/90d_allcause_cosinelr_tuned` | 90d | 100,232 | 9.0% | 0.797 | 0.339 |

### HeEDB — ⚠️ final model not yet chosen (v5 vs v6)
| Model | Internal test AUROC / AUPRC | DZHK AUROC / AUPRC |
|---|---|---|
| v5 (`heedb_v5/checkpoints/finetune_heedb_cosine_v5/checkpoint_best.pt`) | 0.8414 / 0.3992 | 0.7206 / 0.0857 |
| v6 (`heedb_v5/checkpoints/finetune_heedb_cosine_v6/checkpoint_best.pt`) | 0.8347 / 0.3816 | 0.7169 / 0.0982 |

> ⚠️ Decision needed: v5 wins internal AUPRC; v6 was designed for external
> generalisation. Pick one and record it here with the checkpoint path.

---

## 2. How to keep this file accurate (workflow)

1. Every eval writes its metrics into `outputs/<run>/results.json` (add to the eval
   scripts — see `docs/MIGRATION_PLAN.md`).
2. After any run, execute `python docs/scan_experiments.py` and paste the row.
3. When you promote a model to "final", move it to section 1 and tag it ✅.
4. Record the git commit in the run name or `results.json` so a metric is always
   traceable to the code that produced it.

## 3. Full scan (all 42 eval directories)

See `docs/EXPERIMENTS_scan.json` for the complete auto-extracted list
(AUROC/AUPRC for 41 binary cohorts + 1 survival run). Key external-validation
rows from that scan, for reference:

| Eval dir | Cohort | N | Prev | AUROC | AUPRC |
|---|---|---|---|---|---|
| `outputs/heidelberg_external_eval/heidelberg_eval_gridE` | Heidelberg | 2,464 | 16.9% | 0.720 | 0.452 |
| `outputs/heidelberg_external_eval/heidelberg_eval_oldbest` | Heidelberg | 2,464 | 16.9% | 0.705 | 0.436 |
| `heedb_v5/outputs/eval_v5_orig_on_v2` | HeEDB internal | 139,492 | 11.5% | 0.845 | 0.441 |
| `heedb_v5/outputs/eval_v5_internal` | HeEDB internal | 150,530 | 10.8% | 0.841 | 0.399 |
| `outputs/final_eval_365d_ogb/heidelberg_dzhk` | Heidelberg DZHK-style | 3,060 | 13.6% | 0.709 | 0.376 |
| `outputs/dzhk_external_eval/dzhk_ext_eval_oldbest` | DZHK | 995 | 4.7% | 0.725 | 0.100 |
| `outputs/dzhk_external_eval/dzhk_ext_eval_gridE` | DZHK | 995 | 4.7% | 0.696 | 0.085 |

## 4. TBD / gaps to fill manually

- Map every `outputs/<run>` dir to the exact checkpoint + config (many eval dirs
  store only logits, not the model path).
- Confirm whether the tabular-fusion model becomes the new final model.
- Confirm HeEDB v5 vs v6 final choice.
- Extract survival (Cox) results into their own table with c-index + CI.

---

# Latest: TRIPOD-AI 9-task evaluation (binary + survival) — 2026-09

> The definitive head-to-head analysis for the paper. Compares the **MIMIC GPU4
> model** vs the **HEEDB rawnorm model** (identical normalization: raw mV +
> per-lead runtime stats; identical 777-dim fusion) for **1-year all-cause MACE**,
> across **MIMIC, DZHK, Heidelberg, Emory**. Runs on CPU (`general` partition);
> every metric/plot reproducible via SLURM.

- MIMIC side outputs: `outputs/eval6_mimic/`
- HEEDB side outputs: `outputs/eval6_heedb/`
- Methods & reproduction: `docs/TRIPOD_AI_EVALUATION.md`

**Models compared per side:**
| Model | MIMIC side | HEEDB side |
|---|---|---|
| ECG-only | ✅ | ✅ |
| Fusion (777 = ECG + age/sex/7 ICDs) | ✅ head-to-head | ✅ head-to-head |
| Fusion + labs (785 = +8 labs) | ✅ MIMIC enhancement | — |

**Cohort scope:** internal (MIMIC/HEEDB) have fusion; external (DZHK/Heidelberg/Emory) are ECG-only only (by design). All cohorts now have real `time_to_event` for survival.

---

## A. Binary classification experiments

### Task 1 — Bootstrap 95% CI (1,000 resamples, seed 42): AUROC / AUPRC

**MIMIC side** (dev cohort = MIMIC):
| Cohort | Model | AUROC [95% CI] | AUPRC [95% CI] |
|---|---|---|---|
| MIMIC | ECG-only | 0.7903 [0.786–0.795] | 0.4067 [0.398–0.416] |
| MIMIC | Fusion (777) | 0.8021 [0.798–0.806] | 0.4258 [0.417–0.435] |
| MIMIC | Fusion + labs (785) | **0.8201** [0.816–0.824] | **0.4654** [0.456–0.475] |
| DZHK | ECG-only | 0.7070 [0.626–0.778] | 0.1096 [0.067–0.166] |
| Heidelberg | ECG-only | 0.7126 [0.684–0.744] | 0.4405 [0.389–0.491] |
| Emory | ECG-only | 0.7745 [0.773–0.776] | 0.3027 [0.299–0.306] |

**HEEDB side** (dev cohort = HEEDB):
| Cohort | Model | AUROC [95% CI] | AUPRC [95% CI] |
|---|---|---|---|
| HEEDB | ECG-only | 0.8404 [0.837–0.843] | 0.4009 [0.393–0.409] |
| HEEDB | Fusion (777) | **0.8718** [0.869–0.874] | **0.4549** [0.446–0.463] |
| DZHK | ECG-only | 0.7341 [0.650–0.807] | 0.1701 [0.096–0.264] |
| Heidelberg | ECG-only | 0.6194 [0.589–0.649] | 0.2441 [0.214–0.278] |
| Emory | ECG-only | 0.7783 [0.776–0.780] | 0.3272 [0.324–0.331] |

**Head-to-head (ECG-only, external):** DZHK — HEEDB wins (0.734 vs 0.707) ·
Heidelberg — MIMIC wins (0.713 vs 0.619) · Emory — HEEDB marginal (0.778 vs 0.775).

### Task 2 — DeLong test (ECG-only vs Fusion, dev cohorts)
| Side | Comparison | AUROC_ecg → AUROC_fusion | p |
|---|---|---|---|
| MIMIC | vs Fusion (777) | 0.7902 → 0.8021 | < 1e-5 |
| MIMIC | vs Fusion + labs (785) | 0.7902 → 0.8201 | < 1e-5 |
| HEEDB | vs Fusion (777) | 0.8404 → 0.8718 | < 1e-5 |

### Task 3 — Subgroup fairness (sex, age ≥ 65) + forest plot
Per cohort × model × {Male, Female, Age<65, Age≥65}: AUROC/AUPRC with 500-resample CIs (n ≥ 20). Consistent pattern: **Female > Male, Age<65 > Age≥65** on AUROC. Plot: `forest_plot_fairness.png`.

### Task 4 — Calibration (Brier + reliability diagram)
| Cohort | MIMIC Brier | HEEDB Brier |
|---|---|---|
| Internal (fusion) | 0.1669 | 0.1442 |
| DZHK (ECG-only) | 0.0651 | 0.0829 |
| Heidelberg (ECG-only) | 0.1230 | 0.1567 |
| Emory (ECG-only) | 0.0866 | 0.0948 |

### Task 5 — Decision curve analysis (net benefit)
4-panel `dca_plots.png` (internal fusion + external ECG-only) vs Treat-All/Treat-None.

### Task 6 — SHAP explainability
Top-20 bar (embeddings collapsed) + beeswarm with publication-ready names (`Age (years)`, `Prior myocardial infarction`, `ECG deep feature N` …). Plots: `shap_summary_plots.png`, `shap_summary_fusion_{side}.png`.

### Task 7 — Confusion matrices (F1-optimal threshold from dev cohort)
| Side | Model | Threshold | Sens | Spec | PPV | NPV | F1 |
|---|---|---|---|---|---|---|---|
| MIMIC | ECG-only | 0.232 | 0.514 | 0.869 | 0.359 | 0.926 | 0.423 |
| MIMIC | Fusion (777) | 0.677 | 0.478 | 0.898 | 0.401 | 0.923 | 0.436 |
| MIMIC | Fusion + labs (785) | 0.668 | 0.521 | 0.896 | 0.417 | 0.929 | 0.463 |
| HEEDB | ECG-only | 0.331 | 0.547 | 0.896 | 0.389 | 0.942 | 0.455 |
| HEEDB | Fusion (777) | 0.699 | 0.611 | 0.890 | 0.403 | 0.950 | 0.486 |

Files: `supplementary_cms/*.png`.

---

## B. Survival analysis experiments (real time-to-event, all 5 cohorts)

### Task 1b — Bootstrapped C-index (1,000 resamples; fast numba O(n·log n))
| Cohort | MIMIC-model C-index [CI] | HEEDB-model C-index [CI] |
|---|---|---|
| Internal (dev) | ECG 0.7762 [0.772–0.780] · F777 **0.7873** [0.783–0.791] · F+labs **0.8041** [0.801–0.808] | ECG 0.8272 [0.824–0.830] · F777 **0.8573** [0.855–0.860] |
| DZHK (ECG) | 0.7119 [0.630–0.784] | 0.7381 [0.655–0.812] |
| Heidelberg (ECG) | 0.7031 [0.677–0.732] | 0.6052 [0.577–0.632] |
| Emory (ECG) | 0.7643 [0.763–0.766] | 0.7666 [0.765–0.768] |

### Task 2b — Paired bootstrap C-index test (ECG-only vs Fusion, 2,000 reps)
`diff = C(ECG) − C(Fusion)`; negative ⇒ fusion better. All p < 1e-4.
| Side | Fusion (777) | Fusion + labs (785) |
|---|---|---|
| MIMIC | −0.0111 | −0.0279 |
| HEEDB | −0.0301 | — |

### Task 8 — Time-dependent AUROC (Day 30→365)
| Side | Model | IAUC | AUC@365 |
|---|---|---|---|
| MIMIC | ECG-only | 0.8030 | 0.7904 |
| MIMIC | Fusion (777) | 0.8143 | 0.8025 |
| MIMIC | Fusion + labs (785) | **0.8309** | **0.8206** |
| HEEDB | ECG-only | 0.8536 | 0.8415 |
| HEEDB | Fusion (777) | **0.8823** | **0.8728** |

Plot: `time_dependent_auroc.png`.

### Task 9 — 365-day calibration curve (KM observed vs predicted)
| Side | Mean predicted | Mean observed (KM) |
|---|---|---|
| MIMIC fusion | 0.3642 | 0.1258 |
| HEEDB fusion | 0.3171 | 0.1085 |

⚠️ **Both fusion models over-predict absolute 365-day risk ~3×** (an expected
effect of LightGBM `scale_pos_weight`). Discrimination is strong, but a
recalibration step (isotonic/Platt) is required before using probabilities as
absolute risk. Plot: `calibration_365d.png`.

---

## C. Planned / deferred experiments

| Experiment | Purpose | Needs | Status |
|---|---|---|---|
| **Integrated Gradients ECG saliency** | explain the ECG-FM model at waveform level (true-pos vs true-neg, 12×2500) | `captum`, 1 GB model on **GPU**, raw ECG tensors | not started |
| **Risk recalibration** (isotonic/Platt) | fix absolute-risk over-prediction; re-check Task 9 | dev-cohort calibration fit → apply to all cohorts | proposed |
| **Emory cohort re-prep** to current flat-lead definition (650,339) | align cohort CSV with the latest `build_emory_cohort.py` | full re-prep + GPU re-eval (current eval uses the original 651,460 set) | optional |

> **Note on Emory:** the eval uses the original **651,460** cohort (matches the
> saved logits/demographics). `build_emory_cohort.py` now emits real
> `Days_to_Event` but the current script's flat-lead check yields 650,339 —
> Emory time-to-event in this analysis is computed **directly** from raw metadata
> + ICD events for the exact 651,460 eval set (see
> `external_demographics.emory_time_to_event`).

---

# ACRIBIS feature mapping & final (deployable) feature sets — 2026-09-04

> Maps the **ACRIBIS case-report-form items** to the MIMIC fusion pipeline, and
> defines the **final feature sets** used by the last experiments. Anchor metrics
> in section A Task 1 are the reference for these sensitivity runs. New rows in
> §3 are **single-run test point estimates** (no bootstrap CI yet).

## 1. ACRIBIS case-report-form coverage (57 items listed)

**18 / 57 used in the final (deployable) model** (2 more — troponin/BNP — used only
in the research variant and excluded in deployment):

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
systolic BP (33 % in-window), LVEF & NYHA & valve-type / disease-type / intervention
type & device type (free text), diagnosis dates (duration features not yet built),
cAVK & Aortenplaques & mRS & Raucher & smoking (no structured MIMIC field),
all medications (inpatient `prescriptions`/`emar` only, no home-med list),
eGFR (no in-window values; raw `creatinine` used instead),
ST2 (no lab item), total-cholesterol/HDL/hsCRP (≤ 2 % in-window coverage).

> Extra features **not** in the ACRIBIS form: 768 ECG embeddings + labs
> `creatinine`, `wbc`, `potassium`, `glucose` + ICDs `ckd`, `hyperlipidemia` +
> `n_admissions_prior`.

## 2. Final feature sets ("v3", deployable)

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

**Excluded:** `ntprobnp` (BNP), `troponin_t`, `troponin_i` (100 % missing); vitals,
lipids, direct eGFR, CRP/hs-CRP (in-window coverage 0–33 %).

**Data-quality verification (2026-09-04):** lab extraction implements the 72 h
inclusive window / most-recent-value / hard-stop rule; independent `merge_asof`
recompute on test → **0 future-leak**, 100 % missingness agreement, 99.9–100 %
value match; 780 physiologically impossible lab values set to NaN
(`LAB_RANGES` in `extract_lab_features.py`; raw backup
`lab_features.csv_raw_backup.csv`); lab / ICD / admission CSVs key-aligned
(670,042 rows; test = 101,543).

## 3. Final comparison — all MIMIC 365-day all-cause experiments

Same test cohort (test n = 101,543). Rows 1–3 are **deep-learning baselines**
(Task 1, bootstrap 95 % CI). Rows 4–10 are the **XGBoost / LightGBM** feature
sweep (single-run point estimates), shown as `XGB → LGBM` (LGBM ≥ XGB in all runs).
"(incl. BNP/troponin)" marks the research recipes that use NT-proBNP + troponin-T;
all others use the deployable 6-lab set (no BNP/troponin).

| # | Model / feature recipe | Dim | AUROC (XGB → LGBM) | AUPRC (XGB → LGBM) |
|---|---|---|---|---|
| 1 | ECG-only (ECG-FM DL) | 768 | 0.7903 [0.786–0.795] | 0.4067 [0.398–0.416] |
| 2 | Fusion (DL) = ECG + age/sex + 7 ICDs | 777 | 0.8021 [0.798–0.806] | 0.4258 [0.417–0.435] |
| 3 | Tabular-only — 6 labs + 9 ICDs (no BNP/troponin) | 23 | 0.7508 → 0.7523 | 0.3229 → 0.3263 |
| 4 | Tabular-only v3 — 6 labs + 14 ICDs + admission | 31 | 0.7562 → 0.7577 **[0.754–0.762]** | 0.3245 → 0.3258 **[0.318–0.334]** |
| 5 | Fusion — 6 labs + 9 ICDs (no BNP/troponin) | 791 | 0.8083 → 0.8134 | 0.4406 → 0.4426 |
| 6 | **Fusion v3 — 6 labs + 14 ICDs + admission (final deployable)** | 799 | 0.8100 → **0.8164 [0.813–0.820]** | 0.4417 → **0.4457 [0.436–0.455]** |

> **Discarded (Rows 3, 4, 7, 8):** permanently excluded — all used **NT-proBNP / Troponin**, which
> have ~94 % / 100 % missingness and are excluded from the deployable set.
> **Final deployable story (all with bootstrap 95% CIs):** Row 1 ECG-only 0.7903
> [0.786–0.795] → Row 6 tabular-only-v3 0.7577 [0.754–0.762] → **Row 10 fusion-v3 0.8164
> [0.813–0.820]** (DeLong row 10 vs row 6: p < 0.0001). Computed by
> `eval_v3_bootstrap.py` (1,000 bootstrap, reloaded saved LGBM boosters, no retrain).

**Read-out (old vs new feature sets):**
- **Best overall (research):** row 3, Fusion + labs(785) DL = **0.8201 / 0.4654** —
  requires BNP & troponin.
- **Best deployable (no BNP/troponin):** row 10, Fusion v3 = LGBM **0.8164 / 0.4456**
  → within **−0.004 AUROC / −0.020 AUPRC** of the research best.
- Within the XGB/LGBM pipeline the feature-set evolution is monotonic:
  - labs-only fusion 0.8096 (#7) → **+labs & 9 ICDs 0.8191** (#8);
  - dropping BNP/troponin costs 0.8191 → 0.8134 (#9);
  - the **new 14 ICDs + 3 admission features + outlier cleaning** recover most of
    that loss → **0.8164** (#10) — i.e., new features ≈ +0.003 over the 9-ICD
    no-BNP/trop fusion.
- Tabular-only behaves the same way but at a lower ceiling: 27-dim 0.7757 (#4) →
  no-BNP/trop 23-dim 0.7523 (#5) → v3 31-dim 0.7577 (#6).
- **ECG contribution** (deployable set): Fusion v3 0.8164 (#10) − Tabular v3 0.7577
  (#6) = **+0.059 AUROC**.
- XGBoost is consistently ~0.001–0.005 below LightGBM for identical recipes.

