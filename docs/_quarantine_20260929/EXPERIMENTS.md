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

> **Last content refresh: 2026-09-22.** Triggered by discovering that the MIMIC fusion
> was already **784**-dim (not 777) — `ICD_COLS` had been widened to 14 flags, so the
> docs and the code had diverged. What changed in this revision:
> - MIMIC primary checkpoint corrected to the **GPU4/nopw** model actually in use (§1).
> - HEEDB marked **FINAL = v5 rawnorm** (§1); fusion widened 777 → **784**.
> - Model dimensions corrected throughout: **777 → 784**, **785 → 792**.
> - Task 1/2/7 and survival Task 1b/2b/8/9 tables re-extracted from the refreshed
>   `outputs/eval6_{mimic,heedb}/all_metrics.json`.
> - §3 comparison split into **A** (eval6, controlled 7-vs-14) and **B** (XGB/LGBM sweep),
>   fixing prose that referenced rows 7–10 which no longer existed in the table.
> - External fusion section extended with the **14-ICD** results, and a **SEVERE**
>   temporal-rule caveat (§3.1) that is still unresolved.
>
> **Still open:** the external ICD temporal-rule fix (§3.1), bootstrap CIs for the
> external 784 rows, and 1,000-bootstrap CIs for the MIMIC 777 row.

---

## 1. Final / primary models (answer: which one won)

### MIMIC — 365-day all-cause MACE ✅ FINAL
- **Checkpoint:** `checkpoints/mimic_grid_365_allcause_regv2_simple/grid365_regv2_lr1em05_do0p2_fr500_nopw_gpu4/checkpoint_best.pt`
  (Aug 19, Ampere gpu-g4-1; tri-stage, lr 1e-5, do 0.2, fr 500, no pos-weight)
- **Embeddings:** `data/mimic_gpu4_embeddings/` (768-dim, 670,042 rows) → **logits:** `outputs/mimic_gpu4_internal/`
- **Config:** `configs/mimic/mace_binary_allcause_365d_cosinelr.yaml`
- **Aliases:** "MIMIC-GPU4", "nopw_gpu4"
- **Launchers:** `slurm_scripts/mace_prediction/run_submit_evals_now.sh`, `run_eval6_mimic.sh`, `run_external_gpu4_embeddings.sh`
- **External cohorts use STRICT labeling** (negatives require ≥365d follow-up), matching the abstract.

> **Superseded (kept for provenance only).** The earlier "OGB reproduced" /
> "Old Grid Best" checkpoint `grid365_regv2_lr1p0em05_do0p2_fr500` (May 20) is **no
> longer the model behind any reported number** — every current script uses `nopw_gpu4`.
> The DZHK/Heidelberg rows immediately below belong to that old model and are retained
> only as a historical record.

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

### HeEDB — ✅ FINAL (v5, raw-normalised)
- **Checkpoint:** `heedb_v5/checkpoints/finetune_heedb_cosine_v5_rawnorm/checkpoint_best.pt`
  (Aug 26; raw-mV normalisation, val AUPRC 0.4273 vs 0.4241 for the older v5)
- **Fusion head:** `heedb_v5/outputs/fusion_v5_rawnorm_784/lgbm_fusion.pkl` (784-dim, 2026-09-21)
- **Logits:** `outputs/heedb_v5_rawnorm_internal/` · **Launcher:** `heedb_v5/slurm_scripts/run_eval_heedb_rawnorm_generic.sh`
- **Rationale:** it shares MIMIC's normalisation scheme (raw mV + per-lead runtime
  statistics), which is what makes the MIMIC-vs-HEEDB comparison fair (`TRIPOD_AI_EVALUATION.md` §2.1).

| Superseded variant (provenance only) | Internal test AUROC / AUPRC |
|---|---|
| v5 (non-rawnorm) | 0.8414 / 0.3992 |
| v6 | 0.8347 / 0.3816 |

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

- Map the remaining `outputs/<run>` dirs to their exact checkpoint + config (many eval
  dirs store only logits, not the model path).
- ✅ **Resolved 2026-09-22** — tabular-fusion model promoted: the eval6 **Fusion (784)** is
  now the primary clinical fusion model (MIMIC + HEEDB), with the 799 XGB/LGBM family and
  the 792 with-labs variant kept as MIMIC-only references.
- ✅ **Resolved 2026-09-22** — HeEDB final model = **v5 rawnorm**
  (`heedb_v5/checkpoints/finetune_heedb_cosine_v5_rawnorm/checkpoint_best.pt`).
- ✅ **Partly resolved** — survival results now live in §B with C-index + 95 % CI.
- ⬜ Add the **777 row to `binary_evaluation.py` `MODEL_COLS`** so MIMIC/HEEDB 7-ICD gain
  CIs and DeLong tests (booster already regenerated).
- ⬜ Fix the **external ICD temporal rule** (§3.1) and re-run the external columns.
- ⬜ Add bootstrap CIs for the **external 784** rows.
- ⬜ Clean up stale artifact names: `outputs/calibration/*_777_test_calibrated.npz`
  (actually 784/792 data), `outputs/eval6_*/supplementary_cms/*Fusion_777*`,
  `*Fusion_p_labs_785*`; and the legacy `val_prob_777`/`val_prob_785` keys in
  `calib_{mimic,heedb}.npz`.
- ⬜ Refresh `docs/TRIPOD_AI_EVALUATION.md` §2.2/§2.3/§5, which still carry the
  pre-2026-09-21 777/785 labels and Sep-11 metrics.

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

**Models compared per side** (dims verified from the saved boosters, 2026-09-21):

| Model | dim | Composition | MIMIC side | HEEDB side |
|---|---|---|---|---|
| ECG-only | 768 | ECG-FM embeddings | ✅ | ✅ |
| **Fusion — 7 ICDs** | **777** | 768 + age/sex + 7 core ICDs | ✅ | ✅ |
| **Fusion — 14 ICDs** | **784** | 768 + age/sex + 14 ICDs | ✅ **primary** | ✅ **primary** |
| Fusion + labs | 792 | 784 + 8 labs (incl. BNP/troponin) | ✅ MIMIC-only | — |

> **Dimension correction (2026-09-21).** Earlier revisions of this file labelled the
> MIMIC fusion "777" and "785". The saved boosters are in fact **784** and **792**:
> `train_xgboost_multimodal.py`'s `ICD_COLS` had already been widened to 14 entries, so
> `build_binary_results_dfs.py` was building 784 all along while the comments and docs
> said 777. The two sides were therefore **not** head-to-head until HEEDB was widened to
> 784 as well (2026-09-21). See §3 for the controlled 7-vs-14 comparison.

**Cohort scope:** internal (MIMIC/HEEDB) have fusion; external (DZHK/Heidelberg/Emory) are ECG-only only (by design). All cohorts now have real `time_to_event` for survival.

---

## A. Binary classification experiments

### Task 1 — Bootstrap 95% CI (1,000 resamples, seed 42): AUROC / AUPRC

**MIMIC side** (dev cohort = MIMIC). *Refreshed 2026-09-22 from `outputs/eval6_mimic/all_metrics.json` after the 784 rebuild.*
| Cohort | Model | AUROC [95% CI] | AUPRC [95% CI] |
|---|---|---|---|
| MIMIC | ECG-only | 0.7902 [0.7861–0.7946] | 0.4067 [0.3979–0.4160] |
| MIMIC | **Fusion (784)** | **0.8081** [0.8040–0.8122] | **0.4316** [0.4224–0.4419] |
| MIMIC | Fusion + labs (792) | **0.8211** [0.8173–0.8250] | **0.4662** [0.4570–0.4762] |
| DZHK | ECG-only | 0.7088 [0.6257–0.7782] | 0.1025 [0.0673–0.1659] |
| Heidelberg | ECG-only | 0.7126 [0.6836–0.7437] | 0.4389 [0.3888–0.4905] |
| Emory | ECG-only | 0.7745 [0.7726–0.7764] | 0.3027 [0.2994–0.3058] |

**HEEDB side** (dev cohort = HEEDB). *Refreshed 2026-09-22.*
| Cohort | Model | AUROC [95% CI] | AUPRC [95% CI] |
|---|---|---|---|
| HEEDB | ECG-only | 0.8404 [0.8371–0.8433] | 0.4008 [0.3925–0.4088] |
| HEEDB | **Fusion (784)** | **0.8718** [0.8692–0.8745] | **0.4617** [0.4531–0.4700] |
| DZHK | ECG-only | 0.7357 [0.6500–0.8070] | 0.1575 [0.0957–0.2644] |
| Heidelberg | ECG-only | 0.6202 [0.5886–0.6494] | 0.2418 [0.2140–0.2778] |
| Emory | ECG-only | 0.7783 [0.7764–0.7801] | 0.3272 [0.3237–0.3311] |

**Head-to-head (ECG-only, external):** DZHK — HEEDB wins (0.7357 vs 0.7088) ·
Heidelberg — MIMIC wins (0.7126 vs 0.6202) · Emory — HEEDB marginal (0.7783 vs 0.7745).

### Task 2 — DeLong test (ECG-only vs Fusion, dev cohorts)
| Side | Comparison | AUROC_ecg → AUROC_fusion | p |
|---|---|---|---|
| MIMIC | vs Fusion (784) | 0.7902 → 0.8081 | < 1e-5 |
| MIMIC | vs Fusion + labs (792) | 0.7902 → 0.8211 | < 1e-5 |
| HEEDB | vs Fusion (784) | 0.8404 → 0.8718 | < 1e-5 |

> **MIMIC 777 has point estimates only** (0.8021 / 0.4258) — it is not yet in
> `binary_evaluation.py`'s `MODEL_COLS`, so it has no bootstrap CI or DeLong test.
> The regenerated booster is at `outputs/eval6_mimic/fusion_model_mimic_777.pkl`;
> adding the row is a one-line change plus a re-run.

### Task 3 — Subgroup fairness (sex, age ≥ 65) + forest plot
Per cohort × model × {Male, Female, Age<65, Age≥65}: AUROC/AUPRC with 500-resample CIs (n ≥ 20). Consistent pattern: **Female > Male, Age<65 > Age≥65** on AUROC. Plot: `forest_plot_fairness.png`.

### Task 4 — Calibration (Brier + reliability diagram)
| Cohort | MIMIC Brier | HEEDB Brier |
|---|---|---|
| Internal (fusion 784) | 0.1676 | 0.1419 |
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
| MIMIC | ECG-only | 0.2321 | 0.5143 | 0.8688 | 0.3591 | 0.9260 | 0.4229 |
| MIMIC | Fusion (784) | 0.6644 | 0.5091 | 0.8865 | 0.3908 | 0.9267 | 0.4422 |
| MIMIC | Fusion + labs (792) | 0.6620 | 0.5272 | 0.8928 | 0.4127 | 0.9296 | 0.4630 |
| HEEDB | ECG-only | 0.3307 | 0.5471 | 0.8958 | 0.3890 | 0.9422 | 0.4547 |
| HEEDB | Fusion (784) | 0.7234 | 0.5845 | 0.9051 | 0.4276 | 0.9473 | 0.4939 |

Files: `supplementary_cms/*.png`. *Note: the directories still contain stale
pre-2026-09-21 files (`*Fusion_777*`, `*Fusion_p_labs_785*`) — the current ones are
`*Fusion_784*` and `*Fusion_p_labs_792*`.*

---

## B. Survival analysis experiments (real time-to-event, all 5 cohorts)

### Task 1b — Bootstrapped C-index (1,000 resamples; fast numba O(n·log n))
| Cohort | MIMIC-model C-index [95% CI] | HEEDB-model C-index [95% CI] |
|---|---|---|
| Internal (dev) | ECG 0.7762 [0.7722–0.7801] · **F784 0.7926** [0.7887–0.7963] · F+labs(792) **0.8050** [0.8014–0.8087] | ECG 0.8272 [0.8241–0.8299] · **F784 0.8568** [0.8542–0.8592] |
| DZHK (ECG) | 0.7135 [0.6304–0.7844] | 0.7398 [0.6547–0.8116] |
| Heidelberg (ECG) | 0.7030 [0.6767–0.7324] | 0.6060 [0.5769–0.6317] |
| Emory (ECG) | 0.7642 [0.7626–0.7661] | 0.7666 [0.7648–0.7683] |

### Task 2b — Paired bootstrap C-index test (ECG-only vs Fusion, 2,000 reps)
`diff = C(ECG) − C(Fusion)`; negative ⇒ fusion better. All p < 1e-4.
| Side | Fusion (784) | Fusion + labs (792) |
|---|---|---|
| MIMIC | −0.0164 [−0.0179, −0.0149] | −0.0288 [−0.0306, −0.0270] |
| HEEDB | −0.0296 [−0.0312, −0.0281] | — |

### Task 8 — Time-dependent AUROC (Day 30→365)
| Side | Model | IAUC | AUC@365 |
|---|---|---|---|
| MIMIC | ECG-only | 0.8030 | 0.7904 |
| MIMIC | Fusion (784) | 0.8184 | 0.8085 |
| MIMIC | Fusion + labs (792) | **0.8315** | **0.8216** |
| HEEDB | ECG-only | 0.8536 | 0.8415 |
| HEEDB | Fusion (784) | **0.8806** | **0.8730** |

Plot: `time_dependent_auroc.png`.

### Task 9 — 365-day calibration curve (KM observed vs predicted)
| Side | Mean predicted | Mean observed (KM) |
|---|---|---|
| MIMIC fusion (784) | 0.3674 | 0.1258 |
| HEEDB fusion (784) | 0.3126 | 0.1085 |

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

Same test cohort (test n = 101,543, 12.5 % prevalence). **Part A** is the deep-learning
eval6 pipeline (bootstrap 95 % CIs); **Part B** is the XGBoost / LightGBM feature sweep
(single-run point estimates, shown as `XGB → LGBM`; LGBM ≥ XGB in every run).

### A. eval6 pipeline — controlled 7-vs-14 comparison (2026-09-22)

Every row shares the **same embeddings** (`data/mimic_gpu4_embeddings`), the same
train/val/test split, and the same LightGBM recipe (`n_estimators=500, lr=0.05,
max_depth=6, num_leaves=31, min_child_samples=50, subsample=0.8, colsample_bytree=0.8,
scale_pos_weight=balanced, random_state=42`, early stopping 50 on val AUPRC). **The only
difference is the tabular block**, so these rows are directly comparable.

| # | Model | dim | Tabular block | AUROC [95 % CI] | AUPRC [95 % CI] |
|---|---|---|---|---|---|
| A1 | ECG-only | 768 | — | 0.7902 [0.7861–0.7946] | 0.4067 [0.3979–0.4160] |
| A2 | Fusion — 7 ICDs | 777 | age/sex + 7 core ICDs | 0.8021 *(point only)* | 0.4258 *(point only)* |
| A3 | **Fusion — 14 ICDs (primary)** | **784** | age/sex + 14 ICDs | **0.8081** [0.8040–0.8122] | **0.4316** [0.4224–0.4419] |
| A4 | Fusion + labs | 792 | 784 + 8 labs | 0.8211 [0.8173–0.8250] | 0.4662 [0.4570–0.4762] |

**Controlled read-out:** widening **7 → 14 ICDs** is worth **+0.0060 AUROC / +0.0058 AUPRC**
(A2 → A3, identical data and seed). Adding 8 labs on top of 784 is worth a further
+0.0130 / +0.0346 (A3 → A4) — but labs are excluded from all external work (missingness +
cross-cohort comparability), so **A4 is a MIMIC-only reference row**.

> **Reproducibility of A2.** The original 777 booster was overwritten by the 784 rebuild on
> 2026-09-21 and has been regenerated at `outputs/eval6_mimic/fusion_model_mimic_777.pkl`
> (recipe recorded in `outputs/eval6_mimic/fusion_777_recipe.json`). The regenerated model
> reproduces the original **exactly** (AUROC 0.8021 / AUPRC 0.4257), and the 784 booster
> rebuilt **byte-identical** to its pre-rebuild backup — the pipeline is deterministic.

### B. XGBoost / LightGBM feature sweep (799-family, includes admission history)

| # | Model / feature recipe | Dim | AUROC (XGB → LGBM) | AUPRC (XGB → LGBM) |
|---|---|---|---|---|
| B1 | Tabular-only — 6 labs + 9 ICDs (no BNP/troponin) | 23 | 0.7508 → 0.7523 | 0.3229 → 0.3263 |
| B2 | Tabular-only v3 — 6 labs + 14 ICDs + 3 admission | 31 | 0.7562 → 0.7577 **[0.754–0.762]** | 0.3245 → 0.3258 **[0.318–0.334]** |
| B3 | Fusion — 6 labs + 9 ICDs (no BNP/troponin) | 791 | 0.8083 → 0.8134 | 0.4406 → 0.4426 |
| B4 | **Fusion v3 — 6 labs + 14 ICDs + 3 admission + 6 lab-missing (final deployable)** | 799 | 0.8100 → **0.8164 [0.813–0.820]** | 0.4417 → **0.4457 [0.436–0.455]** |

**Read-out (feature-set evolution within the XGB/LGBM family):**
- Fusion 791 (B3) → 799 (B4): the 7 extra ICDs + 3 admission features + outlier cleaning
  are worth **+0.0030 AUROC / +0.0031 AUPRC**.
- Tabular-only moves the same way at a lower ceiling: 23-dim (B1) → 31-dim (B2) = +0.0054 / +0.0032.
- **ECG contribution** (deployable set): Fusion v3 0.8164 (B4) − Tabular v3 0.7577 (B2) = **+0.059 AUROC**.
- XGBoost sits ~0.001–0.005 below LightGBM for identical recipes.

> **Superseded rows.** Earlier revisions of this section showed a "Fusion + labs (785)" row at
> 0.8201 / 0.4654 and referenced rows 7–10 that no longer existed in the table (the prose had
> kept its original numbering after the table was trimmed). The current equivalents are
> **A4** (0.8211 / 0.4662 — supersedes 0.8201 / 0.4654, because the tabular block is now 14
> ICDs rather than 7) and **B2 / B4** (superseding the old "row 6 / row 10" references).
> All NT-proBNP / troponin-T recipes remain **excluded** from the deployable set
> (~94 % / 100 % missingness).

---

# External clinical fusion — DZHK / Heidelberg / Emory — 2026-09 (7 ICDs → 14 ICDs)

> **Question:** does the MIMIC **clinical** fusion transfer to the external cohorts, and does
> widening the comorbidity block from 7 to 14 ICDs help? Previously external validation was
> **ECG-only by design** (TRIPOD doc); this section tests adding the clinical tabular block.
>
> **Scope note:** external fusion is **clinical-only (no lab values)** for every cohort — see §1b.
>
> **⚠️ Read §3 caveat 1 before quoting these numbers.** The external ICD flags use an
> *inclusive* date comparison that lets same-day (index-encounter) codes count as history,
> whereas MIMIC excludes the index admission entirely. Both the 7-ICD and 14-ICD columns are
> affected equally, so the **7-vs-14 contrast is internally consistent, but the absolute
> external values are inflated**. The fix is identified in §3.1 and has not been applied yet.

## 1. Setup

| Component | Choice |
|---|---|
| ECG backbone | **MIMIC-GPU4** — `checkpoints/mimic_grid_365_allcause_regv2_simple/grid365_regv2_lr1em05_do0p2_fr500_nopw_gpu4/checkpoint_best.pt` |
| Embeddings | `outputs/embeddings_{dzhk,heidelberg,emory}_gpu4/` (768-dim) — **reused** for both feature sets, so no GPU re-extraction was needed |
| Fusion models applied | **frozen, not retrained**: `outputs/eval6_mimic/fusion_model_mimic_777.pkl` (777) and `fusion_model_mimic.pkl` (784) |
| Tabular — 7 ICDs (777) | `anchor_age`, `sex` (female = 1), `heart_failure`, `ckd`, `diabetes`, `hypertension`, `prior_mi`, `afib`, `stroke` → 768 + 9 |
| Tabular — 14 ICDs (784) | as above **plus** `hyperlipidemia`, `pad`, `valvular_heart_disease`, `congenital_heart_disease`, `abdominal_aortic_aneurysm`, `coronary_artery_disease`, `cancer` → 768 + 16 |
| Labs | **none** — excluded for every external cohort (§1b) |
| Temporal rule | comorbidity = 1 if the earliest code is **≤ ECG date** — ⚠️ inclusive, and *not* identical to MIMIC's (`dischtime < ecg_time`); see §3.1 |
| Missing flags | a cohort lacking a flag emits **NaN**, so LightGBM treats it as *missing* rather than *absent* |

**Feature sources per cohort**

| Cohort | N | Pos | age / sex | comorbidities | Flags available |
|---|---|---|---|---|---|
| Heidelberg | 2,464 | 417 | `02-Demografie` | ICD-10 history `04-Diagnosen` (`icd10_code`) | **14 / 14** |
| Emory | 651,460 | 69,730 | raw HEEDB metadata (join on `FileName`) | ICD-9/10 history `ICD_codes/` | **14 / 14** |
| DZHK | 995 | 47 | `baseline_date` / `basis_gebdatum` | baseline questionnaire `basis_*` + `prevalent_mi` / `prevalent_stroke` | **10 / 14** — valvular, congenital, AAA, cancer → NaN |

## 1b. Why lab values were NOT included in the external fusion

External fusion is **clinical-only** (777 = 768 ECG + 9 tabular, or 784 = 768 ECG + 16 tabular).
The reasons differ by cohort — and for DZHK availability is *not* the obstacle:

| Cohort | Lab data present in export? | Why labs are absent |
|---|---|---|
| **Heidelberg** | **Yes** — `lab_data.csv` (N2LABOR long format, 8 analytes) | Present but **excluded on coverage grounds**: strict MIMIC rule (`draw ≤ ecg_datetime`, ≤ 72 h) yields only **~17 %** per-analyte coverage (creatinine 17 %, K/Na/WBC 17–19 %, glucose 16 %, Hb 7 %, NT-proBNP 8 %, troponin ~0 %). A 7-lab block at ~17 % completeness would be mostly imputed and would not be comparable to MIMIC's 8-lab block. |
| **Emory (HEEDB)** | **No** — export dir `heedb_v5.0/ECG/I0006/` contains only `WFDB`, `metadata`, `ICD_codes`, `12SL_diagnoses` | **No laboratory tables exist in the export**, so there is nothing to extract. (If raw HEEDB labs are obtained later, the same 72 h rule can be applied.) |
| **DZHK** | **Partly** — the *eval export* `data/dzhk_external_eval/` has no lab tables, **but** the cohort-build CSV `/beegfs/homes/shegde/dzhk_acribis/dzhk_mace_cohort_old.csv` does carry `lab_kreatinin`, `lab_ntprobnp`, `lab_hstrop`, `lab_hdl`, `lab_ldl`, `lab_hba1c`, `lab_hscrp` | Labs **are** obtainable for DZHK, so they are excluded on **comparability grounds, not availability**. ⚠️ Earlier revisions of this document stated flatly that "no laboratory tables exist" for DZHK — that is true only of the eval export and has been corrected here. |

**Design reason (applies to all cohorts).** The fusion models used externally are the
**frozen MIMIC LightGBMs** (`fusion_model_mimic_777.pkl` / `fusion_model_mimic.pkl`),
applied as **transfer (not retrained)**. Their input contracts are fixed at 768 ECG + 9 or
16 tabular columns. Injecting a lab block would require either (a) retraining the fusion
head — which forfeits the "frozen MIMIC model" framing and, on external cohorts, risks
overfitting the small positive sets (DZHK 47 positives, Heidelberg 417) — or (b) a feature
space that no longer matches the MIMIC reference model.

**Decision (2026-09-21).** Labs are **deliberately excluded from every external cohort**, on
the grounds that their ~17 % strict-window coverage in Heidelberg is inadequate for a
like-for-like comparison against MIMIC's lab block, and that Emory has none. This is a
design decision, not a data limitation for DZHK.

**Consequence for interpretation.** The external deltas reflect **clinical-comorbidity-only**
fusion and remain directly comparable to the MIMIC `Fusion (777)` / `Fusion (784)` rows,
**not** to the MIMIC `Fusion + labs (792)` row.

## 2. Results — ECG-only vs clinical fusion (7 ICDs and 14 ICDs)

### 2a. 7 ICDs — frozen MIMIC 777 applied (n = 768 + 9)

| Cohort | N | ECG-only AUROC | Fusion(777) AUROC | Δ AUROC | ECG-only AUPRC | Fusion(777) AUPRC | Δ AUPRC |
|---|---|---|---|---|---|---|---|
| **Heidelberg** | 2,464 | 0.7126 | **0.7257** | **+0.0131** | 0.4389 | **0.4437** | +0.0048 |
| **Emory** | 651,460 | 0.7745 | **0.7781** | **+0.0036** | 0.3027 | **0.3178** | **+0.0151** |
| **DZHK** | 995 | 0.7088 | 0.6895 | −0.0193 | 0.1025 | 0.0892 | −0.0133 |

Bootstrap 95 % CIs and DeLong tests for these rows: `outputs/external_fusion777_bootstrap_ci.json`
(1,000 resamples). DeLong p: DZHK 0.271 (null) · Heidelberg **0.0117** · Emory **< 1e-4**.

### 2b. 14 ICDs — frozen MIMIC 784 applied (n = 768 + 16) ← current

| Cohort | N | ECG-only AUROC | Fusion(784) AUROC | Δ AUROC | ECG-only AUPRC | Fusion(784) AUPRC | Δ AUPRC |
|---|---|---|---|---|---|---|---|
| **Heidelberg** | 2,464 | 0.7126 | **0.7475** | **+0.0350** | 0.4389 | **0.4600** | **+0.0211** |
| **Emory** | 651,460 | 0.7745 | **0.7928** | **+0.0183** | 0.3027 | **0.3332** | **+0.0305** |
| **DZHK** ⚠️ | 995 | 0.7088 | 0.6834 | −0.0254 | 0.1025 | 0.0868 | −0.0158 |

⚠️ DZHK has only 10 / 14 flags (4 → NaN); treat as exploratory. No bootstrap CI yet for the
784 external rows.

### 2c. Effect of widening 7 → 14 ICDs (same cohorts, same embeddings, same ECG backbone)

| Cohort | Δ AUROC | Δ AUPRC |
|---|---|---|
| Heidelberg | **+0.0219** | **+0.0163** |
| Emory | **+0.0147** | **+0.0154** |
| DZHK | −0.0061 | −0.0025 |

**Pipeline validation:** the ECG-only numbers reproduce the published external results
(Heidelberg 0.7126, Emory 0.7745, DZHK 0.7088) — confirms embeddings/features/alignment.

**Read-out:** clinical fusion transfers **positively** on the two cohorts with real ICD
coding, and the gain is **2–4× larger with 14 ICDs than with 7** (Heidelberg +0.013 → +0.035
AUROC; Emory +0.004 → +0.018). On MIMIC the same widening is worth only +0.006 (§3 A2→A3),
so the external gain is disproportionate — either the extra flags genuinely matter more in
ICD-coded cardiology cohorts, or part of it is index-encounter coding (§3.1). **This
ambiguity is unresolved and must be settled before publication.** DZHK regresses (caveat 3).

## 3. Issues / caveats

### 3.1 ⚠️ SEVERE — the temporal rule is not the same as MIMIC's (unresolved)

MIMIC anchors comorbidity history on **discharge time, strictly before the ECG**:

```python
# extract_icd_features.py:200  — excludes the ENTIRE index admission
merged["dischtime"].isna() | (merged["dischtime"] < merged["ecg_time"])
```

Both external extractors instead use an **inclusive date comparison**:
- Heidelberg: `datum <= ecg_date` (date-only, inclusive)
- Emory: `RECORDED_DT <= ecg_time`, and `RECORDED_DT` is **date-only** — verified
  **0.0 %** of 200,000 sampled rows carry a time component, so every same-day code counts
  as history regardless of the ECG's time of day.

For a cardiology cohort whose ECG is often recorded *during* the index admission, this
admits **index-encounter codes** — i.e. the outcome can be encoded as a "prior"
comorbidity. Quantified on Heidelberg by recomputing with a strict `<` rule
(`check_external_icd_dates.py`):

| flag | current (`<=`) | strict (`<`) | patients whose **only** evidence is same-day |
|---|---|---|---|
| coronary_artery_disease | 43.6 % | 34.7 % | **8.9 pp** |
| prior_mi | 39.7 % | 31.2 % | **8.5 pp** |
| heart_failure | 32.8 % | 27.4 % | 5.4 pp |
| valvular_heart_disease | 19.1 % | 14.3 % | 4.8 pp |
| hyperlipidemia | 36.9 % | 32.1 % | 4.8 pp |
| hypertension | 49.1 % | 44.4 % | 4.7 pp |
| afib | 21.2 % | 16.8 % | 4.4 pp |
| cancer | 28.5 % | 28.0 % | 0.5 pp |

**Consequences.** (i) The 7-ICD column is leaky too (`prior_mi`, `heart_failure`,
`hypertension`, `afib` are all original 7), so this is not "7 clean vs 14 leaky".
(ii) But `coronary_artery_disease` — by far the worst offender — is one of the *added* 7,
so part of the 7 → 14 external gain is plausibly artifact rather than information.
(iii) The external values are therefore **inflated relative to MIMIC**, which biases in
favour of external fusion.

**Fix (not yet applied).** Heidelberg's source has a `zeit` column → combine `datum` +
`zeit` into a true datetime and compare against `ecg_datetime` (both safer *and* less lossy,
because same-day-but-before-ECG codes still count). Emory has no time component at all, so
strict `<` is the only option. Re-run both extractors, then re-apply both frozen models.

### 3.2 Other caveats

1. **Heidelberg labs were excluded.** Under the strict MIMIC rule (most-recent draw
   `≤ ecg_datetime` within 72 h) coverage is only **~17 %** (creatinine 17 %, K/Na/WBC
   17–19 %, glucose 16 %, Hb 7 %, NT-proBNP 8 %, troponin ~0 %). An earlier **82 %**
   figure used calendar-date logic and therefore **included labs drawn after the ECG**
   (leaky) — discarded. See **§1b**.
2. **DZHK — semantic shift *and* a flag gap.** Comorbidities come from the baseline
   *questionnaire* (`basis_*`), not ICD codes; only **10 / 14** flags exist (valvular,
   congenital, AAA, cancer → NaN); and the cohort is heart-failure–enriched
   (`basis_insuffizienz` ≈ 90 %). The ICD-trained model does not transfer → DZHK is
   **exploratory only**, and its 784 row is *not* a like-for-like 14-flag model.
3. **HEEDB `prior_mi` looks implausibly low** — test prevalence **0.5 %** vs Heidelberg
   39.7 % and Emory 13.7 %. Verify the ICD-9 `410/412` + ICD-10 `I21/I22/I251` patterns
   capture MGH coding before quoting the HEEDB 784 number.
4. **Emory extractor bugs (fixed).** (a) `raw.reindex(fn)` returns a **FileName-indexed**
   frame; assigning into a RangeIndex `meta` silently produced **all-NaN** — fixed with
   `reset_index(drop=True)`. (b) 26 k ECGs lack a time in `test_metadata` → age/sex/time
   are taken from the **raw metadata** via the `FileName` join. (c) `FileName`
   prefix/whitespace stripping required.
5. **Emory: 4.0 % of records have no ECG time** → all 14 flags forced to 0 for that slice
   (systematic negative bias). Emory embeddings also initially ran slowly on Turing
   (gpu-g3); switched to **Hopper (gpu-g5, 1 GPU)** → 651 k embeddings in ~17.5 min.
6. **Statistics.** The 7-ICD external rows **do** have 1,000-bootstrap CIs and DeLong tests
   (`external_fusion777_bootstrap_ci.json`); the **784 rows are still single-run point
   estimates** with no CI. DZHK has 47 positives → inherently noisy; its negative delta is
   **not** interpretable as real degradation (777 DeLong p = 0.271).
7. **External flag prevalences (%)** — Heidelberg: HF 33 · HTN 49 · prior-MI 40 · CAD 44 ·
   hyperlipidemia 37 · cancer 29 · AF 21 · valvular 19 · DM 15 · CKD 10 · stroke 9 · PAD 7 ·
   congenital 4 · AAA 3. Emory: HTN 61 · hyperlipidemia 47 · CAD 32 · valvular 30 · DM 23 ·
   cancer 21 · AF 20 · HF 20 · PAD 16 · CKD 16 · prior-MI 14 · stroke 11 · congenital 7 ·
   AAA 5. DZHK: HF 90 · HTN 46 · hyperlipidemia 44 · AF 30 · CAD 27 · CKD 17 · prior-MI 14 ·
   DM 12 · stroke 7 · PAD 3 (§ 4 flags NaN).
   Note the spread in the *core* flags too — `prior_mi` is 39.7 % (Heidelberg) vs 13.7 %
   (Emory) vs 0.5 % (HEEDB) — which tracks coding practice more than biology.

## 4. Artifacts & code

- **Results (14 ICDs):** `outputs/{dzhk,heidelberg,emory}_external_fusion784/` — each contains
  `external_fusion_results.json` (incl. `feature_set` + deltas), `prob_ecg_only.npy`,
  `prob_fusion784.npy`, `targets.npy`.
- **Results (7 ICDs, with CIs):** `outputs/{dzhk,heidelberg,emory}_external_fusion777/`
  (`prob_fusion777.npy`) + `outputs/external_fusion777_bootstrap_ci.json`.
- **Feature CSVs:** `outputs/{dzhk,heidelberg,emory}_fusion_features_14flag/*_fusion_features.csv`
  (17 cols: `sample_id`, `anchor_age`, `sex` + 14 flags; DZHK's 4 unavailable flags are NaN).
  The original 7-flag CSVs are preserved under `outputs/{...}_fusion_features/`.
- **Embeddings (shared by both feature sets):** `outputs/embeddings_{dzhk,heidelberg,emory}_gpu4/`.
- **Models:** `outputs/eval6_mimic/fusion_model_mimic_777.pkl` · `fusion_model_mimic.pkl` (784)
  · `fusion_model_mimic_labs.pkl` (792) · `fusion_777_recipe.json` (provenance).
- **Scripts:** `mimic_iv/src/mace_prediction/extract_{heidelberg,dzhk,emory}_fusion_features.py`,
  `apply_external_fusion.py`, `check_external_icd_dates.py` (temporal-rule audit),
  `slurm_scripts/mace_prediction/run_external_fusion_784.sh`,
  `run_external_gpu4_embeddings.sh`.

