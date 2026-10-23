# TRIPOD-AI Experiment Matrix — 1-year MACE, ECG-FM + Multimodal Late Fusion

**Generated:** 2026-09-29 · **Evaluation runs:** `eval6full_mimic` (job 719716),
`eval6full_heedb` (job 719717) · **Explainability:** job 704087 (`occlusion_saliency`),
704958 (`ecg_saliency`) · **Clinical utility / survival:** job 720061 (`clinical_utility`)

> **One backbone per side (2026-09-29).** Each side now reports only its own
> backbone's arms; externally the available 8 columns split 4 / 4. The DeLong and
> paired-C-index comparisons are same-provenance, and each row names its comparator.
> See §8 caveats 10–11 and §9.

This document maps every planned experiment block to its model, its saved
predictions, its results and its figures, so any number in the manuscript can be
traced to an artefact on disk.

---

## 1. Evaluation completeness — the coverage matrix

`binary_evaluation.py` emits an explicit cell for **every (cohort, arm)** pair this
side owns, with status `ok` / `missing` / `not_applicable` / `other_backbone` plus a
reason. Nothing is silently omitted.

| Side | ok | other_backbone | not_applicable | **missing** | cells |
|---|---|---|---|---|---|
| MIMIC (`eval6full_mimic`) | 19 | 12 | 0 | **0** | 31 |
| HEEDB (`eval6full_heedb`) | 17 | 12 | 0 | **0** | 29 |

MIMIC: 7 internal + (4 arms × 3 external) = 19. HEEDB: 5 internal + 12 = 17.The 12
`other_backbone` cells per side are the foreign columns that sit in the same external
dataframe but belong to the other backbone — recorded explicitly so they are provably
excluded deliberately rather than overlooked. **`missing = 0` means every arm that
should have predictions for a cohort does have them.**

Task-by-task row counts:

| Task | MIMIC side | HEEDB side | Notes |
|---|---|---|---|
| `coverage` | 31 | 29 | every owned cell, incl. `other_backbone` |
| `bootstrap_ci` | 19 | 17 | AUROC + AUPRC, 1,000× bootstrap |
| `bootstrap_cindex` | 19 | 17 | Harrell C-index + CI |
| `delong` | 12 | 12 | 4 cohorts × **3 pairings** |
| `paired_cindex` | 12 | 12 | same 3 pairings, paired bootstrap |
| `subgroup_fairness` | 4 | 4 | **champion fusion, internal only** × 4 subgroups |
| `calibration` | 19 | 17 | Brier + reliability, **every owned arm** |
| `confusion_matrices` | 19 | 17 | every owned arm (see §8 threshold policy) |
| `time_dependent_auroc` | 7 | 5 | internal cohorts only (IPCW) |
| `calibration_365d` | 4 | 4 | KM-observed vs predicted per cohort |

Figures per side: **13 PNG + 19/17 confusion matrices**, all `dpi=300`.
→ See **§2, "Figure index"** for the block-by-block map of every figure.

---

## 2. The 12 experiment blocks

AUROC unless stated. `M` = MIMIC-trained backbone/head, `H` = HEEDB-trained.

### Block 1 — MIMIC ECG-only and tabular-only (± labs)

| Arm | Dims | Composition | AUROC [95% CI] | AUPRC |
|---|---|---|---|---|
| ECG-only | – | ECG-FM head (MOR checkpoint) | **0.7902** [0.7861–0.7946] | 0.4067 |
| Tabular-only **+labs** | 31 | age, sex, 6 labs, 6 missing, 14 ICD, 3 adm | **0.7590** [0.7551–0.7632] | 0.3286 |
| Tabular-only **no labs** | 19 | age, sex, 14 ICD, 3 adm | **0.7055** [0.7009–0.7099] | 0.2590 |
| Tabular-only deployable | 16 | age, sex, 14 ICD | 0.7032 [0.6985–0.7076] | 0.2594 |

Labs contribute **+0.0535 AUROC** over the matched no-labs set.

**Models:** `outputs/tripod_variants/mimic_tabular{31,19,16}/model.pkl`
**Predictions:** `…/{test,val,train}_preds.npy` (+ `_labels.npy`, `feature_names.json`)
**Results:** `…/results.json` → projected into
`outputs/eval6full_mimic/all_metrics.json`

### Block 2 — HEEDB ECG-only and tabular-only

| Arm | Dims | AUROC [95% CI] | AUPRC |
|---|---|---|---|
| ECG-only (HEEDB `prob_ecg_only`) | – | **0.8404** [0.8371–0.8433] | 0.4008 |
| Tabular-only (16) | 16 | **0.7686** [0.7652–0.7720] | 0.2948 |
| Tabular-only 7-ICD (9) | 9 | 0.7357 [0.7320–0.7391] | 0.2480 |

HEEDB has **no routine-laboratory table**, so only the no-labs variants exist
(hence 5 internal arms vs MIMIC's 7).

**Models:** `outputs/tripod_variants/heedb_tabular{16,9}/model.pkl`
**Backbone:** `heedb_v5/checkpoints/finetune_heedb_cosine_v5_rawnorm/checkpoint_best.pt`

### Block 3 — MIMIC external ECG-only (MOR backbone)

| Cohort | n | AUROC [95% CI] | AUPRC |
|---|---|---|---|
| DZHK | 995 | 0.7088 [0.6257–0.7782] | 0.1025 |
| Heidelberg | 2,464 | 0.7126 [0.6836–0.7437] | 0.4389 |
| Emory | 651,460 | 0.7745 [0.7726–0.7764] | 0.3027 |

**Logits:** `outputs/eval_{dzhk,heidelberg,emory}_gpu4/outputs_test.npy` (+ `_header.pkl`)
**Backbone:** `checkpoints/mimic_grid_365_allcause_regv2_simple/grid365_regv2_lr1em05_do0p2_fr500_nopw_gpu4/checkpoint_best.pt`

### Block 4 — HEEDB external ECG-only (head-to-head)

| Cohort | n | AUROC [95% CI] | AUPRC |
|---|---|---|---|
| DZHK | 995 | **0.7357** [0.6500–0.8070] | 0.1575 |
| Heidelberg | 2,464 | 0.6202 [0.5886–0.6494] | 0.2418 |
| Emory | 651,460 | **0.7783** [0.7764–0.7801] | 0.3272 |

**Logits:** `outputs/eval_{dzhk,heidelberg,emory}_heedb_rawnorm/outputs_test.npy`

> **Blocks 3 and 4 are a deliberate two-model panel**, not a duplicated table.
> Each backbone was applied zero-shot to all three cohorts:
> `run_submit_evals_now.sh` (GPU4) and `run_submit_evals_heedb_rawnorm.sh` (HEEDB).
> Both are stored as first-class columns (`prob_ecg_only`, `prob_ecg_only_heedb`)
> and both get CIs, DeLong, subgroups, calibration and confusion matrices.

### Block 5 — External tabular-only (blocks 3/4 analogue)

16 matched features (age, sex, 14 ICD) — identical feature set internally and
externally, so this is a like-for-like deployment test.

| Cohort | MIMIC-trained | HEEDB-trained | MIMIC internal ref |
|---|---|---|---|
| DZHK | 0.5497 | 0.5394 | |
| Heidelberg | 0.5492 | 0.5546 | |
| Emory | **0.7013** | 0.6159 | 0.7032 |

**Emory transfers essentially perfectly (0.7013 vs 0.7032 internal). Heidelberg and
DZHK collapse to chance under BOTH backbones** — so the failure is a property of the
cohort/covariates, not of the training cohort.
**Artifacts:** `outputs/tripod_variants/external_tabular16*/{dzhk,emory,heidelberg}/preds.npy`
**Evidence:** `outputs/tripod_variants/external_covariates.json`

### Block 6 — Fusion 1 (ECG + demos + 14 ICD) = 784, internal

| Side | AUROC [95% CI] | AUPRC |
|---|---|---|
| MIMIC | **0.8081** [0.8040–0.8122] | 0.4316 |
| HEEDB | **0.8718** [0.8692–0.8745] | 0.4617 |

**Models:** `outputs/eval6full_mimic/fusion_model_mimic.pkl`,
`outputs/eval6full_heedb/fusion_model_heedb.pkl`
**Feature matrix (SHAP):** `…/X_fusion_{mimic,heedb}_test.npz`

### Block 7 — Fusion 1 (784) external, both backbones

| Cohort | MIMIC-trained | HEEDB-trained |
|---|---|---|
| DZHK | 0.6834 | **0.7255** |
| Heidelberg | **0.7475** | 0.6302 |
| Emory | **0.7928** | 0.7632 |

**Predictions:** `outputs/{cohort}_external_fusion784/prob_fusion784.npy`,
`outputs/{cohort}_external_fusion784_heedb/prob_fusion784.npy`

### Block 8 — MIMIC Fusion 2 (784 + labs + missing) = 792

**0.8211 [0.8173–0.8250]**, AUPRC 0.4662 — the best MIMIC arm.
MIMIC-only: HEEDB and all external cohorts have no usable lab table.
**Model:** `outputs/eval6full_mimic/fusion_model_mimic_labs.pkl`

### Block 9 — Fusion 1 with the original 7 ICDs = 777, internal

| Side | AUROC [95% CI] | AUPRC | vs 784 |
|---|---|---|---|
| MIMIC | 0.8021 [0.7977–0.8062] | 0.4257 | −0.0060 |
| HEEDB | 0.8653 [0.8626–0.8679] | 0.4487 | −0.0065 |

The 14-ICD set beats the 7-ICD set on **both** sides; both still beat ECG-only
(DeLong p < 1e-300). 7 ICDs = `heart_failure, ckd, diabetes, hypertension,
prior_mi, afib, stroke`.
**Models:** `outputs/eval6full_mimic/fusion_model_mimic_777.pkl`,
`outputs/tripod_variants/heedb_fusion777/model.pkl`
**Recipe:** `outputs/eval6_mimic/fusion_777_recipe.json`

### Block 10 — Fusion 1 (777) external, both backbones

| Cohort | MIMIC-trained | HEEDB-trained |
|---|---|---|
| DZHK | 0.6895 | **0.7152** |
| Heidelberg | **0.7257** | 0.6202 |
| Emory | **0.7781** | 0.7495 |

**Predictions:** `outputs/{cohort}_external_fusion777{,_heedb}/prob_fusion777.npy`

### Blocks 11 & 12 — Subgroup analysis

**Design (2026-09-29):** the **champion multimodal fusion model only**, on the
**primary internal test sets only** (MIMIC, HEEDB), split by the two demographic
boundaries that matter in cardiovascular medicine — biological sex (Male / Female)
and age (<65 / ≥65). Nothing else is stratified. Each of the 4 subgroups reports
**AUROC, AUPRC and the survival C-index, each with a 1000-replicate bootstrap 95 % CI**:
4 rows per side. External cohorts are excluded by design, so blocks 11 and 12 are
covered by one table.

> This **supersedes** the earlier all-arms, all-cohort, AUROC-only version (which
> emitted 124 / 116 rows). The old rows are not retained in `all_metrics.json`.

**Results:** `all_metrics.json → subgroup_fairness` (+ `subgroup_design` records the spec)
**Figure:** `forest_plot_subgroup_fusion.png` (and `forest_subgroup_{side}_{cohort}.png`
in `outputs/clinical_utility/` for the internal cohorts)

### Figure index — where every plot for the 12 blocks is saved

There is deliberately **no one-figure-per-block** layout. Blocks 3/4/5/7/10 are
*arm comparisons within a cohort*, so they share the per-cohort panels; each panel
draws **every** applicable arm, which is why a single figure serves several blocks.

**Master panels** — `outputs/eval6full_mimic/` and `outputs/eval6full_heedb/`,
13 PNG each, all `dpi=300`:

| Figure | Blocks covered | Content |
|---|---|---|
| `calibration_mimic.png` | 1, 6, 8, 9 | reliability curves, 7 internal MIMIC arms |
| `calibration_heedb.png` | 2, 6, 9 | reliability curves, 5 internal HEEDB arms |
| `calibration_{dzhk,heidelberg,emory}.png` | 3, 4, 5, 7, 10 | reliability curves, 8 external arms each |
| `dca_{mimic,heedb,dzhk,heidelberg,emory}.png` | same as calibration | decision-curve analysis + Treat All / Treat None |
| `time_dependent_auroc.png` | 1, 2, 6, 8, 9 | IPCW time-dependent AUROC — **internal cohorts only** |
| `calibration_365d.png` | all | KM-observed vs predicted at 365 d, per cohort |
| `forest_plot_subgroup_fusion.png` | 11, 12 | **champion fusion, internal cohorts only** — forest of AUROC / AUPRC / C-index for Male, Female, Age<65, Age≥65, each with a 1000-bootstrap 95% CI, against the cohort's overall value. Supersedes the all-arms `forest_plot_fairness.png` |
| `shap_summary_fusion_{mimic,heedb}.png` | 6, 8 (MIMIC), 6 (HEEDB) | SHAP for the fusion heads |
| `shap_summary_plots.png` | 1, 2 | SHAP for the tabular arms |
| `supplementary_cms/*.png` | all | **19 (MIMIC) / 17 (HEEDB)** confusion matrices, one file per (cohort, arm) this side owns; 1500×1350 px |

Arm coverage of the cohort panels was checked against `all_metrics.json`: 7 internal
arms on MIMIC, 5 on HEEDB, and **4** per external cohort (this side's backbone only).

> **Layout rule — at most 2 panels per row.** Journal figures are scaled to a fixed
> page width (~7.2 in), so what decides panel legibility is **columns per row**, not
> nominal inches: a 28-in figure with 4 panels in one row is reduced ~4x onto the page
> (≈1.75 in panels), while the same 4 panels as a 2×2 at 14 in are reduced ~2x
> (≈3.5 in panels). All grid figures therefore use **2 columns**, via
> `fig_layout.paper_grid(n)`; 12-lead ECG panels use 6 rows × 2 columns (limb leads
> left, precordial right), consistent with the saliency overlay figures. Panel heights
> are chosen so the full figure stays ≤ ~12 in and fits a page after downscaling.
> Single-axes figures (DCA, per-arm confusion matrices) are unaffected.

**Separate figure directories:**

| Path | Blocks | Content |
|---|---|---|
| `outputs/tripod_metrics/km_quartiles_{mimic,heedb}.png` | 6, 9 | risk-quartile Kaplan–Meier curves |
| `outputs/occlusion_saliency/` (8 PNG + `lead_significance.{csv,json}`) | 1, 2, 6, 9 | occlusion saliency: heatmap, per-lead bar, by-quartile (2×2), example (6×2) |
| `outputs/ecg_saliency/` (8 PNG + `.npz`/`.json`) | 1, 2, 6, 9 | attention overlaid on the ECG + occlusion strip |
| `outputs/calibration_v2/` (`summary.json`, `maps/*.joblib`, `calibrated_*.npz`) | all | **calibration maps** feeding §4 — not figures, but every Brier score traces here |

> **Format caveat for submission.** Every figure is **PNG at 300 dpi only** — there
> is no PDF/SVG/TIFF export anywhere in `outputs/`. Most journals accept 300 dpi
> raster, but several request vector or ≥300 dpi TIFF/LZW for line art. If the target
> journal requires it, the panels need a re-run with a different `savefig` extension
> (no recomputation involved).

---

## 3. Full results table (`bootstrap_ci`)

### Internal

| Cohort | Arm | AUROC | AUPRC |
|---|---|---|---|
| MIMIC | Fusion + labs (792) | **0.8211** | 0.4662 |
| MIMIC | Fusion (784) | 0.8081 | 0.4316 |
| MIMIC | Fusion 7-ICD (777) | 0.8021 | 0.4257 |
| MIMIC | ECG-only (MIMIC-GPU4) | 0.7902 | 0.4067 |
| MIMIC | Tabular-only (31, +labs) | 0.7590 | 0.3286 |
| MIMIC | Tabular-only (19, no labs) | 0.7055 | 0.2590 |
| MIMIC | Tabular-only (16, deploy) | 0.7032 | 0.2594 |
| HEEDB | Fusion (784) | **0.8718** | 0.4617 |
| HEEDB | Fusion 7-ICD (777) | 0.8653 | 0.4487 |
| HEEDB | ECG-only | 0.8404 | 0.4008 |
| HEEDB | Tabular-only (HEEDB 16) | 0.7686 | 0.2948 |
| HEEDB | Tabular-only (HEEDB 7-ICD) | 0.7357 | 0.2480 |

### External (8 arms per cohort)

| Cohort | ECG M / H | Tab16 M / H | F784 M / H | F777 M / H |
|---|---|---|---|---|
| DZHK | 0.7088 / **0.7357** | 0.5497 / 0.5394 | 0.6834 / **0.7255** | 0.6895 / **0.7152** |
| Heidelberg | **0.7126** / 0.6202 | 0.5492 / 0.5546 | **0.7475** / 0.6302 | **0.7257** / 0.6202 |
| Emory | 0.7745 / **0.7783** | **0.7013** / 0.6159 | **0.7928** / 0.7632 | **0.7781** / 0.7495 |

### The three pre-specified pairings — DeLong on AUROC

All three pairings are **same-provenance**: for a given side and cohort, the Fusion,
Tabular and ECG slots all come from that side's own backbone. The `Tabular` slot is the
**feature-matched** arm (age, sex, 14 ICD), because Fusion 1 is 768 ECG + age/sex +
14 ICD — so Fusion-vs-Tabular isolates the ECG contribution.

**MIMIC side** (MIMIC-trained arms throughout, including externally):

| Cohort | Fusion vs Tabular | Fusion vs ECG | ECG vs Tabular |
|---|---|---|---|
| MIMIC | **+0.1049** | **+0.0179** | **+0.0870** |
| DZHK | **+0.1337** | −0.0254 (p=0.121) | **+0.1591** |
| Heidelberg | **+0.1983** | **+0.0350** | **+0.1634** |
| Emory | **+0.0915** | **+0.0183** | **+0.0732** |

**HEEDB side** (HEEDB-trained arms throughout, including externally):

| Cohort | Fusion vs Tabular | Fusion vs ECG | ECG vs Tabular |
|---|---|---|---|
| HEEDB | **+0.1032** | **+0.0314** | **+0.0718** |
| DZHK | **+0.1862** | −0.0102 (p=0.539) | **+0.1963** |
| Heidelberg | **+0.0756** | +0.0099 (p=0.282) | **+0.0657** |
| Emory | **+0.1473** | **−0.0151** | **+0.1624** |

Bold = p < 0.05. Every fusion-vs-tabular and ECG-vs-tabular comparison is significant
everywhere; the **fusion-vs-ECG** margin is the fragile one.

### The same three pairings — paired bootstrap on the C-index

| Side | Cohort | Fusion − Tabular | Fusion − ECG | ECG − Tabular |
|---|---|---|---|---|
| MIMIC | MIMIC | **+0.1071** | **+0.0164** | **+0.0907** |
| MIMIC | DZHK | **+0.1380** | −0.0214 (p=0.092) | **+0.1594** |
| MIMIC | Heidelberg | **+0.1954** | **+0.0308** | **+0.1646** |
| MIMIC | Emory | **+0.0925** | **+0.0170** | **+0.0755** |
| HEEDB | HEEDB | **+0.1062** | **+0.0296** | **+0.0766** |
| HEEDB | DZHK | **+0.1804** | −0.0113 (p=0.466) | **+0.1917** |
| HEEDB | Heidelberg | **+0.0689** | +0.0074 (p=0.388) | **+0.0614** |
| HEEDB | Emory | **+0.1420** | **−0.0140** | **+0.1560** |

> **Interpretation.** Adding the ECG to the feature-matched tabular model is worth
> **+0.07 to +0.20 AUROC/C-index** everywhere — a large, consistent, highly significant
> gain. Adding *tabular data to the ECG* is worth far less: **+0.016 to +0.035**, and
> on DZHK (both backbones) and on Heidelberg with the HEEDB backbone it is not
> significant at all. On Emory with the HEEDB backbone the fusion is **significantly
> worse** than ECG-only (−0.0151 AUROC, −0.0140 C-index). So the multimodal gain is
> real but modest, and it does not transport uniformly.
>
> **No DZHK fusion comparison is significant**, including the nominally better
> HEEDB-trained arms. DZHK should remain a negative / exploratory result.

### Subgroup results — champion fusion, internal cohorts

| Side | Subgroup | n | AUROC [95% CI] | AUPRC | C-index [95% CI] |
|---|---|---|---|---|---|
| MIMIC | Male | 52,467 | 0.7909 [0.7853–0.7964] | 0.4285 | 0.7752 [0.7699–0.7805] |
| MIMIC | Female | 49,076 | **0.8261** [0.8206–0.8316] | 0.4361 | **0.8110** [0.8059–0.8160] |
| MIMIC | Age<65 | 50,725 | **0.8258** [0.8197–0.8319] | 0.3812 | **0.8145** [0.8086–0.8201] |
| MIMIC | Age≥65 | 50,818 | 0.7788 [0.7732–0.7843] | 0.4579 | 0.7604 [0.7555–0.7655] |
| HEEDB | Male | 79,230 | 0.8738 [0.8705–0.8772] | 0.4937 | 0.8569 [0.8536–0.8601] |
| HEEDB | Female | 71,300 | 0.8670 [0.8624–0.8711] | 0.4134 | 0.8540 [0.8497–0.8580] |
| HEEDB | Age<65 | 94,112 | **0.8980** [0.8941–0.9017] | 0.4539 | **0.8874** [0.8838–0.8911] |
| HEEDB | Age≥65 | 56,418 | 0.8038 [0.7994–0.8084] | 0.4656 | 0.7860 [0.7820–0.7903] |

> Age is the larger effect on both sides: performance is **4–9 AUROC points lower in
> the ≥65 group**. Sex differences are small on HEEDB (0.7 pts) and modest on MIMIC
> (3.5 pts, favouring women). All 95 % CIs are non-overlapping for the age split on
> both cohorts, so the age gap is real rather than sampling noise.

---

## 4. Calibration (Brier) — every arm

**Policy (2026-09-24 decision): recalibrated probabilities are primary, raw numbers
are reported alongside.** A monotone post-hoc map is fit on the **validation** split
and applied to **test**; test labels are never used for fitting. Isotonic regression
was selected over Platt scaling on **validation** Brier for all 10 maps, but Platt was
consistently within ~0.001 (MIMIC 784: 0.08870 isotonic vs 0.08894 Platt), so the
choice is not load-bearing.

Script: `calibrate_all_arms.py` → `outputs/calibration_v2/`
(`summary.json`, `maps/*.joblib`, `calibrated_{side}_{cohort}.npz`).

### Why recalibration is necessary

The LightGBM arms are trained with class balancing (`scale_pos_weight`), which
multiplies predicted risk by ~3x. MIMIC test, n=101,543, observed prevalence 12.51%:

| Arm | mean predicted | pred / obs |
|---|---|---|
| Tabular-only (19) | 0.4400 | **3.52x** |
| Tabular-only (16, deploy) | 0.4258 | **3.40x** |
| Tabular-only (31, +labs) | 0.4218 | **3.37x** |
| Fusion (784) | 0.3674 | **2.94x** |
| Fusion 7-ICD (777) | 0.3642 | **2.91x** |
| Fusion + labs (792) | 0.3553 | **2.84x** |
| ECG-only (MIMIC-GPU4) | 0.1365 | 1.09x ✔ |

**What is and is not affected.** AUROC, AUPRC, C-index, DeLong, subgroup AUROC, DCA
and the confusion matrices are **rank-based and therefore invariant** under a monotone
recalibration — every number in §3 stands exactly as printed. Brier scores and the two
calibration figures are **not** invariant.

### Brier: raw → calibrated (isotonic, fit on validation)

**Internal cohorts**

| Cohort | Arm | raw | calibrated | pred/obs raw → cal |
|---|---|---|---|---|
| MIMIC | ECG-only (MIMIC-GPU4) | 0.09354 | **0.09156** | 1.09x → 1.00x |
| MIMIC | Tabular-only (31, +labs) | 0.19674 | **0.09734** | 3.37x → 1.01x |
| MIMIC | Tabular-only (19, no labs) | 0.21062 | **0.10253** | 3.52x → 1.02x |
| MIMIC | Tabular-only (16, deploy) | 0.19801 | **0.10249** | 3.40x → 1.02x |
| MIMIC | Fusion (784) | 0.16761 | **0.08929** | 2.94x → 1.00x |
| MIMIC | Fusion + labs (792) | 0.15885 | **0.08640** | 2.84x → 1.00x |
| MIMIC | Fusion 7-ICD (777) | 0.16691 | **0.08989** | 2.91x → 1.00x |
| HEEDB | ECG-only (HEEDB-v5) | 0.09063 | **0.07804** | 2.03x → 1.03x |
| HEEDB | Tabular-only (HEEDB 16) | 0.19686 | **0.08645** | 3.60x → 1.00x |
| HEEDB | Tabular-only (HEEDB 7-ICD) | 0.20982 | **0.08964** | 3.76x → 1.00x |
| HEEDB | Fusion (784) | 0.14190 | **0.07324** | 2.89x → 1.03x |
| HEEDB | Fusion 7-ICD (777) | 0.14114 | **0.07448** | 2.82x → 1.02x |

**External cohorts** — the map is fit internally and applied zero-shot, so this is a
genuine test of calibration transport. M/H = MIMIC-trained / HEEDB-trained.

| Cohort | Arm | raw | calibrated | pred/obs raw → cal |
|---|---|---|---|---|
| DZHK | ECG-only (M) | 0.06510 | 0.05600 | 2.92x → 2.71x |
| DZHK | ECG-only (H) | 0.08288 | 0.05529 | 4.92x → 2.64x |
| DZHK | Fusion (784, M) | 0.17922 | 0.05523 | 7.49x → **2.32x** |
| DZHK | Fusion (784, H) | 0.17697 | 0.05288 | 7.32x → **2.24x** |
| DZHK | Tabular-only (16, M) | 0.17235 | 0.05330 | 8.01x → **2.10x** |
| DZHK | Tabular-only (16, H) | 0.27927 | 0.06401 | 10.31x → **2.98x** |
| Heidelberg | ECG-only (M) | 0.12298 | 0.12193 | 0.87x → 0.80x |
| Heidelberg | ECG-only (H) | 0.15671 | 0.14502 | 1.66x → 1.04x |
| Heidelberg | Fusion (784, M) | 0.21361 | 0.11819 | 2.63x → 0.93x |
| Heidelberg | Fusion (784, H) | 0.31015 | 0.14914 | 3.10x → 1.21x |
| Heidelberg | Tabular-only (16, M) | 0.26316 | 0.14568 | 2.97x → 1.02x |
| Emory | ECG-only (M) | 0.08659 | 0.08525 | 0.93x → 0.90x |
| Emory | ECG-only (H) | 0.09482 | 0.08354 | 1.99x → 0.98x |
| Emory | Fusion (784, M) | 0.14902 | 0.08273 | 3.06x → 0.96x |
| Emory | Fusion (784, H) | 0.15647 | 0.08593 | 2.96x → 0.92x |
| Emory | Tabular-only (16, H) | 0.21806 | 0.09895 | 3.76x → 1.08x |

> **DZHK does not calibrate on transport.** Every DZHK arm stays at **2.1–3.0x**
> over-prediction after calibration, while Heidelberg and Emory land at 0.92–1.21x.
> The cause is a base-rate mismatch the map cannot absorb: DZHK's observed 365-day
> MACE rate is **4.72%** against MIMIC's 12.51%. This is an honest external-validation
> finding and belongs in the manuscript — it does not indicate a pipeline fault.

### Arms with no calibration map — none

**Every arm is now calibrated: 13/13 arms, 36/36 (cohort, arm) rows available.**

Both ECG-only heads needed a validation run because their directories held only test
logits. Identical inference in both cases — same checkpoint, data dir, config and batch
size, with `valid_subset=val` — writing `outputs_val.npy` alongside the untouched test
artifacts:

| Arm | Script | Job | Time | Validation confirmation |
|---|---|---|---|---|
| HEEDB ECG-only | `run_eval_heedb_val_rawnorm.sh` | 705031 | 5m42s | 2.01x on val vs 2.03x on test |
| MIMIC ECG-only | `run_eval_mimic_gpu4_val.sh` | 706970 | 3m38s | 1.10x on val vs 1.09x on test |

Alignment was checked, not assumed: for HEEDB the val logits load 147,170 samples
matching `val_prob_*` in `calib_heedb.npz`; for MIMIC `val_y` from `calib_mimic.npz` is
**byte-identical** to the run's own `targets_val.npy` (97,382 rows).

| Arm | raw | calibrated | ratio |
|---|---|---|---|
| MIMIC ECG-only (internal) | 0.09354 | **0.09156** | 1.09x → **1.00x** |
| MIMIC ECG-only, Heidelberg | 0.12298 | 0.12193 | 0.87x → 0.80x |
| MIMIC ECG-only, Emory | 0.08659 | 0.08525 | 0.93x → 0.90x |
| HEEDB ECG-only (internal) | 0.09063 | **0.07804** | 2.03x → **1.03x** |
| HEEDB ECG-only, Heidelberg | 0.15671 | 0.14502 | 1.66x → **1.04x** |
| HEEDB ECG-only, Emory | 0.09482 | 0.08354 | 1.99x → **0.98x** |

MIMIC ECG-only barely moves because it was never class-balanced — the point of fitting
its map is a uniform table with no documented exception, not a correction.

### Tooling — how to refit calibration without a full re-run

Recalibration changes **only** Task 4. `run_calibration_only.py` re-runs just that task
and merges the `calibration` key into the existing `all_metrics.json`, preserving every
other block:

```bash
python mimic_iv/src/mace_prediction/run_calibration_only.py \
  --results_dir outputs/eval6full_mimic --calib_dir outputs/calibration_v2
```

This is sound because the other blocks are demonstrably invariant (verified by exact
list equality against a pre-change run), and the script *enforces* it — it compares the
before/after documents and aborts if any key other than `calibration` moved. It also
refuses to run without an existing `all_metrics.json` (it merges, it does not evaluate)
and writes via a temp file so a crash cannot truncate the metrics.

That buys ~2 minutes instead of ~4.5 h. `run_calibration` itself is shared with the full
evaluation, so the two paths cannot drift. Arm labels come from `arm_registry.py`, a
dependency-free module so the helper scripts no longer import `binary_evaluation` and
drag in matplotlib/dcurves/scikit-survival/lifelines just to look up a name.

**Figures:** `calibration_{mimic,heedb,dzhk,heidelberg,emory}.png` — per arm,
**calibrated curve solid with both Brier scores in the legend and the raw curve faint
behind it**; `calibration_365d.png` — KM-observed vs predicted, calibrated primary;
`dca_{cohort}.png` — all arms + Treat All/None (unchanged, rank-invariant).

---

## 5. Explainability

`outputs/occlusion_saliency/` — occlusion (ablation) saliency, 200 patients per
cohort stratified by predicted risk (50/quartile), 12 leads × 25 time-windows.
Validity check `max |Δp| = 0.0` on both cohorts.
`dP = p(x) − p(x with lead occluded)`; positive = the lead supports the prediction.

| Cohort | n sig. / 12 | Supports (dP > 0) | Opposes (dP < 0) |
|---|---|---|---|
| MIMIC | 5 | V2 +0.0087, V1 +0.0061, III +0.0016 | II −0.0057, aVR −0.0040 |
| HEEDB | 8 | V6 +0.0044, V1 +0.0042, V5 +0.0028 | II −0.0085, aVR −0.0054, aVF −0.0032, aVL −0.0012, III −0.0009 |

**Replicating across cohorts:** V1 supports (p = 9.3e-05 / 3.1e-03); **II and aVR
oppose** with the strongest effects of any lead (II p = 1.6e-08 / 3.5e-19).
**Not replicating:** V2 is significant only in MIMIC (p = 0.12 in HEEDB); V5/V6
only in HEEDB. So the defensible claim is V1 as positive evidence plus II/aVR with
opposite polarity — not blanket precordial dominance.

`outputs/occlusion_saliency/lead_significance.{csv,json}`

**Saliency drawn on the ECG itself** — `outputs/ecg_saliency/` (job 704958), the
model's **attention overlaid directly on the waveform** (red heat-map behind the
trace, ECG drawn on top) plus a thin **occlusion Δp** strip beneath, for a high-risk
positive case and a low-risk negative control. Attention = where it looks
(correlational); occlusion = which lead × 100 ms window it needs (causal).
Files: `saliency_overlay_{positive,negative}_{mimic,heedb}.png`,
`saliency_compare_{cohort}.png`, `attention_ecg_{cohort}.png`.
See `docs/EXPLAINABILITY_IG_REJECTION.md` §5 for the extraction details and caveats.

**Integrated Gradients was evaluated and rejected** — see
`docs/EXPLAINABILITY_IG_REJECTION.md`.

---

## 6. Clinical utility & survival

Generated by `clinical_utility.py` → **`outputs/clinical_utility/`** (job 720061;
previous runs 717073, 708725). Writes **only** to that directory — nothing under
`outputs/eval6full_*`, `outputs/tripod_metrics/` or `outputs/calibration_v2/` is touched.

> **Re-run 2026-09-29 (job 720061).** The class definitions changed with the
> one-backbone-per-side rule, so the previous `clinical_utility.json` was moved aside
> (its `comparison_key` values were unchanged while the arms under them were not, which
> would have let the resume logic keep stale numbers). All 24 pairings were recomputed.

### What was already there, and what this added

| # | Artifact | Before | Now |
|---|---|---|---|
| 1 | Harrell C-index + 95% CI | metric existed (`bootstrap_cindex`, all arms × all 4 cohorts/side), **no figure** | `cindex_forest_*.png` — per arm, plus the 3 paired comparisons |
| 1b | Bootstrapped p for the jump | **only ECG-vs-fusion** | the same **3 pairings** as the eval (Fusion–Tabular, Fusion–ECG, ECG–Tabular), as **C-index**, per cohort and side — identical to `all_metrics.json → paired_cindex` |
| 2 | KM curves | MIMIC + HEEDB internal only, one arm, **no number-at-risk**, no external | 8 figures, 3 model classes each, **number-at-risk tables**, all 4 cohorts |
| 3 | 365-day calibration | figure existed, **no Brier score** | `calibration365_brier_*.png` with Brier in title + legend |
| 4 | DCA | **already complete** across all 4 cohorts | not regenerated (see `dca_{cohort}.png`) |
| 5 | Subgroup forest | dev cohort only, all arms, AUROC only | **internal cohorts only** (champion fusion) — see §3 and Blocks 11–12. External cohorts are skipped with a message rather than emitting an empty subgroup panel |

### Output files (26 PNG + `clinical_utility.json`)

```
outputs/clinical_utility/
  km_{side}_{cohort}.png                     8 files — 3 panels (ECG / tabular /
                                             fusion), 3 risk TERTILES, 365 d,
                                             number-at-risk tables
  cindex_forest_{side}_{cohort}.png          8 files — left: C-index forest, this
                                             side's arms + 95% CI; right: the 3
                                             paired ΔC-index comparisons
  calibration365_brier_{side}_{cohort}.png   8 files — predicted vs KM-observed, with
                                             the Brier score
  forest_subgroup_{side}_{cohort}.png        2 files — INTERNAL cohorts only
                                             (mimic_mimic, heedb_heedb)
  clinical_utility.json                      every number in the figures
```

`{side}` ∈ `{mimic, heedb}`, `{cohort}` ∈ `{mimic|heedb, dzhk, heidelberg, emory}`.
`forest_subgroup_*` is written for the two internal cohorts per side (MIMIC, HEEDB);
the six external files no longer exist — see the §6 artifact table above.

### The three model classes per (side, cohort)

The `Tabular` slot is the **feature-matched** arm (age, sex, 14 ICD) — the same
non-ECG features Fusion 1 carries, so Fusion-vs-Tabular isolates the ECG contribution.
Fusion and ECG follow the side's own backbone, so the HEEDB build's external panels use
the HEEDB-trained models and the MIMIC build's use the MIMIC-trained ones:

| side | cohort | ECG-only | tabular | fusion |
|---|---|---|---|---|
| MIMIC | MIMIC | `prob_ecg_only` | `prob_tabular16` | `prob_fusion` |
| HEEDB | HEEDB | `prob_ecg_only` | `prob_tabular_heedb16` | `prob_fusion` |
| MIMIC | external | `prob_ecg_only` | `prob_tabular16` | `prob_fusion` |
| HEEDB | external | `prob_ecg_only_heedb` | `prob_tabular16_heedb` | `prob_fusion_heedb` |

> MIMIC additionally has the lab-augmented tabular arm (`prob_tabular31`, 31 features).
> It is **not** feature-matched to Fusion 1 (which carries no labs), so it is **not** the
> `Tabular` slot in the pairings. It is still reported as its own arm in the C-index
> forest and in §3.

### Sign convention — read this before quoting a ΔC

`paired_cindex_test` returns `risk1 − risk2`, and the existing `paired_cindex` rows in
`all_metrics.json` pass **ECG first**, so `diff_cindex = -0.0164` for Fusion (784)
*means fusion is better by 0.0164* — it reads as the opposite. Verified:
0.7762 − 0.7926 = −0.0164.

Every row in `clinical_utility.json` therefore carries an explicit unambiguous label
(`"Fusion (784) minus ECG-only (MIMIC-GPU4)"`) and a `comparison_key`, and the figure
axis states **"> 0 means the first arm is better"**.

> **A labelling defect, fixed and verified in job 717073.** The first corrected run
> labelled comparisons by class only (`"Tabular-only minus ECG-only"`). On the external
> cohorts **two** backbones exist per class, so that label does not say which pair was
> tested. Labels now name the resolved arms — e.g. on the HEEDB build at Heidelberg:
>
> ```
> Tabular-only (16, HEEDB) minus ECG-only (HEEDB-v5)     ← not "Tabular-only minus ECG-only"
> Fusion (784, HEEDB) minus Tabular-only (16, HEEDB)
> Fusion (784, HEEDB) minus ECG-only (HEEDB-v5)
> ```
>
> The resume logic keys on a stable `comparison_key` (the class-level token) while the
> display label carries the resolved arms, and pre-schema rows are dropped on load so a
> re-run cannot accumulate duplicates. **All 24 ΔC values were re-checked against the
> previous run and are identical** — the bootstrap is deterministic (`n_boot=2000`,
> `seed=42`), so this relabelling changed no number.

### Results — paired C-index comparisons

The 24 numbers (8 side×cohort × 3 pairings) are tabulated **once, in §3**, under *"The
same three pairings — paired bootstrap on the C-index"*. `clinical_utility.json`
reproduces them exactly, because both read the same arms with the same
`n_boot=2000, seed=42`, and the C-index values themselves are read from
`all_metrics.json` rather than recomputed.

**Reading:** fusion beats the feature-matched tabular-only arm everywhere, significantly,
on both sides — by **+0.07 to +0.20** where the comparison is `Fusion − Tabular` and by
**+0.06 to +0.16** for `ECG − Tabular`. The **Fusion − ECG** margin is the fragile one:
+0.016 to +0.035 where significant, **not significant** on DZHK (both backbones) and on
Heidelberg with the HEEDB backbone, and significantly **negative** on Emory with the
HEEDB backbone (−0.0140).

### KM and 365-day calibration

- **Risk tertiles** (T1–T3) from the AI risk score; tertile *n* and event counts are in
each legend, and both the T1-vs-T3 and overall log-rank p are in each panel title.
- **Brier at 365 days** per cohort, on the calibrated probabilities: MIMIC 0.08929,
DZHK 0.05523, Heidelberg 0.11819, Emory 0.08273 (MIMIC side); HEEDB 0.07324,
DZHK 0.05288, Heidelberg 0.14914, Emory 0.08593 (HEEDB side) — fusion arm.

> **DZHK power caveat.** DZHK has **47 events (4.7%)**, so tertile KM curves carry ~16
events each and the log-rank tests are severely underpowered. Included deliberately
with the number-at-risk table making the sparsity visible; **do not** treat a
non-significant DZHK log-rank as evidence of no effect.

---

## 7. Reproducing

```bash
# 1. variants (tabular 31/19/16, HEEDB 16/9/777, external deployment)
sbatch slurm_scripts/mace_prediction/run_tripod_variants.sh        # job 703775

# 2. HEEDB-backbone embeddings for the external cohorts (GPU)
sbatch slurm_scripts/mace_prediction/run_extract_emb_external_heedb.sh   # 704080
python mimic_iv/src/mace_prediction/deploy_external_heedb.py            # HEEDB fusion externally

# 3. assemble the full evaluation inputs (reads eval6_*, writes eval6full_*)
python mimic_iv/src/mace_prediction/build_eval6full.py

# 4. full TRIPOD-AI evaluation, both sides
#    Tasks: coverage / bootstrap CIs / C-index / 3 pairings (DeLong + paired
#    C-index) / champion-fusion subgroups / calibration / DCA / SHAP / confusion
#    matrices / time-dependent AUROC / 365-day calibration.
#    Each side reports ONLY its own backbone.
sbatch slurm_scripts/mace_prediction/run_eval6full_mimic.sh        # 719716
sbatch slurm_scripts/mace_prediction/run_eval6full_heedb.sh        # 719717

# 5. complete confusion-matrix coverage (arms with no development-cohort threshold)
python mimic_iv/src/mace_prediction/add_confusion_matrices.py

# 6. explainability
sbatch slurm_scripts/mace_prediction/run_occlusion_saliency.sh     # 704087
sbatch slurm_scripts/mace_prediction/run_ecg_saliency_overlay.sh    # 704958

# 7. clinical utility / survival (KM + number-at-risk, C-index forest,
#    the same 3 pairings, 365-day calibration with Brier) — both sides, all cohorts.
#    Subgroup forest is internal-cohorts-only and is produced in step 4.
sbatch slurm_scripts/mace_prediction/run_clinical_utility.sh        # 720061

# 8. calibration refit WITHOUT a full re-run (Task 4 only, ~2 min vs ~2 h)
python mimic_iv/src/mace_prediction/calibrate_all_arms.py
python mimic_iv/src/mace_prediction/run_calibration_only.py \
  --results_dir outputs/eval6full_mimic --calib_dir outputs/calibration_v2

# 9. audits
python mimic_iv/src/mace_prediction/verify_ecg_baseline.py
python mimic_iv/src/mace_prediction/audit_tripod_experiments.py
```

> `generate_tripod_metrics.py` is **superseded** by `clinical_utility.py`. It read the
> legacy `eval6_*` directories and the `xgb_*_v3_clean` predictions, covers only the two
> internal cohorts, produces no number-at-risk table, and its `tripod_metrics/` output
> does not carry the C-index forest or the Brier scores. Keep its output as the earlier
> record; use `clinical_utility.py` for the paper.

**Safety net:** `outputs/_backup_20260929_prebackbonesplit/` holds the pre-2026-09-29
state — the six source files (`arm_registry`, `binary_evaluation`, `clinical_utility`,
`calibration_report`, `add_confusion_matrices`, `calibrate_all_arms`), both
`all_metrics.json`, both `supplementary_cms/` trees, the 13+13 `eval6full` figures, the
32 clinical-utility figures, and the mislabelled HEEDB confusion matrix kept as the
evidence for caveat 8.

---

## 8. Caveats and open items

1. **Confusion-matrix threshold policy.** Task 7 tunes each arm's operating point on
   the development cohort. The 4 HEEDB-trained arms do not exist in either internal
   cohort, so they use a **fixed 0.5**, recorded in each row as
   `threshold_source="fixed_0.5"`. A threshold tuned on an external cohort would be
   optimistically biased. Alternative: source them from the HEEDB internal fusion
   models (`heedb_v5/outputs/fusion_v5_rawnorm_784/lgbm_fusion.pkl`).
2. **External DeLong uses the MIMIC ECG-only baseline** for all fusion arms,
   including the HEEDB-trained ones. Testing those against the HEEDB ECG-only is a
   one-line change if preferred.
3. **`Tabular-only (16, deploy)` vs `(19, no labs)`** differ by the 3 admission
   features, which no external EHR provides. The internal↔external tabular
   comparison is therefore the **16**-feature arm on both sides.
4. **DZHK tabular-only is semantically invalid** but retained for transparency
   (4 of 14 flags are entirely NaN; `heart_failure` prevalence 89.8% vs 20–33%).
5. **Heidelberg tabular collapse is unexplained** and deliberately not
   characterised in the docs pending a cohort-definition review. Verified facts:
   alignment is correct (`metadata.label == targets.npy`, `sample_id` order equal),
   `age` univariate AUROC 0.5155, all 14 flags 0.437–0.580, and the collapse
   persists with a no-labs model.
6. **Legacy calibration keys are mislabelled in `outputs/eval6_*/calib_*.npz`.** The
   stored validation/test arrays are correct but their key names are **off by one
   arm**. Verified empirically — each array is byte-identical to a different arm's
   column in `results_dfs.pkl`:

   | stored key | actually holds |
   |---|---|
   | `test_prob_777` | `prob_fusion` → the **784** arm |
   | `test_prob_785` | `prob_fusion_labs` → the **792** arm |
   | `test_prob_core777` | `prob_fusion_777` → the **777** arm |

   The old `calibrate_fusion_models.py` trusted these names literally, so
   `outputs/calibration/calibration_summary.json` labels the 784 map `"Fusion (777)"`
   and the 792 map `"Fusion + labs (785)"`. **The arithmetic in that directory is
   correct; only the labels are wrong** — its 2.92→0.94 ratio and 0.1676→0.0893 Brier
   are the **784** arm, not 777. `calibrate_all_arms.py` encodes the corrected mapping
   in `LEGACY_KEYS` and leaves the old directory untouched.
7. **Calibration coverage: complete.** All 13 arms / 36 (cohort, arm) rows carry a
   validation-fit map; `calibration_method = "none (no val predictions)"` no longer
   appears. See §4.
8. **The HEEDB build mislabelled its ECG-only arm** — *fixed in code*. `prob_ecg_only`
   is side-dependent in a non-obvious way, verified against the source artifacts:

   | cohort | `prob_ecg_only` actually holds | correct label |
   |---|---|---|
   | MIMIC (internal) | MIMIC-trained head | ECG-only (MIMIC-GPU4) |
   | **HEEDB (internal)** | **HEEDB-trained head** (AUROC 0.8404) | **ECG-only (HEEDB-v5)** |
   | external (both builds) | MIMIC-trained backbone | ECG-only (MIMIC-GPU4) |

   External `prob_ecg_only` is **byte-identical across both builds**, i.e. it is the
   MIMIC-trained arm in the head-to-head, so only the *internal HEEDB* row needed
   renaming. The shared `MODEL_COLS` registry named the column
   "ECG-only (MIMIC-GPU4)" unconditionally, so every HEEDB-side metric row, figure
   title and confusion-matrix filename (`HEEDB__ECG-only_MIMIC-GPU4__*.png`) quoted
   the wrong model. Labels now go through `resolve_label(side, col, cohort)` — a
   single choke point also used by `calibrate_all_arms.py`, so the calibration
   summary keys can never drift from the evaluation's labels again.
9. **`calibration_365d.png` plotted the wrong arm on the external panels** — *fixed*.
   Task 9 hardcoded `p = df["prob_fusion"]` for every cohort in `fusion_cohorts`.
   For DZHK / Heidelberg / Emory that column is the **MIMIC-trained** 784 arm —
   verified byte-identical across `eval6full_mimic` and `eval6full_heedb`
   (`max|diff| = 0.0`), and distinct from `prob_fusion_heedb`. So
   `outputs/eval6full_heedb/calibration_365d.png` shows the MIMIC-trained model in
   its three external panels, and the panels carry no arm label to reveal it. This
   affects **only that figure and its `calibration_365d` rows** — the per-arm Brier
   rows in `calibration` are correctly labelled. The HEEDB internal panel is correct.
10. **External comorbidity flags leak the index encounter — OPEN, not fixed.**
    MIMIC excludes the whole index admission (`dischtime < ecg_time`), but the
    Heidelberg and Emory extractors use an **inclusive, date-only** comparison, which
    admits index-encounter codes as "prior" comorbidity. On Heidelberg, 8.9 pp of
    `coronary_artery_disease` and 8.5 pp of `prior_mi` rest on same-day-only evidence.
    External values are therefore **inflated relative to MIMIC, biasing in favour of
    external fusion** — and part of the documented 7-ICD → 14-ICD external gain is
    plausibly artefact. The 7-ICD set is affected too. Full detail, per-flag table and
    the proposed fix: **`docs/data_preprocessing.md` §9**.
11. **One backbone per side (2026-09-29).** Each side now reports only its own
    backbone's arms. Externally the 8 available columns split 4 / 4; the foreign four
    appear in the coverage matrix with status `other_backbone` so nothing vanishes
    unexplained. The DeLong / paired-C-index comparator is now **same-provenance**
    (the row names its comparator) — previously a hardcoded `prob_ecg_only` tested the
    HEEDB-trained fusion arms against the MIMIC-trained ECG baseline. Two Heidelberg
    rows lose significance as a result. See §9.

---

## 9. Models of record — never delete, and the artifact policy

> Absorbed from `ARTIFACT_INDEX.md`, which now lives in
> `docs/_quarantine_20260929/`.

**The one rule:** *"superseded" and "unreproducible" do not mean "unreferenced".*
Grep `docs/` for a path before removing it. Two earlier cleanup attempts were withdrawn
after exactly this check.

**Models of record — these back every number in the manuscript and cannot be
regenerated cheaply.**

| What | Path |
|---|---|
| MIMIC ECG-FM backbone (MOR) | `checkpoints/mimic_grid_365_allcause_regv2_simple/grid365_regv2_lr1em05_do0p2_fr500_nopw_gpu4/checkpoint_best.pt` (31 G dir) |
| HEEDB ECG-FM backbone (MOR) | `heedb_v5/checkpoints/finetune_heedb_cosine_v5_rawnorm/checkpoint_best.pt` (9.6 G dir) |
| MIMIC ECG test + val logits | `outputs/mimic_gpu4_internal/` |
| HEEDB ECG test + val logits | `outputs/heedb_v5_rawnorm_internal/` |
| External ECG logits | `outputs/eval_{dzhk,heidelberg,emory}_{gpu4,heedb_rawnorm}/` |
| Calibration maps | `outputs/calibration_v2/` (12 maps + `summary.json`) |

**Live vs historical outputs.**

| Directory | Status |
|---|---|
| `outputs/eval6full_{mimic,heedb}/` | live — written by `run_eval6full_*.sh` |
| `outputs/calibration_v2/`, `clinical_utility/`, `occlusion_saliency/`, `ecg_saliency/` | live |
| `outputs/tripod_variants/` | live — variant models + external deployment |
| `outputs/eval6_{mimic,heedb}/` | **historical** — input to `build_eval6full.py` |
| `outputs/tripod_metrics/` | **historical** — superseded by `clinical_utility/` |
| `outputs/calibration/` | **historical** — superseded by `calibration_v2/`; caveat 6 |
| `outputs/final_eval_365d_ogb{,_strict,_nopw}/` | **historical** — `..._nopw_gpu4` is the live MOR eval; easily confused |
| `outputs/embeddings_*_ogb*/` | **historical** — superseded by `embeddings_*_{gpu4,heedb_rawnorm}` |
| `outputs/_backup_*`, `outputs/_quarantine_*` | safety nets — keep |

> All five MIMIC and ten HEEDB checkpoint directories are referenced by ≥ 1 file. There
> is no reference-graph basis for deleting any of them: that needs an explicit
> per-checkpoint supersession decision.
>
> Cleanup inside `outputs/` was never about space — it is 8.7 G of a 2.2 T workspace
> (0.4 %). It is about not mistaking a superseded artifact for a current one.

---

## 10. Pretraining ablation — what does ECG-FM pretraining contribute?

**Status:** training and test-set evaluation complete (2026-10-16). Bootstrap CIs and
paired tests **not yet run** — every Δ below is a point estimate.

### 10.1 Question

Every block in §2 fine-tunes an ECG foundation-model encoder. This section asks what that
pretraining is actually worth. The control is the **identical architecture trained from
random initialisation**, on the **identical split**, with the **identical recipe** — so
initialisation is the only free variable.

### 10.2 Design — paired within each split

| Pair | Split | Pretrained arm | Scratch arm |
|---|---|---|---|
| **MIMIC** | `archives/allcause_horizon_365d_data.sqsh` | `grid365_regv2_lr1em05_do0p2_fr500_nopw_gpu4` | `grid365_regv2_scratch_do0p2_nofreeze_gpu4` |
| **HEEDB (full cohort)** | `heedb_v5/data/heedb_fairseq_full` | `finetune_heedb_cosine_v5_full12_1xh100` | `finetune_heedb_cosine_v5_full12_scratch_1xh100` |

Within each pair the two arms share one learning-rate schedule, one split and one
preprocessing pipeline, so the comparison isolates initialisation. The scratch arms differ
only in `model_path=null`, `no_pretrained_weights=true`, `feature_grad_mult=1.0` and
`freeze_finetune_updates=0`.

The two pairs are **not** comparable to each other (different cohorts, different tasks, and
the MIMIC split differs from the HEEDB split).

### 10.3 Results — test set

| Arm | n | prevalence | AUROC | AUPRC |
|---|---:|---:|---:|---:|
| MIMIC — pretrained | 101,543 | 0.1251 | **0.7902** | **0.4067** |
| MIMIC — scratch | 101,543 | 0.1251 | 0.7456 | 0.3282 |
| HEEDB full — pretrained | 1,267,343 | 0.1155 | **0.8550** | **0.4660** |
| HEEDB full — scratch | 1,267,343 | 0.1155 | 0.8271 | 0.4019 |
| HEEDB small — pretrained *(reference)* | 150,530 | 0.1081 | 0.8404 | 0.4008 |

### 10.4 Deltas

| Comparison | ΔAUROC | ΔAUPRC |
|---|---:|---:|
| Pretraining gain, MIMIC (same split) | **+0.0446** | **+0.0784** |
| Pretraining gain, HEEDB full (same split) | **+0.0279** | **+0.0641** |
| HEEDB small → full cohort (different test sets) | +0.0146 | +0.0652 |

**Reading.** Pretraining helps on both cohorts. MIMIC gains more, which is expected because
MIMIC-IV-ECG is part of the pretraining corpus — **MIMIC's Δ is therefore an upper bound,
and HEEDB's +0.0641 AUPRC is the clean estimate of transfer gain.** Separately, 7× more
HEEDB data (177,968 → 1,499,141 patients) buys +0.0146 AUROC but +0.0652 AUPRC: the
data-scaling benefit is concentrated in the positive class, which is what matters at ~11.5 %
prevalence.

### 10.5 Quality control

Both reference arms reproduce their published values **exactly**, which validates the
evaluation path end to end:

| Arm | Ablation eval | Published |
|---|---|---|
| MIMIC pretrained | 0.7902 / 0.4067 | §2 Block 1: 0.7902 / 0.4067 ✓ |
| HEEDB small pretrained | 0.8404 / 0.4008 | §2 Block 2: 0.8404 / 0.4008 ✓ |

### 10.6 Caveats

1. **No confidence intervals.** Deltas are point estimates. Do not claim significance until
   §10.7 is done.
2. **MIMIC's Δ is an upper bound** — corpus contamination (§10.4). The HEEDB pair is the
   clean test, since no HEEDB patient appears in pretraining.
3. **The HEEDB small-cohort row is not paired with the others.** It was evaluated on the
   small cohort's own split, which differs from `heedb_fairseq_full`. The small→full
   comparison is therefore a data-scaling observation across different held-out sets, not a
   like-for-like test. Both numbers are individually sound.
4. **ECG-only arms.** The ablation covers the ECG-only head, not the fusion arms. Whether
   the pretraining gain survives fusion is untested.

### 10.7 Outstanding

- Bootstrap CIs and paired tests: DeLong on AUROC and paired bootstrap on AUPRC for both
  pairs. Tooling exists in `binary_evaluation.py::bootstrap_ci` / `delong_test`.
- Optional strengthening: evaluate both HEEDB models on a **common** test set (the full
  cohort's test split, excluding patients the small-cohort model trained on), which turns
  the small→full row into a like-for-like comparison.

### 10.8 Reproducing

Evaluation is driven by one parameterised script; outputs follow
`docs/RUN_OUTPUT_LAYOUT.md` (`outputs/runs/<side>_<run_id>/<cohort>/eval/<arm>/`).

```bash
ARM=mimic_pretrained  sbatch slurm_scripts/mace_prediction/run_ablation_eval.sh
ARM=mimic_scratch     sbatch slurm_scripts/mace_prediction/run_ablation_eval.sh
ARM=heedb_pretrained  sbatch slurm_scripts/mace_prediction/run_ablation_eval.sh
ARM=heedb_scratch     sbatch slurm_scripts/mace_prediction/run_ablation_eval.sh
ARM=heedb_small       sbatch slurm_scripts/mace_prediction/run_ablation_eval.sh
```

`heedb_small` mounts `archives/heedb_fairseq_raw5s.sqsh` live (the live directory
`heedb_v5/data/heedb_fairseq_raw` is absent but the archive restores it exactly). Squashed
data is always mounted in place, never unpacked.

> **Reading the eval outputs.** fairseq-signals writes `outputs_test.npy` /
> `targets_test.npy` as **headerless raw float32 dumps** — `np.load()` fails on them. Use
> the companion `*_header.pkl` (`{'shape': ..., 'dtype': 'float32'}`) together with
> `np.fromfile(...).reshape(...)`. Values are logits; apply a sigmoid. A truncated read
> (job still writing) shows up as a prevalence mismatch against a sibling arm on the same
> test set — always cross-check prevalence first.
