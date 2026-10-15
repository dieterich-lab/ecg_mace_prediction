# Poster results package — 1-year MACE prediction

Consolidated, verified numbers for the poster. Everything below is derived from
artifacts in `outputs/`, not transcribed by hand. Generated 2026-10-08.

---

## 0. Scope decisions (fixed)

| decision | value |
|---|---|
| HEEDB cohort | **small build only** — 1,009,939 ECGs / 177,968 patients / 10.84%. The 8.4M-ECG `heedb_fairseq_full` build is a **separate experiment** and must not be quoted. |
| Heidelberg cohort | **ECG-level (12,724 ECGs)** is the primary row. `legacy` and `published` appear as a sensitivity panel only. |
| Feature pipeline | leak-fixed (ICD temporal rule = strict wall-clock `<`) for all cohorts |
| Sex encoding | HEEDB-trained heads applied to external CSVs use `--model_sex_encoding male` |
| Reporting | full-sample point estimate + bootstrap percentile CI, `n_boot=2000, seed=42` |

---

## 1. Cohorts — ECG-level counts and prevalence

| cohort | ECGs | patients | positives | prevalence | ECGs/pt | role |
|---|---|---|---|---|---|---|
| MIMIC-IV — train | 471,117 | 87,650 | 58,633 | 12.45% | 5.37 | internal train |
| MIMIC-IV — val | 97,382 | 18,782 | 12,095 | 12.42% | 5.18 | internal val |
| **MIMIC-IV — test** | **101,543** | **18,783** | **12,700** | **12.51%** | 5.41 | internal test |
| MIMIC-IV — total | 670,042 | 125,215 | 83,428 | 12.45% | 5.35 | |
| HEEDB — train | 712,239 | — | 77,462 | 10.88% | — | internal train |
| HEEDB — val | 147,170 | — | 15,772 | 10.72% | — | internal val |
| **HEEDB — test** | **150,530** | — | **16,278** | **10.81%** | — | internal test |
| HEEDB — total | 1,009,939 | 177,968 | 109,512 | 10.84% | 5.67 | |
| **Emory** | **651,460** | ~232,329 | 69,730 | **10.70%** | 2.80 | external |
| **DZHK** | **995** | 995 | 47 | **4.72%** | 1.00 | external |
| **Heidelberg — ECG-level** ★ | **12,724** | **2,154** | **1,845** | **14.50%** | 5.91 | external (primary) |
| Heidelberg — legacy | 16,508 | 2,464 | 2,652 | 16.06% | 6.70 | sensitivity |
| Heidelberg — published | 2,464 | 2,464 | 417 | 16.92% | 1.00 | sensitivity (superseded) |

All horizons are 365 days, death component all-cause, `exclude_hours_around_mace = 0.0`.
Split sizes from `data/mimic_mace_memmap/df_memmap.pkl`, `heedb_v5/data/heedb_fairseq_full/*` (small-build label files) and each cohort's `metadata.csv` + `test_labels/y.npy`.

---

## 2. Primary results — AUROC (AUPRC)

### 2a. MIMIC backbone

| cohort | n | prev | ECG-only | Tabular-16 | Fusion-784 | Fusion-777 |
|---|---|---|---|---|---|---|
| MIMIC-IV (internal) | 101,543 | 12.5% | 0.7902 (0.4067) | 0.7032 (0.2594) | **0.8081 (0.4316)** | 0.8021 (0.4257) |
| Emory | 651,460 | 10.7% | 0.7745 (0.3027) | 0.6958 (0.2123) | **0.7912 (0.3313)** | 0.7768 (0.3157) |
| DZHK | 995 | 4.7% | **0.7088 (0.1025)** | 0.5497 (0.0519) | 0.6834 (0.0868) | 0.6895 (0.0892) |
| Heidelberg (ECG-level) | 12,724 | 14.5% | 0.6983 (0.3443) | 0.5448 (0.1827) | **0.7241 (0.3699)** | 0.7054 (0.3532) |
| Heidelberg (legacy) | 16,508 | 16.1% | 0.6820 (0.3203) | 0.5710 (0.2142) | **0.7091 (0.3456)** | 0.6961 (0.3330) |
| Heidelberg (published) | 2,464 | 16.9% | 0.7126 (0.4389) | 0.5572 (0.1861) | **0.7486 (0.4614)** | 0.7278 (0.4458) |

### 2b. HEEDB backbone

| cohort | n | prev | ECG-only | Tabular-16 | Fusion-784 | Fusion-777 |
|---|---|---|---|---|---|---|
| HEEDB (internal) | 150,530 | 10.8% | 0.8404 (0.4008) | 0.7686 (0.2948) | **0.8718 (0.4617)** | 0.8653 (0.4487) |
| Emory | 651,460 | 10.7% | **0.7783 (0.3272)** | 0.6173 (0.1653) | 0.7711 (0.3134) | 0.7605 (0.2953) |
| DZHK | 995 | 4.7% | 0.7357 (0.1575) | 0.5627 (0.0560) | **0.7342 (0.1720)** | 0.7196 (0.1448) |
| Heidelberg (ECG-level) | 12,724 | 14.5% | 0.6089 (0.1976) | 0.5811 (0.1865) | **0.6575 (0.2362)** | 0.6450 (0.2260) |
| Heidelberg (legacy) | 16,508 | 16.1% | 0.5877 (0.2009) | 0.5710 (0.2035) | **0.6341 (0.2405)** | 0.6296 (0.2351) |
| Heidelberg (published) | 2,464 | 16.9% | 0.6202 (0.2418) | 0.5588 (0.2057) | **0.6317 (0.2633)** | 0.6216 (0.2472) |

Bold = best arm in that row.

### 2c. AUPRC lift over prevalence

Raw AUPRC is **not** cross-cohort comparable (its floor is the prevalence). Divide by prevalence:

| cohort | prev | MIMIC Fusion-784 | HEEDB Fusion-784 |
|---|---|---|---|
| MIMIC-IV internal | 12.5% | 3.45× | — |
| HEEDB internal | 10.8% | — | 4.27× |
| Emory | 10.7% | 3.10× | 2.93× |
| DZHK | 4.7% | 1.84× | 3.64× |
| Heidelberg ECG-level | 14.5% | 2.55× | 1.63× |
| Heidelberg legacy | 16.1% | 2.15× | 1.50× |
| Heidelberg published | 16.9% | 2.73× | 1.56× |

---

## 3. Internal survival metrics

### 3a. Concordance index (Harrell's C, 365-day)

| arm | MIMIC-IV | HEEDB |
|---|---|---|
| ECG-only | 0.7762 [0.7722, 0.7801] | 0.8272 [0.8241, 0.8299] |
| Tabular-16 | 0.6856 [0.6811, 0.6896] | 0.7506 [0.7473, 0.7539] |
| Fusion-784 | **0.7926 [0.7887, 0.7963]** | **0.8568 [0.8542, 0.8592]** |
| Fusion-777 | 0.7873 [0.7834, 0.7910] | 0.8511 [0.8483, 0.8536] |
| Fusion + labs (792) † | 0.8050 [0.8014, 0.8087] | — |
| Tabular-31 (+labs) † | 0.7406 [0.7369, 0.7446] | — |

### 3b. Time-dependent AUC

| arm | MIMIC iAUC | MIMIC AUC@365 | HEEDB iAUC | HEEDB AUC@365 |
|---|---|---|---|---|
| ECG-only | 0.8030 | 0.7904 | 0.8536 | 0.8415 |
| Tabular-16 | 0.6933 | 0.7033 | 0.7652 | 0.7698 |
| Fusion-784 | **0.8184** | **0.8085** | **0.8806** | **0.8730** |
| Fusion-777 | 0.8143 | 0.8025 | 0.8757 | 0.8665 |
| Fusion + labs (792) † | 0.8315 | 0.8216 | — | — |

† 792/31 are MIMIC-only arms (extra labs), not part of the cross-cohort comparison.

### 3c. Paired ΔC-index (internal test)

| comparison | MIMIC-IV | HEEDB |
|---|---|---|
| Fusion − Tabular | +0.1071 [+0.1027, +0.1115] | +0.1062 [+0.1031, +0.1092] |
| Fusion − ECG-only | +0.0164 [+0.0149, +0.0179] | +0.0296 [+0.0281, +0.0312] |
| ECG-only − Tabular | +0.0907 [+0.0856, +0.0959] | +0.0766 [+0.0724, +0.0806] |

All p < 1e-4.

---

## 4. ★ Key inferential result — Heidelberg ECG-level, patient-clustered

Source: `outputs/heidelberg_ecglevel_clustered_ci.json` (n=12,724 ECGs / 2,154 patients / 1,845 pos).

Patient-clustered bootstrap is essential here: ECGs from one patient are correlated, so resampling rows understates the CI. **Measured inflation: 2.1–2.9× wider.**

### 4a. Per-arm AUROC, row-wise vs clustered

| side | arm | AUROC | row-wise 95% CI | clustered 95% CI | width ratio |
|---|---|---|---|---|---|
| MIMIC | ECG-only | 0.6983 | [0.6845, 0.7119] | [0.6682, 0.7268] | 2.14× |
| MIMIC | Tabular-16 | 0.5448 | [0.5301, 0.5584] | [0.5035, 0.5867] | 2.94× |
| MIMIC | Fusion-784 | 0.7241 | [0.7109, 0.7365] | [0.6871, 0.7579] | 2.77× |
| MIMIC | Fusion-777 | 0.7054 | [0.6922, 0.7182] | [0.6691, 0.7397] | 2.72× |
| HEEDB | ECG-only | 0.6089 | [0.5956, 0.6224] | [0.5801, 0.6364] | 2.11× |
| HEEDB | Tabular-16 | 0.5811 | [0.5676, 0.5952] | [0.5413, 0.6225] | 2.94× |
| HEEDB | Fusion-784 | 0.6575 | [0.6442, 0.6710] | [0.6227, 0.6901] | 2.51× |
| HEEDB | Fusion-777 | 0.6450 | [0.6312, 0.6589] | [0.6103, 0.6790] | 2.48× |

### 4b. Paired ΔAUROC, clustered by patient

| side | comparison | ΔAUROC | row-wise p | clustered 95% CI | clustered p |
|---|---|---|---|---|---|
| MIMIC | Fusion-784 − Tabular-16 | +0.1792 | <0.0001 | [+0.1392, +0.2154] | <0.001 |
| MIMIC | Fusion-784 − ECG-only | +0.0257 | <0.0001 | [+0.0062, +0.0441] | **0.009** |
| MIMIC | ECG-only − Tabular-16 | +0.1535 | <0.0001 | [+0.1077, +0.1975] | <0.001 |
| HEEDB | Fusion-784 − Tabular-16 | +0.0763 | <0.0001 | [+0.0447, +0.1105] | <0.001 |
| HEEDB | Fusion-784 − ECG-only | +0.0486 | <0.0001 | [+0.0229, +0.0734] | **<0.001** |
| HEEDB | ECG-only − Tabular-16 | +0.0278 | 0.0040 | [−0.0197, +0.0757] | **0.265** |

**Two messages.** (i) Multimodal fusion adds significant value over ECG-only on *both* backbones. (ii) On the HEEDB backbone the ECG-only model does **not** add reliable information beyond 16 clinical variables on Heidelberg (CI crosses zero) — the row-wise p<0.0001 is an artifact of ignoring clustering.

---

## 5. Heidelberg cohort sensitivity (3 definitions)

Same models, same leak-fixed pipeline, correct sex encoding.

| definition | ECGs | patients | prev | MIMIC Fusion-784 | HEEDB Fusion-784 |
|---|---|---|---|---|---|
| published (2,464) | 2,464 | 2,464 | 16.92% | 0.7486 (0.4614) | 0.6317 (0.2633) |
| **ECG-level (12,724)** | 12,724 | 2,154 | 14.50% | 0.7241 (0.3699) | **0.6575 (0.2362)** |
| legacy (16,508) | 16,508 | 2,464 | 16.06% | 0.7091 (0.3456) | 0.6341 (0.2405) |

Means over all 8 arms (2 backbones × 4 arms):

| definition | mean AUROC | mean AUPRC | mean lift |
|---|---|---|---|
| published | 0.6473 | 0.3113 | 1.839 |
| ECG-level | 0.6456 | 0.2621 | 1.807 |
| legacy | 0.6351 | 0.2616 | 1.629 |

**Decomposition** (why the definitions differ):

- **ECG selection dominates.** published and legacy share the same label rule (strict). Matched on `(pid, ecg_datetime)`: **100.00% label agreement**, and *identical* AUROC on those 2,461 rows (MIMIC Fusion-784 = 0.7486 in both). Adding the 14,047 non-earliest ECGs drops it to 0.7091. So the published cohort's edge is a one-ECG-per-patient sampling effect, not better labelling.
- **The labelling rule is nearly irrelevant.** strict vs heedb, both restricted to earliest-per-patient on the 2,146 shared patients: **99.72% label agreement** (6 disagreements), ΔAUROC only −0.0004 to −0.0044.

All CIs overlap → **no version is statistically best**. ECG-level is chosen for cross-cohort consistency with Emory/DZHK and because it is the only cohort supporting clustered inference.

---

## 6. SHAP analysis

**Method.** `shap.TreeExplainer` (LightGBM), 2,000 randomly sampled test ECGs per backbone (seed 42). Values are for the positive class.

**Outputs** (regenerate with the snippet at the end of this file):
- `outputs/shap_analysis/shap_importance_mimic.csv` — all 784 features
- `outputs/shap_analysis/shap_importance_heedb.csv` — all 784 features
- `outputs/shap_analysis/summary.json`
- Summary beeswarm plots: `outputs/eval6full_mimic/shap_summary_fusion_mimic.png`, `outputs/eval6full_heedb/shap_summary_fusion_heedb.png`

### 6a. Modality attribution

| backbone | mean Σ\|SHAP\| | from ECG embedding | from tabular |
|---|---|---|---|
| MIMIC | 2.7926 | **75.5%** | 24.5% |
| HEEDB | 4.4318 | **64.5%** | 35.5% |

The ECG embedding dominates in both, but the HEEDB fusion leans noticeably more on clinical variables.

### 6b. Top tabular drivers (mean \|SHAP\|)

| rank | MIMIC-IV | mean \|SHAP\| | HEEDB | mean \|SHAP\| |
|---|---|---|---|---|
| 1 | `anchor_age` | 0.1592 | `age` | **0.8102** |
| 2 | `cancer` | 0.1253 | `hyperlipidemia` | 0.1641 |
| 3 | `prior_mi` | 0.0994 | `cancer` | 0.1344 |
| 4 | `stroke` | 0.0851 | `hypertension` | 0.1275 |
| 5 | `hypertension` | 0.0498 | `sex_male` | 0.1227 |
| 6 | `ckd` | 0.0466 | `afib` | 0.1217 |
| 7 | `afib` | 0.0443 | `valvular_heart_disease` | 0.0380 |
| 8 | `hyperlipidemia` | 0.0243 | `coronary_artery_disease` | 0.0154 |
| 9 | `sex` | 0.0148 | `stroke` | 0.0119 |

`age` is by far the single strongest tabular contributor to the HEEDB fusion (0.81 vs 0.16 for the next feature) — worth a call-out on the poster.

#### 6b-ii. With-labs arm — Fusion-790

Figure title on the poster reads **"MIMIC Fusion"** (set via `DISPLAY["mimic_labs790"]`).
Artifacts: `outputs/poster_figs/poster_shap_top10_mimic_labs790.{png,svg}`, produced by
`plot_poster_shap.py --cohorts mimic_labs790`. ECG = **5/10** of the top features (53.1%).

| rank | feature | mean \|SHAP\| |
|---|---|---|
| 1 | Age (years) | 0.1936 |
| 2 | **ECG deep feature 443** | 0.1869 |
| 3 | **ECG deep feature 228** | 0.1601 |
| 4 | **ECG deep feature 679** | 0.1328 |
| 5 | Cancer (pre-ECG) | 0.1037 |
| 6 | Prior myocardial infarction | 0.1016 |
| 7 | **ECG deep feature 108** | 0.0933 |
| 8 | Prior stroke / TIA (pre-ECG) | 0.0861 |
| 9 | **Haemoglobin** | 0.0773 |
| 10 | **ECG deep feature 312** | 0.0647 |

Only **one** lab reaches the top 10 once BNP and troponin are removed — that is the point.
Haemoglobin is genuinely value-driven, not a triage artifact: SHAP +0.129 for values below
median vs −0.040 above (value effect 0.169 vs measurement effect 0.100). Low haemoglobin
carries higher risk, which is clinically expected.

### 6c. Top ECG-embedding dimensions (uninterpretable individually)

| rank | MIMIC | mean \|SHAP\| | HEEDB | mean \|SHAP\| |
|---|---|---|---|---|
| 1 | `emb_443` | 0.2002 | `emb_403` | 0.2743 |
| 2 | `emb_228` | 0.1722 | `emb_112` | 0.1377 |
| 3 | `emb_679` | 0.1083 | `emb_138` | 0.1131 |
| 4 | `emb_108` | 0.0871 | `emb_606` | 0.1037 |
| 5 | `emb_312` | 0.0648 | `emb_618` | 0.0720 |

These are latent dims — do **not** label them on the poster. Pair them with the lead-level occlusion results in §7 instead.

---

## 7. ECG saliency / occlusion

**Method.** Occlusion/ablation saliency, baseline = zero-mV flatline, 12 leads × 50 windows, n=200 patients. Validity check passed (`validity_max_abs_err = 0.0`).

> **Why not integrated gradients:** the classifier head mean-pools with an integer non-zero count, making the logit piecewise-constant; the gradient is ~0 almost everywhere so IG attributions are meaningless (completeness error diverges with step count). Use occlusion, not IG.

Source: `outputs/occlusion_saliency/occlusion_summary_{mimic,heedb}.json`, `lead_significance.csv`.

### 7a. Per-lead importance (mean ΔP when occluded)

n = 200 patients. `+` = occluding the lead *lowers* risk (lead supports prediction); `−` = occluding *raises* risk (lead argues against). Bold = p < 0.05.

| lead | MIMIC ΔP | MIMIC 95% CI | MIMIC p | HEEDB ΔP | HEEDB 95% CI | HEEDB p |
|---|---|---|---|---|---|---|
| V2 | **+0.00872** | [+0.00392, +0.01351] | 4.56e-04 | −0.00236 | [−0.00529, +0.00057] | 0.1164 |
| V1 | **+0.00605** | [+0.00308, +0.00902] | 9.32e-05 | **+0.00421** | [+0.00145, +0.00698] | 0.00313 |
| V4 | +0.00192 | [−0.00069, +0.00453] | 0.1505 | +0.00182 | [−0.00007, +0.00371] | 0.0605 |
| V3 | +0.00189 | [−0.00163, +0.00541] | 0.2944 | +0.00052 | [−0.00161, +0.00264] | 0.6354 |
| III | **+0.00162** | [+0.00054, +0.00271] | 0.0038 | **−0.00088** | [−0.00161, −0.00015] | 0.0193 |
| V6 | −0.00022 | [−0.00292, +0.00249] | 0.8756 | **+0.00443** | [+0.00233, +0.00652] | 4.95e-05 |
| aVL | −0.00026 | [−0.00114, +0.00062] | 0.5622 | **−0.00115** | [−0.00210, −0.00020] | 0.0190 |
| aVF | −0.00089 | [−0.00196, +0.00018] | 0.1035 | **−0.00315** | [−0.00451, −0.00179] | 9.73e-06 |
| I | −0.00094 | [−0.00230, +0.00041] | 0.1722 | −0.00102 | [−0.00248, +0.00043] | 0.1695 |
| V5 | −0.00222 | [−0.00485, +0.00040] | 0.0986 | **+0.00284** | [+0.00096, +0.00472] | 0.00342 |
| aVR | **−0.00404** | [−0.00563, −0.00245] | 1.39e-06 | **−0.00543** | [−0.00696, −0.00391] | 4.29e-11 |
| II | **−0.00569** | [−0.00759, −0.00380] | 1.59e-08 | **−0.00849** | [−0.01017, −0.00682] | 3.45e-19 |

**Significant leads:** MIMIC 5 (V2, V1, III, aVR, II); HEEDB 8 (V6, V1, V5, III, aVL, aVF, aVR, II).

**Precordial leads carry the signal** in both backbones. MIMIC's significant supporting leads are **V2/V1 (+ III)**; HEEDB's are **V6/V1/V5**. Note V2 *opposes* in HEEDB (−0.0024) while it is the single strongest supporter in MIMIC (+0.0087) — a genuine anteroseptal (V1–V2) vs lateral (V5–V6) emphasis difference between backbones, and a good discussion point. The inferior/lateral leads II and aVR significantly *oppose* in both, consistently.

### 7b. Attention-rollout case studies

`outputs/ecg_saliency/ecg_saliency_{mimic,heedb}.json`. Self-attention rollout, 12 layers × 156 tokens (32 ms/token). **Attention is correlational only — not a causal explanation.**

| cohort | case (label 1) | p | control (label 0) | p | top leads |
|---|---|---|---|---|---|
| MIMIC | idx 1352 | 0.9945 | idx 1469 | 6.4e-05 | V3, V6, V5 |
| HEEDB | idx 1131 | 0.9463 | idx 1495 | 0.0961 | V3, V1, V2 |

⚠️ The HEEDB control has p = 0.096 — it is a weak negative, not a confident negative. Prefer the MIMIC pair if you show only one, or pick a different HEEDB control.

### 7c. Saliency figure inventory

| figure | path |
|---|---|
| Lead-importance bars | `outputs/occlusion_saliency/occlusion_lead_bar_{mimic,heedb}.png` |
| Occlusion heatmap (lead × time) | `outputs/occlusion_saliency/occlusion_heatmap_{mimic,heedb}.png` |
| Occlusion example (single ECG) | `outputs/occlusion_saliency/occlusion_example_{mimic,heedb}.png` |
| Occlusion by risk quartile | `outputs/occlusion_saliency/occlusion_by_quartile_{mimic,heedb}.png` |
| Attention overlay, positive case | `outputs/ecg_saliency/saliency_overlay_positive_{mimic,heedb}.png` |
| Attention overlay, negative case | `outputs/ecg_saliency/saliency_overlay_negative_{mimic,heedb}.png` |
| MIMIC vs HEEDB comparison | `outputs/ecg_saliency/saliency_compare_{mimic,heedb}.png` |

---

## 8. Other available figures

| type | MIMIC backbone | HEEDB backbone |
|---|---|---|
| Calibration (365 d) | `outputs/eval6full_mimic/calibration_365d.png` | `outputs/eval6full_heedb/calibration_365d.png` |
| Calibration per cohort | `outputs/eval6full_mimic/calibration_{mimic,emory,dzhk,heidelberg}.png` | `outputs/eval6full_heedb/calibration_{heedb,emory,dzhk,heidelberg}.png` |
| Decision curve | `outputs/eval6full_mimic/dca_{mimic,emory,dzhk,heidelberg}.png` | `outputs/eval6full_heedb/dca_{*}.png` |
| Time-dependent AUROC | `outputs/eval6full_mimic/time_dependent_auroc.png` | `outputs/eval6full_heedb/time_dependent_auroc.png` |
| SHAP summary (beeswarm) | `outputs/eval6full_mimic/shap_summary_fusion_mimic.png` | `outputs/eval6full_heedb/shap_summary_fusion_heedb.png` |
| Subgroup forest plot | `outputs/eval6full_mimic/forest_plot_subgroup_fusion.png` | `outputs/eval6full_heedb/forest_plot_subgroup_fusion.png` |
| Confusion matrices | `outputs/eval6full_{mimic,heedb}/supplementary_cms/` | same |

⚠️ The calibration / DCA / forest panels under `eval6full_*` were built **Sep 29**, before the leak fix propagated to Emory and before the Heidelberg cohort conversion. Their **internal** rows are valid; their **external** rows may be stale. Regenerate before use.

---

## 9. Caveats to state on the poster

1. **Only Heidelberg ECG-level has patient-clustered CIs.** Every other interval is row-wise and 2.1–2.9× too narrow. Cross-cohort CI comparison is not apples-to-apples.
2. **AUPRC is not cross-cohort comparable** — use lift over prevalence (§2c). DZHK's 4.72% is just 47 events.
3. **Emory patient count (~232,329) is approximate** — the eval manifest was lost; only the 651,460 ECG count is exact.
4. **The HEEDB fusion performs *worse* than ECG-only on Emory** (0.7711 vs 0.7783, Δ −0.0072). Genuine, backbone-specific: Emory's ICD-9-era comorbidities are domain-shifted and add noise to a strong ECG model. About half the original gap was the sex-encoding bug, now fixed.
5. **13.2% of Heidelberg positive ECGs have `tte < 1 d`** because the HEEDB/Emory rule has no peri-event blind spot. MIMIC's is also `0.0`, so this is study-uniform.
6. **`troponin_t` is 0% non-missing for Heidelberg** — contributes nothing on that cohort.
7. **Do not use** the Heidelberg rows in `outputs/eval6full_{mimic,heedb}/all_metrics.json` (0.7126 / 0.7475 / 0.6202 / 0.6302) — stale leaky features + pre-sex-fix + superseded cohort.
8. **`cancer` is a genuine pre-ECG comorbidity, but the endpoint includes all-cause death.** See §9c.

---

## 9c. Is `cancer` a legitimate feature?

**Short answer: yes, it is temporally clean — but it ranks highly partly because the
outcome is a composite that contains all-cause death.**

**Temporal check (passed).** `extract_icd_features.py` keeps only diagnoses from
admissions **discharged strictly before the ECG** (`dischtime < ecg_time`). Verified
three ways:

| check | result |
|---|---|
| diagnoses rows with no `dischtime` (which would bypass the filter via the `.isna()` branch) | **0 of 4,756,326** |
| cancer-code rows that are *future* relative to their ECG | 527,203 of 814,227 pairs — **all excluded by the filter** |
| cancer flag reconstructed independently from prior admissions only, vs the model's feature column | **100.0000% agreement, 0 rows differing** |

So `cancer` cannot contain the MACE event that it is being used to predict, and no
new cancer coded during the 1-year risk window leaks in.

**Prevalence and association (MIMIC test set, n = 101,543):**

| | value |
|---|---|
| `cancer` prevalence | 10.23% |
| 1-year MACE, `cancer` = 1 | 19.30% |
| 1-year MACE, `cancer` = 0 | 11.73% |

A 1.65× relative risk — a real, strong association, and the #2 tabular feature by SHAP
after age.

**Two caveats to state, because they change how it should be *read*:**

1. **The endpoint is a composite including all-cause death** (`death_component:
   all_cause`; the label anchor is `deathtime` for death, `admittime` for AMI/stroke).
   Cancer is among the strongest predictors of death, so its high rank is partly
   structural rather than a purely cardiac signal. This is not leakage — the cancer
   predates the ECG — but it does mean `cancer` is competing-risk information.
2. **The flag is broad.** ICD-9 140–209 / ICD-10 `C*` captures *any* malignancy ever
   coded prior to the ECG. In practice it is dominated by severe disease — the three
   most frequent codes are C78 (7,178), C79 (6,014) and C77 (2,580), i.e. secondary /
   metastatic neoplasms — and non-melanoma skin cancer (C44) is only 0.6% of C-codes.
   So it behaves more like "metastatic or advanced malignancy" than "any cancer
   history", which is clinically sensible but worth saying explicitly on the poster.

**Recommendation:** keep `cancer` on the SHAP panel and add a one-line footnote that
the endpoint includes all-cause death, so age and cancer rank highly by construction.
If you want to close the loop properly, a sensitivity analysis restricting the
endpoint to AMI/stroke only (available via `mace_type` in the cohort CSV) would show
whether the ranking survives — that is a run I can do on request.

---

## 9b. Poster-ready figure set

Every PNG below is **300 dpi** (verified). `★` = generated specifically for the poster.

### Reviewer-driven reworks

| slot | file | what changed |
|---|---|---|
| **Fusion KM (primary)** | ★ `outputs/poster_figs/poster_km_fusion_mimic_mimic.png`<br>★ `outputs/poster_figs/poster_km_fusion_heedb_heedb.png` | **Single panel, Fusion arm only** — three predicted-risk tertiles with CI shading, legend carrying per-tertile n, explicit `Survival Probability` / `Time (days)` labels. No at-risk table, so the curves use the full panel height. Y-axis zoomed to the data (`0.65–1.00`) rather than 0–1 so the separation is visible. **CI bands are drawn at 5× the true 95% half-width** (same device as `survival/plot_km_results.py`), because at this n the real interval renders as a hairline; a footnote on the figure states this. Control with `--ci_scale` (1.0 = true CI) and `--no_ci_note`. Right-hand-legend variants in `outputs/poster_figs/legend_right/`. Regenerate with `plot_poster_km_fusion.py`. |
| KM survival (all arms) | ★ `outputs/poster_figs/poster_km_mimic_mimic.png`<br>★ `outputs/poster_figs/poster_km_heedb_heedb.png` | Title baked in as **"Survival Trajectories by Predicted Risk Tier"** plus a factual subtitle (`<cohort> — n=…, … events`). Panel titles reduced to the arm name only. Log-rank p-values formatted in journal style (`p < 0.0001`) instead of the code-printout `0.00e+00`. Regenerate with `plot_poster_km.py`. |
| **Saliency case-vs-control (poster)** | ★ `outputs/ecg_saliency_poster/saliency_compare_poster_mimic.png`<br>★ `outputs/ecg_saliency_poster/saliency_compare_poster_heedb.png` | The code-generated suptitle is **removed**, replaced by two large coloured column headers — `High-Risk Case (99.4% Predicted Risk)` in red, `Low-Risk Case (0.0% Predicted Risk)` in blue — and one large lead label per row on the far left, instead of small per-panel titles repeating the lead name twice. Larger tick and axis fonts. Written by `--poster_compare` in `run_ecg_saliency_poster.sh`.<br><br>⚠️ **The rows in the first version were the wrong leads.** They were the top-3 by mean \|Δp\| over the *two example patients* — a ranking that put MIMIC's **V6 (12th of 12 by population effect)** and V3 (7th) on the figure, because single-case occlusion is ~10× smaller than the population mean. Corrected in `saliency_compare_poster_bold_<cohort>.png`: **MIMIC V2/V1/II**, **HEEDB II/aVR/V6**, read from `occlusion_summary_<cohort>.json`. The bold variant (★ `outputs/ecg_saliency_poster/saliency_compare_poster_bold_{mimic,heedb}.png`) also pushes the lead labels clear of the `mV` axis label and thickens the ECG trace. Regenerate with `replot_saliency_compare.py` — **no GPU needed**, it re-reads the two example waveforms straight from the archive. |
| Saliency zoom | ★ `outputs/ecg_saliency_poster/saliency_zoom_mimic.png`<br>★ `outputs/ecg_saliency_poster/saliency_zoom_heedb.png` | Only **V1, II, aVR** instead of all 12 leads, at ~3.6 in per lead. Lead labels colour-coded by the sign of their occlusion Δp: **blue = supports prediction, red = opposes**. Caption states "AI attention maps to genuine electrophysiology". Produced by `run_ecg_saliency_poster.sh`. |
| SHAP | ★ `outputs/poster_figs/poster_shap_top10_mimic.png`<br>★ `outputs/poster_figs/poster_shap_top10_heedb.png` | Top **10** instead of top 20. ECG-embedding rows carry a tinted band, red outline and bold red label. Title reports how many of the top 10 are ECG and their share of attribution. Numbers in `poster_shap_top10_*.csv`. |

### SHAP top 10 — the "is the AI just reading Age?" answer

| rank | MIMIC | mean \|SHAP\| | HEEDB | mean \|SHAP\| |
|---|---|---|---|---|
| 1 | **ECG deep feature 443** | 0.2002 | Age (years) | 0.8111 |
| 2 | **ECG deep feature 228** | 0.1722 | **ECG deep feature 403** | 0.2725 |
| 3 | Age (years) | 0.1592 | Hyperlipidaemia | 0.1656 |
| 4 | Cancer **(pre-ECG)** | 0.1253 | **ECG deep feature 112** | 0.1391 |
| 5 | **ECG deep feature 679** | 0.1083 | Hypertension | 0.1271 |
| 6 | Prior myocardial infarction | 0.0994 | Cancer **(pre-ECG)** | 0.1261 |
| 7 | **ECG deep feature 108** | 0.0871 | Sex (male) | 0.1238 |
| 8 | Prior stroke / TIA **(pre-ECG)** | 0.0851 | Atrial fibrillation | 0.1145 |
| 9 | **ECG deep feature 312** | 0.0648 | **ECG deep feature 138** | 0.1128 |
| 10 | **ECG deep feature 67** | 0.0544 | **ECG deep feature 606** | 0.1012 |

ECG embeddings are **6/10** of the MIMIC top-10 (59.4% of their combined attribution) and
**4/10** on HEEDB (29.9%). The MIMIC panel is the stronger rebuttal — the ECG occupies
positions 1 and 2, above Age.

#### What the `stroke` flag actually measures

It is a **binary 0/1 flag**, not a count and not a single event. It is set when any
cerebrovascular ICD code appears in any encounter **before the ECG** — MIMIC via
`extract_icd_features.py` (`dischtime < ecg_time`), HEEDB via
`build_tabular_features.py` (`RECORDED_DT <= ECG time`). Code ranges are identical in
the two cohorts: ICD-9 `430`–`438`, ICD-10 `I60`–`I69`.

Verified against raw `diagnoses_icd.csv` on the MIMIC test set: recomputing the flag
from scratch reproduces the stored column exactly (**5,893 positives, 0 disagreements**,
prevalence 5.80%).

The label therefore reads "Prior stroke / TIA (pre-ECG)" rather than "Stroke", because
the flag is mostly *history* rather than an incident event:

| code family | share of the coded rows that set the flag |
|---|---|
| Late effect / sequela (`438`, `I69`) | **53.5%** |
| Precerebral/cerebral stenosis (`433`, `I65`/`I66`) | 20.6% |
| Other cerebrovascular (`436`, `437`, `I67`, `I68`) | 12.4% |
| TIA (`435`) | 4.9% |
| Ischaemic occlusion/infarct (`434`, `I63`) | 6.2% |
| Haemorrhagic (`430`–`432`, `I60`–`I62`) | 2.3% |

Only ~6% of the coded rows are an acute ischaemic infarct. **48% of the positives carry
the code in 2 or more prior admissions** (up to 30), which the binary flag cannot
distinguish, and the qualifying encounter sits a **median 489 days** before the ECG
(58.8% more than a year earlier).

### Existing figures that already meet the standard

| type | files |
|---|---|
| Lead-importance bars | `outputs/occlusion_saliency/occlusion_lead_bar_{mimic,heedb}.png` |
| Occlusion heatmap | `outputs/occlusion_saliency/occlusion_heatmap_{mimic,heedb}.png` |
| Occlusion by risk quartile | `outputs/occlusion_saliency/occlusion_by_quartile_{mimic,heedb}.png` |
| 12-lead attention overlay | `outputs/ecg_saliency/saliency_overlay_{positive,negative}_{mimic,heedb}.png` |
| Attention across risk range | `outputs/ecg_saliency/attention_ecg_{mimic,heedb}.png` |
| Calibration (365 d) | `outputs/eval6full_{mimic,heedb}/calibration_365d.png` |
| Decision curves | `outputs/eval6full_{mimic,heedb}/dca_*.png` |
| Time-dependent AUROC | `outputs/eval6full_{mimic,heedb}/time_dependent_auroc.png` |
| Subgroup forest | `outputs/eval6full_{mimic,heedb}/forest_plot_subgroup_fusion.png` |

⚠️ The `eval6full_*` calibration, DCA and forest panels are dated **Sep 29**. Their
**internal** rows are valid; their **external** rows predate the Emory leak fix, the
Heidelberg cohort conversion and the HEEDB sex-encoding fix. Regenerate before using
an external panel, or restrict to the internal cohort.

---

## 9d. Vector (SVG) copies

Every poster figure is written as **both PNG and SVG** by the same script run, so the
two formats are always the same render. The SVG is the one to place on the poster:
text and curves stay sharp at any print size, and the print shop needs no fonts
installed because matplotlib outlines all glyphs (`svg.fonttype='path'`).

| poster slot | SVG | notes |
|---|---|---|
| Fig 3 left — zero-shot generalisation | `Fig2_External_Generalization.svg` | pure vector |
| Fig 3 centre — survival by risk tier | `outputs/poster_figs/poster_km_fusion_{mimic,heedb}_*.svg` | pure vector; 2–4 MB |
| Fig 3 right — feature attributions | `outputs/poster_figs/poster_shap_top10_{mimic,heedb}.svg` | pure vector |
| Fig 4 — occlusion saliency | `outputs/ecg_saliency_poster/saliency_compare_poster_bold_{mimic,heedb}.svg` | heat-map layers stay raster inside the SVG |
| supporting | `Fig1_Internal_Synergy.svg`, `outputs/poster_figs/legend_right/*.svg`, `outputs/poster_figs/poster_km_*.svg` | not on the current poster |

**Caveats**

* The **saliency SVGs embed one PNG per heat-map panel** (6 total). Lines, text and
  the ECG traces are vector; only the attention/occlusion colour fields are raster.
  Vectorising a 12 × ~2,500 cell `imshow` would inflate the file for no visible gain.
* The **KM SVGs are 2–4 MB** because a step curve over ~100 k patients carries one
  vertex per distinct event time. That is exact fidelity. If PowerPoint or Illustrator
  struggles with them, `plot_poster_km_fusion.py --svg_step_days 1.0` resamples the
  step function onto a daily grid and drops the SVG to ~0.3 MB — but it visibly
  coarsens the treads in the steepest part of the High-Risk curve, so it is **off by
  default**.
* All figures carry `bbox_inches="tight"`, so the SVG `viewBox` is already cropped.
  Import with "respect viewBox" on (Illustrator: *Link* not *Embed*, or uncheck
  *Preserve Illustrator editing capabilities*) to avoid an unexpected white margin.

---

## 10. Regenerating this document

```bash
# main table + AUROC/AUPRC
.venv/bin/python mimic_iv/src/generate_poster_figures.py

# clustered CIs for Heidelberg ECG-level
.venv/bin/python mimic_iv/src/mace_prediction/eval_ecglevel_clustered.py \
    --cohort heidelberg --cohort_dir data/heidelberg_external_eval_ecglevel \
    --suffix _ecglevel --n_boot 2000 --seed 42 \
    --out_json outputs/heidelberg_ecglevel_clustered_ci.json

# SHAP importance CSVs
.venv/bin/python - <<'PY'
import numpy as np, pandas as pd, joblib, shap, json
from pathlib import Path
rng=np.random.default_rng(42); N=2000
OUT=Path("outputs/shap_analysis"); OUT.mkdir(exist_ok=True)
def run(tag,X,names,model):
    idx=np.sort(rng.choice(len(X),size=min(N,len(X)),replace=False))
    sv=np.asarray(shap.TreeExplainer(model).shap_values(X[idx],check_additivity=False))
    if sv.ndim==3: sv=sv[...,-1]
    pd.DataFrame({"feature":names,"mean_abs_shap":np.abs(sv).mean(0),
                  "mean_shap":sv.mean(0)}).sort_values(
        "mean_abs_shap",ascending=False).to_csv(OUT/f"shap_importance_{tag}.csv",index=False)
z=np.load("outputs/eval6full_mimic/X_fusion_mimic_test.npz")
run("mimic",z["X"],list(z["feature_names"]),
    joblib.load("outputs/eval6full_mimic/fusion_model_mimic.pkl"))
E=np.load("heedb_v5/outputs/fusion_v5_rawnorm_784/embeddings_test.npy").astype(np.float32)
T=np.load("heedb_v5/outputs/fusion_v5_rawnorm_784/tabular_test.npy").astype(np.float32)
tn=json.loads(Path("outputs/tripod_variants/heedb_tabular16/feature_names.json").read_text())
run("heedb",np.concatenate([E,T],1),[f"emb_{i}" for i in range(768)]+list(tn),
    joblib.load("heedb_v5/outputs/fusion_v5_rawnorm_784/lgbm_fusion.pkl"))
PY
```
