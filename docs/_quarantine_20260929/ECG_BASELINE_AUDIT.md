# ECG Baseline Audit — is ONE baseline used in every final experiment?

Audit date: **2026-09-22**. Tool: `mimic_iv/src/mace_prediction/verify_ecg_baseline.py`
→ machine-readable result in `outputs/ecg_baseline_audit.json`.

> **See also:** `docs/TRIPOD_AI_EXPERIMENT_MATRIX.md` (the 12-block experiment
> matrix, 13-arm coverage, all artefact paths) and
> `docs/EXPLAINABILITY_IG_REJECTION.md` (occlusion saliency; why IG was rejected).

---

## 0. Verdict

**The internal/Phase-1 baseline is correct and correctly used. Three inconsistencies
were found elsewhere and are being fixed.**

| Question | Answer |
|---|---|
| Is the ECG baseline the right checkpoint? | ✅ Yes |
| Is it used in Phase 1 internal (MIMIC + HEEDB)? | ✅ Yes |
| Is it used in Phase 1 external zero-shot? | ✅ Yes — primary = MIMIC-GPU4 on both sides; HEEDB-trained retained as a labelled sensitivity column |
| Is it used in the subgroup analysis? | ✅ Yes (MIMIC + HEEDB, both ECG-only and Fusion) |
| Is it used in the Phase 2 fusion? | ❌ **No** — the v3 fusion used a different, now-deleted backbone (re-run on MOR: 0.8145) |
| Is it used in survival / calibration / DCA / SHAP? | ✅ Yes |

---

## 1. The model of record

```
checkpoints/mimic_grid_365_allcause_regv2_simple/
    grid365_regv2_lr1em05_do0p2_fr500_nopw_gpu4/checkpoint_best.pt
embeddings:  data/mimic_gpu4_embeddings/           (768-d, 670,042 rows)
```

Independently confirmed by `outputs/final_eval_365d_ogb_nopw_gpu4/summary_table.txt`
(“FINAL RESULTS — 365-day all-cause MACE | **OGB reproduced checkpoint**”), which
names this exact checkpoint and reports:

| Cohort | N | AUROC | AUPRC |
|---|---|---|---|
| MIMIC internal (test) | 101,543 | **0.790** | 0.407 |
| DZHK external (strict) | 995 | 0.709 | 0.102 |
| Heidelberg external (strict) | 2,464 | 0.713 | 0.439 |

These match `outputs/eval6_mimic/all_metrics.json` **exactly** (0.7902 / 0.4067,
0.7088 / 0.1025, 0.7126 / 0.4389) — confirming the Phase-1 numbers in the paper
plan (MIMIC 0.790, HEEDB 0.840) come from the intended checkpoint.

---

## 2. Where the baseline is used — verified

| Experiment | Baseline source | ECG-only AUROC | Status |
|---|---|---|---|
| Phase 1 internal MIMIC | `data/mimic_gpu4_embeddings` + GPU4 head | **0.7902** | ✅ |
| Phase 1 internal HEEDB | HEEDB v5 rawnorm backbone | **0.8404** | ✅ |
| Phase 1 external DZHK / Heidelberg / Emory | `outputs/eval_*_gpu4` | 0.7088 / 0.7126 / 0.7745 | ✅ (MIMIC side) |
| Bootstrap CIs (all cohorts) | same as above | ✅ | ✅ |
| **Subgroup fairness (Phase 1)** | `subgroup_fairness` rows | MIMIC M 0.7723 / F 0.8087, <65 0.8011 / ≥65 0.7639; HEEDB M 0.8443 / F 0.8341 | ✅ ECG-only **and** Fusion present, both sides |
| Survival C-index / tdAUROC | same predictions | ✅ | ✅ |
| Calibration + 365-day | same predictions | ✅ | ✅ |
| DCA | same predictions | ✅ | ✅ |
| SHAP | fusion model on MOR embeddings | ✅ | ✅ |

`subgroup_fairness` rows **do** carry a `cohort` key, so external subgroups
(DZHK n=995, Heidelberg n=2,464, Emory n=651,460) are distinguishable from MIMIC.

---

## 3. Three inconsistencies found

### ❌ (i) Phase-2 fusion used a DIFFERENT ECG backbone

The v3 headline fusion (MIMIC **0.816**) is trained on
`data/.../allcause_horizon_run_20260330_164524/embeddings_ogb`, produced by the
older `grid365_regv2_lr1p0em05_do0p2_fr500` fine-tune (with positive weighting),
**not** the model of record.

Evidence (row-aligned test splits, so this is a genuine model difference):

```
splits identical : True   (test 101,543 / train 471,117 / val 97,382)
labels identical : True   (83,428 positives)
row-sampled correlation between the two embedding sets: r = 0.9808
mean absolute difference: 0.7146
```

**The source checkpoint no longer exists.** `run_extract_embeddings_ogb.sh` names it
as “Old Grid Best (OGB)”:

```
checkpoints/mace_finetune_mace_binary_v6_best_allcause_bs128_365d_allcause_bs128_tuned/checkpoint_best.pt
```

but `ls checkpoints/` now contains only:

```
ecg_tabular_fusion_365d_allcause
grid_cosinelr_lrgfm
mace_finetune_mace_binary_allcause_30d_allcause_bs128_tuned
mace_finetune_mace_binary_allcause_90d_allcause_bs128_tuned
mimic_grid_365_allcause_regv2_simple
```

So the checkpoint behind `embeddings_ogb` has been deleted, and any number derived
from those embeddings (the whole v3 sweep: 0.816 fusion, 0.7577 tabular, the
`no_bnp_trop` and `labs_icd9` variants) is **not reproducible from the current
workspace**.

Consequence for the paper: Phase 1 reports a baseline from backbone A, Phase 2
reports a fusion from backbone B, and backbone B is gone — the same figure/table
would mix two models and the DeLong “Fusion > ECG-only” claim would not be
backbone-controlled or reproducible.

**Fix in progress** — `slurm_scripts/mace_prediction/run_xgb_fusion_v3_mor.sh`
(job **703724**) re-trains the identical 799-dim recipe on the model-of-record
embeddings → `outputs/xgb_multimodal_365d_fusion_v3_mor/`. The v3 tabular-only
model needs no re-run: `--tabular_only` sets `n_ecg = 0`, so it never reads the
embeddings (0.7577 either way).

### ⚠️ (ii) Two ECG backbones were applied externally — intentionally, but unlabelled

`build_binary_results_dfs.py` chose the external logits by `--model`:

| `--model` | external source | DZHK | Heidelberg | Emory |
|---|---|---|---|---|
| `mimic` | `outputs/eval_*_gpu4` (MIMIC-trained, MOR) | 0.7088 | 0.7126 | 0.7745 |
| `heedb` | `outputs/eval_*_heedb_rawnorm` (HEEDB-trained) | 0.7357 | 0.6202 | 0.7783 |

**CORRECTION (2026-09-22, later):** this was *not* an accidental swap. Both internal
models were deliberately applied zero-shot to all three external cohorts — see
`slurm_scripts/mace_prediction/run_submit_evals_now.sh` (GPU4 → DZHK/Heidelberg/Emory)
and `run_submit_evals_heedb_rawnorm.sh` (HEEDB-rawnorm → the same three cohorts).
The real defect was only that both wrote to a column named `prob_ecg_only`, so no
output stated which backbone a number came from, and the HEEDB-side external block
was indistinguishable from an independent external validation.

**Fix applied (labelled, not unified)** — both backbones are now retained with
explicit names, on both evaluation sides:

| Column | Meaning |
|---|---|
| `prob_ecg_only` | MIMIC-GPU4 (model of record) — **primary** |
| `prob_ecg_only_heedb` | HEEDB-rawnorm — **sensitivity** |

Because the external cohorts are graded independently of the internal cohort being
reported, the two eval6 runs now carry **identical external blocks**. That is the
correct behaviour: the external table should be read **once**, not once per side.

#### Consequence: the external table needs a model-choice statement

| Cohort | ECG (MIMIC-trained) | ECG (HEEDB-trained) | Δ |
|---|---|---|---|
| DZHK (995) | **0.7088** | 0.7357 | +0.0269 |
| Heidelberg (2,464) | **0.7126** | 0.6202 | **−0.0924** |
| Emory (651,460) | **0.7745** | 0.7783 | +0.0038 |

The MIMIC-trained model is the a-priori primary (model of record, largest training
cohort) and its values match the plan's “~0.70–0.77 globally” narrative exactly.
Report the HEEDB-trained column alongside it, with an explicit note that Heidelberg
degrades sharply under the HEEDB-trained backbone — otherwise the choice of internal
model looks arbitrary and the divergence is hidden.

### ❌ (iii) External cohorts had no fusion predictions → absent from subgroup analysis

`results_dfs.pkl` stored `prob_fusion = NaN` for DZHK/Heidelberg/Emory, so
Phase 2's subgroup analysis contained **ECG-only rows only** externally. The
external fusion predictions already existed and are **row-aligned and
label-identical** with eval6:

```
DZHK        labels equal: True (47 / 47 pos)           n=995
Heidelberg  labels equal: True (417 / 417 pos)        n=2,464
Emory       labels equal: True (69,730 / 69,730 pos)  n=651,460
```

**Fix applied** — the build script now loads `prob_fusion784` into
`results[cohort]["prob_fusion"]`, so external cohorts gain fusion subgroups,
fusion survival metrics and fusion calibration.

---

## 4. TRIPOD gaps closed in this session (`outputs/tripod_metrics/`)

**[A] KM by AI-predicted risk quartile** — `km_quartiles_mimic.png`, `km_quartiles_heedb.png` (dpi=300)
Q1 vs Q4 log-rank **p < 1e-300** on both cohorts.

**[B] Significance hierarchy — complete on both sides**

| Cohort | Tabular-only | ECG-only | Fusion (784) | ECG vs Tab | Fusion vs Tab |
|---|---|---|---|---|---|
| MIMIC | 0.7577 | 0.7902 | 0.8081 | p < 1e-4 | p < 1e-4 |
| HEEDB | 0.7690 | 0.8404 | 0.8718 | p < 1e-4 | p < 1e-4 |

→ **Fusion > ECG-only > Tabular-only** now proven on both development cohorts.
(The HEEDB tabular-only baseline was trained on the fly, same LGBM recipe.)

**[C] External fusion bootstrap CIs (1,000 iterations)**

| Cohort | ECG-only | Fusion 784 | Δ | DeLong p | Fusion 777 | DeLong p |
|---|---|---|---|---|---|---|
| Heidelberg (2,464) | 0.7126 [0.684–0.744] | **0.7480 [0.720–0.775]** | +0.0354 | 5.9e-09 | 0.7261 [0.699–0.756] | 0.0117 |
| Emory (651,460) | 0.7745 [0.773–0.776] | **0.7928 [0.791–0.795]** | +0.0183 | <1e-300 | 0.7781 [0.776–0.780] | <1e-300 |
| DZHK (995) | 0.7070 [0.626–0.778] | 0.6812 [0.600–0.757] | −0.0258 | 0.121 | 0.6874 [0.602–0.761] | 0.271 |

> ⚠️ The paper plan quotes Heidelberg **+0.013** and Emory **+0.004** — those are the
> **777** (7-ICD) numbers. The primary **784** fusion transfers substantially better
> (**+0.035** and **+0.018**). Update the plan's Phase-2 external deltas.

---

## 5. Actions

| # | Action | Job / artifact | Status |
|---|---|---|---|
| 1 | Rebuild MIMIC results with MOR external logits + external fusion | 703720 ✅ | **done** |
| 2 | Rebuild HEEDB results likewise | 703722 ✅ | **done** |
| 3 | Re-train Phase-2 fusion on MOR embeddings | 703724 ✅ | **done — AUROC 0.8145** (was 0.8164 on the deleted backbone) |
| 4 | Re-run eval6 both sides (Task 8 IPCW crash after external fusion was added) | 703727 / 703728 | running |
| 5 | Re-run external fusion CIs with point estimates (not bootstrap means) | 703729 | running |
| 6 | Update paper plan external deltas 777 → 784 | this doc, §4 | done |

### Post-fix external table (MOR-consistent on both sides)

| Cohort | ECG-only (MOR) | Fusion 784 | Δ | ECG-only (HEEDB sens.) |
|---|---|---|---|---|
| DZHK (995) | 0.7088 | 0.6834 | −0.0254 | 0.7357 |
| Heidelberg (2,464) | 0.7126 | **0.7475** | **+0.0349** | 0.6202 |
| Emory (651,460) | 0.7745 | **0.7928** | **+0.0183** | 0.7783 |

Internal numbers are unchanged by the fix: MIMIC 0.8081 (784) / 0.8211 (792),
HEEDB 0.8718 (784).

### Bug found and fixed while cross-checking
`generate_tripod_metrics.py` reported **bootstrap means** instead of full-sample
point estimates for the external CIs (Heidelberg showed 0.7480 instead of 0.7475).
Fixed to use `point_ci(roc_auc_score(...), boot)` — point estimate + percentile CI.
The eval6 Task 8 IPCW crash was also fixed by restricting the time-dependent AUROC
to the internal cohorts and clamping the time grid to the observed follow-up.

### Still open
- **Recalibration refit** on the current primaries (existing isotonic/Platt maps
  were fit on 777/785).
- **Subgroup analysis for the v3/MOR fusion** (799-dim) if that becomes the
  narrative model — currently subgroups exist only for eval6 Fusion 784/792.
- **DZHK fusion** must be repositioned as exploratory/excluded (p = 0.121 at 784,
  0.271 at 777) — it is not a “profound clinical finding” unless reported as a
  negative transfer result with the diagnostic in `outputs/dzhk_fusion_diagnostic.json`.
