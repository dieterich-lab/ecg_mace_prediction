# Run output layout — one folder per run, one subfolder per cohort

**Status: convention adopted 2026-10-15. Documentation only — no code changes yet.**
Existing flat directories under `outputs/` are untouched and every current reader keeps
working. The convention applies to **new** complete runs. Migration is deliberately
deferred; the mapping table in §6 makes it mechanical when you decide to do it.

---

## 1. The rule

A *complete run* for one arm — one training backbone, evaluated across its internal
cohort and every external cohort — writes to **exactly one directory**:

```
outputs/runs/<arm>_<run_id>/
```

with one subfolder per cohort evaluated in that run.

- `<arm>` is `mimic` or `heedb` — the trained backbone the run belongs to.
- `<run_id>` is your label for that run.

```bash
# MIMIC-trained backbone run
outputs/runs/mimic_20261015_mor_gpu4/

# HEEDB-trained backbone run
outputs/runs/heedb_20261015_full12_1xh100/
```

**The run folder name always starts with the arm.** That is the point: `ls outputs/runs/`
groups runs by arm without opening anything.

A run directory is **append-only**. If you re-run an arm with different settings, that is
a *new* run with a new `<run_id>` — never overwrite an existing run folder. This is the
same rule as `docs/TRIPOD_AI_EXPERIMENT_MATRIX.md` §9 (*"superseded and unreproducible do
not mean unreferenced"*): a previous run stays on disk so its numbers remain traceable.

---

## 2. Cohort subfolders

Exactly one subfolder per cohort present in that run. The arm's own cohort comes first.

| Subfolder | Meaning |
|---|---|
| `mimic/` | MIMIC-IV internal — present in MIMIC-arm runs |
| `heedb/` | HEEDB internal — present in HEEDB-arm runs |
| `dzhk/` | DZHK external |
| `heidelberg/` | Heidelberg external |
| `emory/` | Emory external |
| `_all/` | side-wide aggregates that span cohorts (§3) |

A front-of-name underscore on `_all` keeps it sorted after the cohorts and flags it as
not-a-cohort.

---

## 3. Inside a cohort subfolder — one folder per artifact kind

```bash
outputs/runs/mimic_20261015_mor_gpu4/
├── mimic/                 # internal cohort
│   ├── eval/              #   test/val logits + header  (ECG-only arm)
│   ├── embeddings/        #   extracted ECG embeddings (--extract-embeddings runs)
│   ├── features/          #   fusion feature CSVs (age/sex/labs/ICD/admission)
│   ├── fusion777/         #   fusion model predictions, 7-ICD variant
│   └── fusion784/         #   fusion model predictions, 14-ICD variant
├── dzhk/                  # same five kinds, cohort = DZHK
├── heidelberg/
├── emory/
└── _all/                  # side-wide, spans cohorts
    └── eval6full/         #   the TRIPOD evaluation output (all cohorts, one frame)
```

`eval/` is the primary artifact — the per-sample logits and their header, which is what
`binary_evaluation.py` and the downstream TRIPOD tasks consume. The rest are inputs or
per-cohort derivatives.

### Optional variant level

Where a cohort is evaluated under more than one definition (Heidelberg currently has
`ecglevel`, `legacy` and `published` variants — see `docs/data_preprocessing.md` §4),
insert a variant folder before the artifact kind:

```bash
outputs/runs/mimic_20261015_mor_gpu4/heidelberg/ecglevel/eval/
outputs/runs/mimic_20261015_mor_gpu4/heidelberg/legacy/eval/
```

Only add the variant level when a cohort genuinely has variants. Do not add it
speculatively — `dzhk/` and `emory/` have exactly one definition, so they go straight to
the artifact kind.

---

## 4. Why `_all/` exists

`outputs/eval6full_{mimic,heedb}/` is not a cohort — it is the TRIPOD evaluation for one
**side**, holding every cohort in a single `results_dfs.pkl` plus the cross-cohort figures
and metrics. It therefore cannot live under a cohort subfolder. `_all/eval6full/` keeps
the per-run structure honest instead of forcing an aggregate into a cohort slot.

---

## 5. Launching a run

The convention is carried by two variables, so the fan-out scripts stay simple:

```bash
ARM=mimic
RUN_ID=20261015_mor_gpu4
RUN_DIR="/prj/acribis/ecg_mace_prediction/outputs/runs/${ARM}_${RUN_ID}"

# internal cohort
#   ${RUN_DIR}/${ARM}/eval/
# external cohorts
#   ${RUN_DIR}/dzhk/eval/
#   ${RUN_DIR}/heidelberg/eval/
#   ${RUN_DIR}/emory/eval/
```

The two drivers that fan out across cohorts are:

| Driver | Arm | Internal cohort |
|---|---|---|
| `slurm_scripts/mace_prediction/run_submit_evals_now.sh` | `mimic` | `mimic` |
| `slurm_scripts/mace_prediction/run_submit_evals_heedb_rawnorm.sh` | `heedb` | `heedb` |

---

## 6. Legacy → new mapping

Current flat layout, and where each directory belongs under the convention. Use this when
migrating; **nothing here has been moved.**

### MIMIC arm — `outputs/runs/mimic_<run_id>/`

| Current (flat) | New location |
|---|---|
| `outputs/mimic_gpu4_internal/` | `mimic/eval/` |
| `outputs/eval_dzhk_gpu4/` | `dzhk/eval/` |
| `outputs/eval_heidelberg_gpu4/` | `heidelberg/eval/` |
| `outputs/eval_emory_gpu4/` | `emory/eval/` |
| `outputs/embeddings_dzhk_gpu4/` | `dzhk/embeddings/` |
| `outputs/embeddings_heidelberg_gpu4/` | `heidelberg/embeddings/` |
| `outputs/embeddings_emory_gpu4/` | `emory/embeddings/` |
| `outputs/dzhk_fusion_features_14flag/` | `dzhk/features/` |
| `outputs/heidelberg_fusion_features_14flag/` | `heidelberg/features/` |
| `outputs/emory_fusion_features_14flag/` | `emory/features/` |
| `outputs/dzhk_external_fusion{777,784}/` | `dzhk/fusion{777,784}/` |
| `outputs/heidelberg_external_fusion{777,784}/` | `heidelberg/fusion{777,784}/` |
| `outputs/emory_external_fusion{777,784}/` | `emory/fusion{777,784}/` |
| `outputs/eval6full_mimic/` | `_all/eval6full/` |

### HEEDB arm — `outputs/runs/heedb_<run_id>/`

| Current (flat) | New location |
|---|---|
| `outputs/heedb_v5_rawnorm_internal/` | `heedb/eval/` |
| `outputs/eval_dzhk_heedb_rawnorm/` | `dzhk/eval/` |
| `outputs/eval_heidelberg_heedb_rawnorm/` | `heidelberg/eval/` |
| `outputs/eval_emory_heedb_rawnorm/` | `emory/eval/` |
| `outputs/embeddings_{dzhk,heidelberg,emory}_heedb_rawnorm/` | `<cohort>/embeddings/` |
| `outputs/*_external_fusion*_heedb/` | `<cohort>/fusion{777,784}/` |
| `outputs/eval6full_heedb/` | `_all/eval6full/` |

### Shared — not per-run, stay where they are

These are arm-independent or cross-run and must **not** be folded into a run folder:

| Directory | Why |
|---|---|
| `outputs/calibration_v2/` | calibration maps for the model of record |
| `outputs/clinical_utility/` | TRIPOD §6 output |
| `outputs/occlusion_saliency/`, `outputs/ecg_saliency/` | explainability (§5) |
| `outputs/tripod_variants/` | variant models + external deployment |
| `outputs/poster_figs/`, `outputs/shap_analysis/` | figure staging |
| `outputs/_backup_*`, `outputs/_quarantine_*` | safety nets — see repo memory for the per-item keep table |

---

## 7. Out of scope here

- **`checkpoints/` and `logs/`** keep their current naming. Whether a checkpoint should
  live inside its run folder is an open question — it would couple training and
  evaluation, and a checkpoint is often reused by several runs.
- **The historical flat directories.** `outputs/eval6_{mimic,heedb}/` are inputs to
  `build_eval6full.py`; `outputs/final_eval_365d_ogb*` and `outputs/embeddings_*_ogb*`
  are pre-GPU4. All are addressed in
  `docs/TRIPOD_AI_EXPERIMENT_MATRIX.md` §9 and are unchanged by this convention.
- **Code changes.** Readers still hardcode flat paths (for example
  `build_eval6full.py` resolves `ROOT / f"outputs/{slug}_external_fusion777/prob_fusion777.npy"`).
  When the convention is wired in, that wants a single resolver with a legacy fallback
  rather than per-script edits.
