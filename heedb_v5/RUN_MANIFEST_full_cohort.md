# RUN MANIFEST — Full HEEDB-MGH cohort fine-tune

**Started:** 2026-10-06
**Purpose:** fine-tune the ECG-FM backbone on the *entire* HEEDB-MGH cohort, instead
of the published 200k-patient random subsample, for the paper (the poster keeps the
frozen subsample results).

---

## 1. Reproduce

```bash
# one command, from the repo root — submits the whole chain
bash heedb_v5/slurm_scripts/submit_full_cohort_run.sh
```

That script is the ONLY entry point. It is idempotent: it refuses to
double-submit if either job is already queued or running. No ad-hoc terminal or
inline `srun` commands are required for the production run.

---

## 2. Chain

| # | SLURM script | Job name | Resources | Time cap |
|---|---|---|---|---|
| 1 | `run_prep_heedb_fairseq_full.sh` | `heedb_prep_full` | `medium`, 40 CPU, 256 GB | 7 days (inherited) |
| 2 | `run_finetune_heedb_full12_2xh100.sh` | `heedb_ft_full12_2xh100` | `gpu`, 2× hopper, 16 CPU, 200 GB | 90 days (inherited) |

Job 2 is chained with `--dependency=afterok:<job1>`.

Both scripts deliberately omit `--time`: the `medium` and `gpu` partitions have
`DefaultTime=NONE`, so the jobs inherit the partition `MaxTime` (7 and 90 days)
instead of a shorter explicit cap. This matches the published scripts.
**Do not add `--time` back.**

---

## 3. Data lineage

```
/prj/acribis/heedb_v5.0/ECG/I0001            raw MGH source (1,818,247 pts / 10,608,417 ECGs)
  └─ build_heedb_cohort.py --n_patients -1   run_build_heedb_cohort_full.sh
       └─ heedb_v5/files/heedb_clean_cohort_full.csv
            8,438,735 ECGs / 1,499,141 patients
  └─ prep_heedb_fairseq.py --shard-size 10000  run_prep_heedb_fairseq_full.sh
       └─ heedb_v5/data/heedb_fairseq_full/   ~846 shard files, ~1.0 TB
  └─ fairseq-signals hydra_train.py            run_finetune_heedb_full12_2xh100.sh
       └─ heedb_v5/checkpoints/finetune_heedb_cosine_v5_full12_2xh100/
```

Cohort attrition: 10,608,417 raw → 9,166,583 after MACE labelling and the
step 6a/6b exclusions → **8,438,735** after the step 9b flat-lead QC removed
727,848 dead-lead recordings.

Split (patient-level, stratified 70/15/15):
train 5,891,214 · val 1,280,178 · test 1,267,343.

---

## 4. On-disk format — SHARDED arrays, not one file per sample

Each shard is **one** `.npy` of shape `(10000, 12, 2500)` float32 (~1.20 GB),
written once, sequentially:

```
train_shard_0000.npy … train_shard_0589.npy
val_shard_0000.npy   … val_shard_0128.npy
test_shard_0000.npy  … test_shard_0126.npy
```

Manifest entries are `"<shard>.npy#<row>"`, e.g. `train_shard_0000.npy#1234`.

**Why:** file COUNT, not bytes, is the binding cost on BeeGFS. Measured on this
data: `mksquashfs` manages ~9 files/s on 120 KB files, so squashing 9.17M loose
files takes 271 h serial / ~54 h at 5-way parallel, and per-batch squashing would
need thousands of FUSE mounts (kernel `max_user_instances` default 1024).
Sharding keeps only **one file in flight at a time** (the shard being written)
and drops the total file count to ~846. Requested by IT (cluster migration).

Do **not** reintroduce:
- one-`.npy`-per-sample (millions of files)
- incremental `mksquashfs` append (O(n²) — the append cost grows with image
  size; it burned 79 h and had only reached chunk 26 of 118)

---

## 5. Required code revisions

| File | Change | Notes |
|---|---|---|
| `fairseq-signals/fairseq_signals/data/ecg/raw_ecg_dataset.py` | `_SHARD_CACHE` + `_load_shard_row()`; `FileECGDataset.__getitem__` handles `"<shard>.npy#<row>"` | **UNTRACKED by git** — `.gitignore` line 7 (`data/`) also matches `fairseq_signals/data/`. Backup: `outputs/_backup_20261006_shardpatch/raw_ecg_dataset.py.patched` |
| `heedb_v5/src/prep_heedb_fairseq.py` | new `--shard-size` writer (`_process_split_sharded`); `_process_one` optional 11th arg `return_array` | existing modes untouched |
| `heedb_v5/src/build_heedb_cohort.py` | new `--n_patients` flag | default `None` still reproduces the published 200k cohort exactly |
| `configs/heedb/finetune_heedb_cosine_v5_full12.yaml` | full-cohort config | see §6 |

The reader change is **backward compatible**: entries without `#` take the
original `np.load(path)` branch, so all existing datasets are unaffected.

---

## 6. Fine-tune settings

Config `configs/heedb/finetune_heedb_cosine_v5_full12.yaml` — a copy of
`finetune_heedb_cosine_v5_rawnorm.yaml` with identical optimisation
hyperparameters (lr 1e-5, weight_decay 0.05, dropout stack, label_smoothing 0.05,
patience 3, `normalize: true`). Only epoch-derived counts, output paths and the
DDP block differ:

| Setting | Value |
|---|---|
| `max_epoch` | 12 (cap — `patience: 3` may stop earlier) |
| effective batch | 256/GPU × 2 = **512** |
| `warmup_updates` | 1 epoch, recomputed at launch from the real `dataset_summary.json` |
| `freeze_finetune_updates` | 25292 (2 epochs at bs=512) |
| `distributed_world_size` | 2, `find_unused_parameters: true` |
| `keep_last_epochs` | -1 (every epoch checkpoint retained) |
| normalisation | runtime per-lead stats from the **new** full-cohort `train_stats/` |

`find_unused_parameters: true` and an explicit `distributed_training` block are
both required — without them the DDP launch fails outright (the latter at Hydra
config-composition time).

---

## 7. Validation performed before launch

Run `bash heedb_v5/slurm_scripts/run_shard_ddp_smoke.sh` to re-check.

| Check | Result |
|---|---|
| Sharded vs per-sample labels | **sha256 MATCH** (all 3 splits) |
| Sharded vs per-sample `train_stats` | **sha256 MATCH** |
| Every manifest entry resolves through the patched reader | 5,000/5,000 both layouts, 0 bad |
| tsv size column == `nbytes+128` | yes (so `min_sample_size` semantics unchanged) |
| Sharded data trains + writes checkpoints | yes (1-GPU smoke, `end of epoch 1`) |
| Backward compatibility (per-sample entries) | yes |
| Throughput, 100k-sample probe @40 workers | 136 ECG/s, 0 failures, 1.20 GB shard / 59–89 s |

Residual gap: the smoke ran at `world_size=1` (only one H100 was free), so DDP
**and** shards were not exercised in a single job. DDP was proven separately
(job 726805, `COMPLETED`); the shard change is a pure data-read path.

---

## 8. Expected outputs

| Path | Content |
|---|---|
| `heedb_v5/data/heedb_fairseq_full/` | ~846 shard `.npy` (~1.0 TB) + `*.tsv`, `*_labels/`, `train_stats/`, `*_metadata.csv`, `dataset_summary.json` |
| `heedb_v5/checkpoints/finetune_heedb_cosine_v5_full12_2xh100/` | `checkpoint_best.pt` (selected on val AUPRC) + every epoch checkpoint |
| `heedb_v5/logs/finetune_heedb_cosine_v5_full12_2xh100.log` | fairseq JSON log |

Estimated wall: prep **~17–25 h**, fine-tune **~45 h** → **~2.7 days**.

---

## 9. Consequences for the paper

The prep stage regenerates the patient-level 70/15/15 split, so the **internal
test set is not the published one**. All HEEDB-side results (internal *and*
external, since external runs use HEEDB-trained embeddings) must be regenerated
to stay consistent. The poster keeps the frozen 200k-cohort results; the two
result sets must never be mixed in one table or figure without an explicit
provenance label.

Before re-running the HEEDB-side experiments, also note:
- the HEEDB **tabular** arms need retraining too (they use the same split)
- `results_dfs.pkl` carries no patient ID, so CIs are row-wise and
  anti-conservative (~√5.67 inflated for HEEDB)
