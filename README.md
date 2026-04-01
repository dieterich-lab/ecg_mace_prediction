# ECG MACE Prediction

This repository contains a full pipeline to prepare ECG datasets from MIMIC-IV, fine-tune fairseq-signals models, run evaluations, and track experiments with MLflow.

The repository supports two cohort variants:
- CV-death MACE
- All-cause-death MACE

## What Is Included In This Repository

Code and configs that are available in GitHub:
- Data preparation and cohort scripts in mimic_iv/src
- Training and validation code in fairseq-signals
- Model configs in configs/mimic
- Dependency file requirements.txt

Not included in GitHub:
- Raw MIMIC data
- Preprocessed ECG arrays and generated manifests
- Checkpoints, run outputs, and large artifacts

## Repository Layout

- mimic_iv/src
	- build_cohort.py (CV-death cohort)
	- build_cohort_allcause.py (all-cause cohort)
	- prepare_mimic_mace_data.py (generic prep; supports dynamic horizons)
	- prepare_mimic_mace_data_allcause.py (all-cause wrapper; supports dynamic horizons)
	- generate_train_stats.py (mean/std generation)
	- mlflow_log_run.py (post-run MLflow logging)
- configs/mimic
	- Base and tuned training configs for CV and all-cause runs
- fairseq-signals
	- Local editable training/inference package

## Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Optional MLflow UI:

```bash
mlflow ui --port 5000
```

## Data Preparation

Use one of the two prep entry points below.

### 1) CV-death pipeline

Single horizon:

```bash
python mimic_iv/src/prepare_mimic_mace_data.py \
	--cohort_csv <path_to_cv_cohort_csv> \
	--record_list_csv <path_to_record_list.csv> \
	--files_root <path_to_wfdb_files_root> \
	--output_dir <output_dir> \
	--prediction_window_days 365 \
	--death_component cv
```

Multiple horizons in one run:

```bash
python mimic_iv/src/prepare_mimic_mace_data.py \
	--cohort_csv <path_to_cv_cohort_csv> \
	--record_list_csv <path_to_record_list.csv> \
	--files_root <path_to_wfdb_files_root> \
	--output_dir <output_root> \
	--horizons_days 30,90,365,730,1095 \
	--death_component cv
```

### 2) All-cause pipeline

Single or multiple horizons:

```bash
python mimic_iv/src/prepare_mimic_mace_data_allcause.py \
	--output_root <output_root> \
	--horizons_days 30,90,365,730,1095
```

Notes:
- The all-cause wrapper can build cohort on the fly if cohort_csv is not provided.
- To disable pre-event exclusion, set exclude_hours_around_mace to 0.

## Example Config

An example config used for 365-day all-cause training is available at:
- configs/mimic/example_mace_365_allcause.yaml

Use it with a training launcher by setting:

```bash
CONFIG_NAME=example_mace_365_allcause
```

## Simple SLURM Examples

### 1) Finetuning Job

```bash

python -u fairseq-signals/fairseq_cli/hydra_train.py \
	--config-dir configs/mimic \
	--config-name example_mace_365_allcause
```

### 2) Inference/Evaluation Job

```bash

python fairseq-signals/fairseq_cli/hydra_validate.py \
	--config-dir configs/mimic \
	--config-name example_mace_365_allcause \
	common_eval.path=<CHECKPOINT_BEST_PT> \
	dataset.valid_subset=test \
	common_eval.results_path=<PROJECT_ROOT>/outputs/test_eval/example \
	common_eval.extract='[output,target]' \
	task.data=<DATA_ROOT_365D> \
	task.label_file=<DATA_ROOT_365D>/test_labels/y.npy \
	task.mean_path=<DATA_ROOT_365D>/train_stats/mean.txt \
	task.std_path=<DATA_ROOT_365D>/train_stats/std.txt
```
