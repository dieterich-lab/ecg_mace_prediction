# MACE Prediction Using ECG-FM Foundation Model

This project aims to predict Major Adverse Cardiovascular Events (MACE) from ECG data using machine learning and deep learning techniques. It leverages MIMIC-IV data and includes data preparation, model training, evaluation, and experiment tracking.

## Project Structure

- fix_checkpoint.py — Utility for checkpoint management
- mimic_iv/ — Scripts for MIMIC-IV data processing and model evaluation
- ckpts/ — Model checkpoints and configs
- configs/ — Configuration files
- data/ — Raw and processed ECG data
- fairseq-signals/ — Custom Fairseq extension for signal processing
- hosp/ — Hospital data files
- outputs/ — Experiment outputs and logs
- slurm_outputs/ — SLURM job outputs
- slurm_scripts/ — SLURM job scripts
# ECG MACE Prediction

Predict Major Adverse Cardiovascular Events (MACE) from ECG data using a combination of signal modeling (Fairseq-based) and downstream classifiers. The codebase includes cohort creation for MIMIC-IV, data preparation, training/evaluation scripts, and experiment tracking with MLflow.

**Key concepts:** ECG arrays are stored in `data/` (e.g., `ecg_array.npy`), cohort metadata is created from MIMIC admissions/diagnoses in `hosp/`, and the `fairseq-signals/` package provides the core signal modeling utilities.

**Project layout (important folders & files):**
- `mimic_iv/` — data prep, cohort building, evaluation and MLflow logging (scripts such as `build_cohort.py`, `prepare_mimic_mace_data.py`, `tune_threshold_refined.py`, `mlflow_log_run.py`).
- `data/` — prepared ECG arrays, ID lists, and per-patient ECG files.
- `hosp/` — MIMIC CSVs used to derive labels (e.g., `admissions.csv`, `diagnoses_icd.csv`).
- `fairseq-signals/` — local editable package with model training & inference utilities.
- `ckpts/` & `checkpoints/` — trained model weights and saved artifacts.
- `outputs/` — evaluation results, plots, and experiment summaries.

## Quick setup

1. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

2. If you plan to develop inside `fairseq-signals` install it in editable mode (already in `requirements.txt` as a local editable):

```bash
pip install -e ./fairseq-signals
```

3. (Optional) Start MLflow UI to track runs locally:

```bash
mlflow ui --port 5000
# then open http://localhost:5000
```

## Typical workflow

1. Build cohort labels from MIMIC:

```bash
python mimic_iv/build_cohort.py
```

2. Prepare features / fairseq inputs (example):

```bash
python mimic_iv/prepare_mimic_mace_data.py
```

3. Train or fine-tune the model (uses `fairseq-signals` utilities). Example (adapt paths/args):

```bash
# example, replace with actual training command from your experiments
python -m fairseq_cli.train --config-dir configs/mimic --config-name train
```

4. Tune thresholds and evaluate:

```bash
python mimic_iv/tune_threshold_refined.py
```

## Running tests & lint

Run tests (if present) and lint locally:

```bash
pytest
flake8 .
```

## CI / reproducibility notes

- Keep `requirements.txt` up to date. The repo contains a basic `requirements.txt` at the project root.
- A GitHub Actions workflow (`.github/workflows/ci.yml`) is recommended to run linting and tests on PRs.

## Contact / next steps

If you want, I can:
- Add a `ci.yml` GitHub Actions workflow
- Expand the `requirements.txt` with exact pinned versions
- Add example training and inference commands into a `scripts/` folder

References: see scripts under `mimic_iv/` and `fairseq-signals/` for more details.
