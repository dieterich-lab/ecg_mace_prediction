# MACE Prediction Using ECG-FM Foundation Model

This project aims to predict Major Adverse Cardiovascular Events (MACE) from ECG data using machine learning and deep learning techniques. It leverages MIMIC-IV data and includes data preparation, model training, evaluation, and experiment tracking.



**Project layout (important folders & files):**
- `mimic_iv/` — data prep, cohort building, evaluation and MLflow logging (scripts such as `build_cohort.py`, `prepare_mimic_mace_data.py`, `tune_threshold_refined.py`, `mlflow_log_run.py`).
- `fairseq-signals/` — local editable package with model training & inference utilities.

Note: large data directories (e.g., processed ECG arrays) and runtime outputs are intentionally excluded from version control — see `.gitignore`.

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
