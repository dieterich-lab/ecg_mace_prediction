#!/usr/bin/env python3
"""Log a single run directly to MLflow from a run log file.

This enables MLflow-only tracking without intermediate CSV/leaderboard parsing.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import mlflow

VAL_PATTERN = re.compile(r"\[val\]\[INFO\]\s*-\s*(\{.*?\})", re.DOTALL)
TEST_PATTERN = re.compile(r"\[test\]\[INFO\]\s*-\s*(\{.*?\})", re.DOTALL)
TRAIN_PATTERN = re.compile(r"\[train\]\[INFO\]\s*-\s*(\{.*?\})", re.DOTALL)


def _parse_kv(items: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            continue
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _as_float(v: Any) -> float | None:
    try:
        if isinstance(v, str) and v.strip().lower() == "nan":
            return None
        return float(v)
    except (TypeError, ValueError):
        return None


def _load_json_blobs(pattern: re.Pattern[str], text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for blob in pattern.findall(text):
        try:
            rows.append(json.loads(blob))
        except json.JSONDecodeError:
            continue
    return rows


def run_exists(experiment_id: str, run_name: str) -> bool:
    q = f"tags.run_name = '{run_name}'"
    found = mlflow.search_runs(experiment_ids=[experiment_id], filter_string=q, output_format="pandas")
    return not found.empty


def main() -> None:
    parser = argparse.ArgumentParser(description="Log one run into MLflow from log output")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--family", default="other")
    parser.add_argument("--log-file", required=True, type=Path)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--tracking-uri", default="file:///prj/acribis/ecg_mace/mlruns")
    parser.add_argument("--experiment-name", default="ecg_mace")
    parser.add_argument("--param", action="append", default=[], help="key=value")
    parser.add_argument("--tag", action="append", default=[], help="key=value")
    parser.add_argument("--skip-if-exists", action="store_true")
    args = parser.parse_args()

    if not args.log_file.exists():
        raise FileNotFoundError(f"log file not found: {args.log_file}")

    text = args.log_file.read_text(encoding="utf-8", errors="ignore")
    val_rows = _load_json_blobs(VAL_PATTERN, text)
    test_rows = _load_json_blobs(TEST_PATTERN, text)
    train_rows = _load_json_blobs(TRAIN_PATTERN, text)

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment_name)
    exp = mlflow.get_experiment_by_name(args.experiment_name)
    assert exp is not None

    if args.skip_if_exists and run_exists(exp.experiment_id, args.run_name):
        print(f"Run already exists, skipped: {args.run_name}")
        return

    params = _parse_kv(args.param)
    tags = _parse_kv(args.tag)

    with mlflow.start_run(run_name=args.run_name):
        mlflow.set_tag("run_name", args.run_name)
        mlflow.set_tag("family", args.family)
        mlflow.set_tag("source_log_file", str(args.log_file))
        mlflow.set_tag("best_checkpoint", args.checkpoint)

        for k, v in tags.items():
            mlflow.set_tag(k, v)

        for k, v in params.items():
            mlflow.log_param(k, v)

        if train_rows:
            last_train = train_rows[-1]
            tr_loss = _as_float(last_train.get("train_loss"))
            if tr_loss is not None:
                mlflow.log_metric("last_train_loss", tr_loss)

        if val_rows:
            best_idx = None
            best_auprc = None
            for i, row in enumerate(val_rows):
                s = _as_float(row.get("val_auprc"))
                if s is None:
                    continue
                if best_auprc is None or s > best_auprc:
                    best_auprc = s
                    best_idx = i

            last = val_rows[-1]
            for key in ["val_auprc", "val_auroc", "val_loss", "val_f1", "val_precision", "val_recall"]:
                v = _as_float(last.get(key))
                if v is not None:
                    mlflow.log_metric(f"last_{key}", v)

            if best_idx is not None:
                best = val_rows[best_idx]
                v = _as_float(best.get("val_auprc"))
                if v is not None:
                    mlflow.log_metric("best_val_auprc", v)
                ep = _as_float(best.get("epoch"))
                if ep is not None:
                    mlflow.log_metric("best_val_epoch", ep)

        if test_rows:
            last = test_rows[-1]
            for key in ["test_auprc", "test_auroc", "test_loss", "test_f1", "test_precision", "test_recall"]:
                v = _as_float(last.get(key))
                if v is not None:
                    mlflow.log_metric(key, v)

        # Always log the raw run log as artifact for auditability.
        mlflow.log_artifact(str(args.log_file), artifact_path="logs")

    print(f"Logged to MLflow: {args.run_name}")


if __name__ == "__main__":
    main()
