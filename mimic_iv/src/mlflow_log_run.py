#!/usr/bin/env python3
"""Log a run to MLflow from fairseq/fairseq-signals log output.

This parser is intentionally simple and generic:
- Reads JSON payloads from [<tag>][INFO] log lines.
- Canonicalizes tags to train/val/test.
- Logs numeric metrics with stable metric key names.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import mlflow

INFO_JSON_PATTERN = re.compile(r"\[([^\]]+)\]\[INFO\]\s*-\s*(\{.*?\})(?=\n|$)", re.DOTALL)
PIPE_TEST_PATTERN = re.compile(r"\[test\]\[INFO\]\s*-\s*valid on 'test' subset\s*\|\s*(.+)")

CONTROL_KEYS = {"epoch", "update", "num_updates"}
CANONICAL_PREFIXES = ("train_", "val_", "test_")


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


def _as_int(v: Any) -> int | None:
    f = _as_float(v)
    if f is None:
        return None
    return int(f)


def _canonical_split(tag: str) -> str | None:
    t = tag.strip().lower()
    if "train" in t:
        return "train"
    if "val" in t or "valid" in t:
        return "val"
    if "test" in t:
        return "test"
    return None


def _load_split_rows(text: str) -> dict[str, list[dict[str, Any]]]:
    rows: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for tag, blob in INFO_JSON_PATTERN.findall(text):
        split = _canonical_split(tag)
        if split is None:
            continue
        try:
            rows[split].append(json.loads(blob))
        except json.JSONDecodeError:
            continue
    return rows


def _load_pipe_test_rows(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for body in PIPE_TEST_PATTERN.findall(text):
        row: dict[str, Any] = {}
        for part in body.split("|"):
            token = part.strip()
            if not token or " " not in token:
                continue
            key, value = token.split(None, 1)
            row[f"test_{key.strip()}"] = value.strip()
        if row:
            rows.append(row)
    return rows


def _normalize_metric_key(split: str, key: str) -> str | None:
    k = key.strip()
    if not k or k.startswith("_") or k in CONTROL_KEYS:
        return None
    if k.startswith(CANONICAL_PREFIXES):
        return k
    return f"{split}_{k}"


def _numeric_metrics(split: str, row: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, value in row.items():
        metric_key = _normalize_metric_key(split, key)
        if metric_key is None:
            continue
        v = _as_float(value)
        if v is not None:
            out[metric_key] = v
    return out


def _step_from_row(row: dict[str, Any]) -> int | None:
    for key in ("epoch", "num_updates", "update"):
        step = _as_int(row.get(key))
        if step is not None:
            return step
    return None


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
    parser.add_argument("--tracking-uri", default="file:///prj/acribis/ecg_mace_prediction/mlruns")
    parser.add_argument("--experiment-name", default="ecg_mace_prediction")
    parser.add_argument("--param", action="append", default=[], help="key=value")
    parser.add_argument("--tag", action="append", default=[], help="key=value")
    parser.add_argument("--skip-if-exists", action="store_true")
    args = parser.parse_args()

    if not args.log_file.exists():
        raise FileNotFoundError(f"log file not found: {args.log_file}")

    text = args.log_file.read_text(encoding="utf-8", errors="ignore")
    split_rows = _load_split_rows(text)
    train_rows = split_rows["train"]
    val_rows = split_rows["val"]
    test_rows = split_rows["test"]

    # Backward-compat: very old pipe-style test lines.
    if not test_rows:
        test_rows = _load_pipe_test_rows(text)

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
            for row in train_rows:
                step = _step_from_row(row)
                for key, value in _numeric_metrics("train", row).items():
                    if step is None:
                        mlflow.log_metric(key, value)
                    else:
                        mlflow.log_metric(key, value, step=step)
            last_train = train_rows[-1]
            for key, value in _numeric_metrics("train", last_train).items():
                mlflow.log_metric(f"last_{key}", value)

        if val_rows:
            for row in val_rows:
                step = _step_from_row(row)
                for key, value in _numeric_metrics("val", row).items():
                    if step is None:
                        mlflow.log_metric(key, value)
                    else:
                        mlflow.log_metric(key, value, step=step)

            best_idx = None
            best_auprc = None
            for i, row in enumerate(val_rows):
                val_metrics = _numeric_metrics("val", row)
                s = val_metrics.get("val_auprc")
                if s is None:
                    continue
                if best_auprc is None or s > best_auprc:
                    best_auprc = s
                    best_idx = i

            last = val_rows[-1]
            for key, value in _numeric_metrics("val", last).items():
                mlflow.log_metric(f"last_{key}", value)

            if best_idx is not None:
                best_row = val_rows[best_idx]
                best_metrics = _numeric_metrics("val", best_row)
                if "val_auprc" in best_metrics:
                    mlflow.log_metric("best_val_auprc", best_metrics["val_auprc"])
                best_step = _step_from_row(best_row)
                if best_step is not None:
                    mlflow.log_metric("best_val_epoch", float(best_step))

        if test_rows:
            last = test_rows[-1]
            for key, value in _numeric_metrics("test", last).items():
                mlflow.log_metric(key, value)

            # Also write last_test_* summary aliases for consistent compare views.
            for key, value in _numeric_metrics("test", last).items():
                mlflow.log_metric(f"last_{key}", value)

        # Always log the raw run log as artifact for auditability.
        mlflow.log_artifact(str(args.log_file), artifact_path="logs")

    print(f"Logged to MLflow: {args.run_name}")


if __name__ == "__main__":
    main()
