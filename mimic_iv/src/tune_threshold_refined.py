#!/usr/bin/env python3
"""Tune decision thresholds on validation and evaluate on test for refined models."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score


def load_memmap_array(path: Path) -> np.ndarray:
    header = path.with_name(path.stem + "_header.pkl")
    with header.open("rb") as f:
        meta = pickle.load(f)
    arr = np.memmap(path, mode="r", shape=tuple(meta["shape"]), dtype=meta["dtype"])
    return np.asarray(arr).reshape(-1)


def to_prob(scores: np.ndarray) -> np.ndarray:
    if np.min(scores) < 0.0 or np.max(scores) > 1.0:
        return 1.0 / (1.0 + np.exp(-scores))
    return scores


def best_threshold_for_f1(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    thresholds = np.linspace(0.05, 0.95, 181)
    best_t = 0.5
    best_f1 = -1.0
    for t in thresholds:
        y_pred = (y_prob >= t).astype(np.int32)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t, float(best_f1)


def summarize(y_true: np.ndarray, y_prob: np.ndarray, t: float) -> dict:
    y_pred = (y_prob >= t).astype(np.int32)
    return {
        "threshold": float(t),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def main() -> None:
    root = Path('/prj/acribis/ecg_mace/outputs')
    models = [
        'refined_dr0.1_wd0.0005_fz500',
        'refined_dr0.1_wd0.001_fz500',
    ]

    rows = []
    for model in models:
        val_dir = root / 'val_eval' / model
        test_dir = root / 'test_eval' / model

        y_val = load_memmap_array(val_dir / 'targets_val.npy').astype(np.int32)
        s_val = load_memmap_array(val_dir / 'outputs_val.npy').astype(np.float64)
        p_val = to_prob(s_val)

        y_test = load_memmap_array(test_dir / 'targets_test.npy').astype(np.int32)
        s_test = load_memmap_array(test_dir / 'outputs_test.npy').astype(np.float64)
        p_test = to_prob(s_test)

        best_t, best_val_f1 = best_threshold_for_f1(y_val, p_val)

        val_at_05 = summarize(y_val, p_val, 0.5)
        val_at_best = summarize(y_val, p_val, best_t)
        test_at_05 = summarize(y_test, p_test, 0.5)
        test_at_best = summarize(y_test, p_test, best_t)

        rows.append({
            'model': model,
            'best_threshold_from_val_f1': best_t,
            'val_f1_at_0.5': val_at_05['f1'],
            'val_f1_at_best_t': val_at_best['f1'],
            'test_f1_at_0.5': test_at_05['f1'],
            'test_f1_at_best_t': test_at_best['f1'],
            'test_precision_at_0.5': test_at_05['precision'],
            'test_precision_at_best_t': test_at_best['precision'],
            'test_recall_at_0.5': test_at_05['recall'],
            'test_recall_at_best_t': test_at_best['recall'],
            'delta_test_f1': test_at_best['f1'] - test_at_05['f1'],
            'best_val_f1': best_val_f1,
        })

    out_dir = root / 'test_eval' / 'report_refined_comparison'
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(rows)
    out_csv = out_dir / 'threshold_tuning_summary.csv'
    df.to_csv(out_csv, index=False)

    md_lines = [
        '# Validation Threshold Tuning (F1 objective)',
        '',
        'Thresholds tuned on validation set and applied to test set.',
        '',
        df.to_markdown(index=False),
    ]
    (out_dir / 'threshold_tuning_summary.md').write_text('\n'.join(md_lines), encoding='utf-8')

    print(df.to_string(index=False))
    print(f'\nSaved: {out_csv}')


if __name__ == '__main__':
    main()
