#!/usr/bin/env python3
"""Summarize augmentation grid v1 results after job completion."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path('/prj/acribis/ecg_mace')
LOG_GLOB = ROOT / 'slurm_outputs'
OUT_DIR = ROOT / 'outputs' / 'aug_grid_v1_summary'

VAL_PATTERN = re.compile(r"\[val\]\[INFO\]\s*-\s*(\{.*?\})", re.DOTALL)
TRAIN_PATTERN = re.compile(r"\[train\]\[INFO\]\s*-\s*(\{.*?\})", re.DOTALL)


def _to_float(x: Any) -> float | None:
    try:
        if isinstance(x, str) and x.strip().lower() == 'nan':
            return None
        return float(x)
    except Exception:
        return None


def _json_rows(pattern: re.Pattern[str], text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for blob in pattern.findall(text):
        try:
            rows.append(json.loads(blob))
        except json.JSONDecodeError:
            continue
    return rows


def _extract_parts(run: str) -> tuple[str | None, float | None]:
    # run format: aug_v1_pA_mlp0.4
    m1 = re.search(r'_p([A-Z])_', run)
    m2 = re.search(r'_mlp([0-9.]+)$', run)
    preset = m1.group(1) if m1 else None
    mlp = _to_float(m2.group(1)) if m2 else None
    return preset, mlp


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(LOG_GLOB.glob('output_aug_v1_*.txt'))
    if not files:
        raise SystemExit('No aug_v1 log files found.')

    rows: list[dict[str, Any]] = []
    for f in files:
        run = f.stem.replace('output_', '')
        text = f.read_text(encoding='utf-8', errors='ignore')
        vals = _json_rows(VAL_PATTERN, text)
        trains = _json_rows(TRAIN_PATTERN, text)

        if not vals:
            rows.append({
                'run_name': run,
                'status': 'no_val_metrics',
                'best_val_auprc': None,
                'last_val_auprc': None,
                'last_val_auroc': None,
                'last_val_loss': None,
                'last_train_loss': None,
            })
            continue

        best_score = None
        best_epoch = None
        for v in vals:
            s = _to_float(v.get('val_auprc'))
            if s is None:
                continue
            if best_score is None or s > best_score:
                best_score = s
                best_epoch = _to_float(v.get('epoch'))

        last_val = vals[-1]
        last_train = trains[-1] if trains else {}
        preset, mlp = _extract_parts(run)

        rows.append({
            'run_name': run,
            'status': 'finished' if 'done training' in text else 'incomplete',
            'preset': preset,
            'mask_leads_prob': mlp,
            'best_val_auprc': best_score,
            'best_val_epoch': best_epoch,
            'last_val_auprc': _to_float(last_val.get('val_auprc')),
            'last_val_auroc': _to_float(last_val.get('val_auroc')),
            'last_val_loss': _to_float(last_val.get('val_loss')),
            'last_train_loss': _to_float(last_train.get('train_loss')),
            'log_file': str(f),
            'checkpoint_best': f"/prj/acribis/ecg_mace/checkpoints/mimic_grid_aug_v1/{run}/checkpoint_best.pt",
        })

    df = pd.DataFrame(rows)
    df = df.sort_values(by=['best_val_auprc', 'last_val_auprc'], ascending=False, na_position='last')

    csv_path = OUT_DIR / 'aug_grid_v1_leaderboard.csv'
    md_path = OUT_DIR / 'aug_grid_v1_summary.md'
    df.to_csv(csv_path, index=False)

    top = df.head(8)
    # Aggregate trends
    agg_lines = []
    valid = df.dropna(subset=['best_val_auprc'])
    if not valid.empty:
        by_preset = valid.groupby('preset', as_index=False)['best_val_auprc'].mean().sort_values('best_val_auprc', ascending=False)
        by_mlp = valid.groupby('mask_leads_prob', as_index=False)['best_val_auprc'].mean().sort_values('best_val_auprc', ascending=False)
        agg_lines.append('### Aggregate Trends')
        agg_lines.append('')
        agg_lines.append('Average best_val_auprc by preset:')
        for _, r in by_preset.iterrows():
            agg_lines.append(f"- preset {r['preset']}: {r['best_val_auprc']:.6f}")
        agg_lines.append('')
        agg_lines.append('Average best_val_auprc by mask_leads_prob:')
        for _, r in by_mlp.iterrows():
            agg_lines.append(f"- mask_leads_prob {r['mask_leads_prob']:.2f}: {r['best_val_auprc']:.6f}")

    winner = df.iloc[0].to_dict() if not df.empty else None

    lines = [
        '# Augmentation Grid v1 Summary',
        '',
        f"Total runs parsed: {len(df)}",
        '',
    ]
    if winner and winner.get('best_val_auprc') is not None:
        lines += [
            '## Best Run',
            '',
            f"- run_name: {winner['run_name']}",
            f"- best_val_auprc: {winner['best_val_auprc']:.6f}",
            f"- last_val_auprc: {winner['last_val_auprc']:.6f}",
            f"- last_val_auroc: {winner['last_val_auroc']:.6f}",
            f"- checkpoint: {winner['checkpoint_best']}",
            '',
        ]

    lines += ['## Leaderboard (Top 8)', '', top.to_markdown(index=False), '']
    lines += agg_lines
    lines += ['', f"Full CSV: `{csv_path}`"]

    md_path.write_text('\n'.join(lines), encoding='utf-8')

    print(f"Saved: {csv_path}")
    print(f"Saved: {md_path}")
    if winner and winner.get('best_val_auprc') is not None:
        print(f"Best run: {winner['run_name']} | best_val_auprc={winner['best_val_auprc']:.6f}")


if __name__ == '__main__':
    main()
