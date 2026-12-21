"""Patient identifiers for patient-clustered bootstrap intervals.

build_final_v3_tree.py writes <MACE_ROOT>/outputs/patient_ids/<cohort>.npy, one id per
row, in exactly the row order of that cohort's evaluation arrays (results_dfs.pkl frames,
the *_external_fusion784* arrays and the HEEDB-MGH test arrays). Cohort keys:
"MIMIC", "HEEDB full", "DZHK", "Heidelberg", "Emory".

If the file is absent (e.g. the canonical tree or final_v2), load_ids() returns None and
callers keep their previous ECG-level resampling unchanged.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def load_ids(root: Path, cohort: str, n: int) -> np.ndarray | None:
    p = Path(root) / "outputs/patient_ids" / f"{cohort}.npy"
    if not p.exists():
        return None
    ids = np.load(p)
    if len(ids) != n:
        raise SystemExit(f"patient ids for {cohort}: {len(ids):,} rows vs {n:,} evaluation rows")
    return ids


def clusters(ids: np.ndarray | None) -> list[np.ndarray] | None:
    """Row indices grouped by patient (None -> ECG-level resampling)."""
    if ids is None:
        return None
    order = np.argsort(ids, kind="stable")
    g = ids[order]
    edges = np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1, len(g)]
    return [order[edges[i]:edges[i + 1]] for i in range(len(edges) - 1)]


def resample(rng: np.random.Generator, n: int, cl: list[np.ndarray] | None) -> np.ndarray:
    """One bootstrap index vector: rows (cl None) or whole patients (cl given)."""
    if cl is None:
        return rng.integers(0, n, n)
    return np.concatenate([cl[j] for j in rng.integers(0, len(cl), len(cl))])
