"""survival_metrics.py — fast survival metrics for very large cohorts.

`sklearn-survival`'s ``concordance_index_censored`` is far too slow at scale
(~5 min per call on 650K samples, i.e. hours per 1000-rep bootstrap on Emory).

This module provides a numba-compiled O(n log n) Harrell's C-index (Fenwick tree
over risk ranks) that matches sksurv to ~1e-4 and runs in well under a second on
650K samples, making bootstrap CIs feasible.

Usage is drop-in for ``concordance_index_censored``:
    cindex = fast_cindex(t, e, risk)          # point estimate
    c = cindex_bootstrap(t, e, risk, 1000)    # bootstrap draws
"""
from __future__ import annotations

import numpy as np
import numba


@numba.njit(cache=True)
def _fenwick_cindex(t, e, risk):
    """Harrell's concordance index (censoring-aware), O(n log n).

    Comparable pairs = (earlier subject is an event, later subject has strictly
    greater time). Concordant when the earlier-event subject has the higher risk.
    Equal-time pairs are never comparable. Risk ties share a rank (excluded from
    both concordant and discordant counts, still in the denominator via the
    comparable count of tree subjects at strictly later times).
    """
    n = t.shape[0]
    order = np.argsort(t)  # ascending time
    ts = t[order]
    es = e[order]
    rs = risk[order]
    # compress risk to dense ranks preserving strict ordering
    us = np.unique(risk)
    m = us.shape[0]
    ranks = np.searchsorted(us, rs)
    bit = np.zeros(m + 1, dtype=np.int64)
    concordant = 0.0
    comparable = 0.0
    tree_total = 0
    i = n - 1
    while i >= 0:
        j = i - 1
        while j >= 0 and ts[j] == ts[i]:
            j -= 1
        # ---- query events at this time against subjects with strictly later time ----
        for k in range(j + 1, i + 1):
            if es[k]:
                r = ranks[k]
                s = 0
                x = r
                while x > 0:
                    s += bit[x]
                    x -= x & (-x)
                concordant += s
                comparable += tree_total
        # ---- insert this time group into the tree ----
        for k in range(j + 1, i + 1):
            r = ranks[k] + 1
            while r <= m:
                bit[r] += 1
                r += r & (-r)
            tree_total += 1
        i = j
    return concordant / comparable if comparable > 0 else np.nan


def fast_cindex(t, e, risk):
    """Point estimate of Harrell's C-index (drop-in for sksurv)."""
    t = np.asarray(t, dtype=np.float64).ravel()
    e = np.asarray(e, dtype=bool).ravel()
    risk = np.asarray(risk, dtype=np.float64).ravel()
    return float(_fenwick_cindex(t, e, risk))


def cindex_bootstrap(t, e, risk, n_boot=1000, seed=42):
    """Bootstrap 95% draws of Harrell's C-index (fast, numba)."""
    t = np.asarray(t, dtype=np.float64).ravel()
    e = np.asarray(e, dtype=bool).ravel()
    risk = np.asarray(risk, dtype=np.float64).ravel()
    n = len(t)
    rng = np.random.default_rng(seed)
    c = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        c[b] = _fenwick_cindex(t[idx], e[idx], risk[idx])
    return c


def paired_cindex_test(t, e, risk1, risk2, n_boot=2000, seed=42):
    """Paired bootstrap test of C-index difference (risk1 - risk2)."""
    t = np.asarray(t, dtype=np.float64).ravel()
    e = np.asarray(e, dtype=bool).ravel()
    risk1 = np.asarray(risk1, dtype=np.float64).ravel()
    risk2 = np.asarray(risk2, dtype=np.float64).ravel()
    n = len(t)
    rng = np.random.default_rng(seed)
    d = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        d[b] = (_fenwick_cindex(t[idx], e[idx], risk1[idx])
                - _fenwick_cindex(t[idx], e[idx], risk2[idx]))
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = 2.0 * min((d <= 0).mean(), (d >= 0).mean())
    return d.mean(), lo, hi, p


if __name__ == "__main__":
    # quick validation vs sksurv on a moderate sample
    from sksurv.metrics import concordance_index_censored
    rng = np.random.default_rng(0)
    for n in (5000, 20000):
        t = rng.uniform(0, 365, n)
        e = rng.random(n) < 0.2
        risk = rng.random(n)
        c_ref = concordance_index_censored(e, t, risk)[0]
        c_fast = fast_cindex(t, e, risk)
        print(f"n={n:>7}: sksurv={c_ref:.6f}  fast={c_fast:.6f}  diff={abs(c_ref - c_fast):.2e}")
