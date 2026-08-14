#!/usr/bin/env python3
"""Bootstrap 95% CI for c-index across all Coxnet models."""
import numpy as np
from sksurv.metrics import concordance_index_censored

MODELS = [
    ("MIMIC  Coxnet",       "outputs/coxnet_survival_mimic/plot_data.npz"),
    ("HEEDB  Coxnet",       "outputs/coxnet_survival_heedb/plot_data.npz"),
]

N_BOOT = 200

for label, path in MODELS:
    d = np.load(path)
    t = d["t_test"]
    e = d["e_test"].astype(bool)
    risk = d["risk_test"]
    n = len(t)

    c_idx = concordance_index_censored(e, t, risk)[0]
    print(f"{label}: c-index = {c_idx:.4f}  (bootstrapping {N_BOOT} reps, n={n:,}) ...", flush=True)

    np.random.seed(42)
    bs = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = np.random.choice(n, n, replace=True)
        bs[i] = concordance_index_censored(e[idx], t[idx], risk[idx])[0]
        if (i + 1) % 50 == 0:
            print(f"  ... {i+1}/{N_BOOT}", flush=True)

    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"  => {c_idx:.4f}  [95% CI: {lo:.4f} – {hi:.4f}]\n", flush=True)

print("Done.")
