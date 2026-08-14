#!/usr/bin/env python3
"""Train Coxnet on ECG-only embeddings (no clinical features), save plot_data.npz."""
import numpy as np, sys
from pathlib import Path
sys.path.insert(0, 'mimic_iv/src/survival')
from train_coxnet_survival import load_embeddings, load_labels
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--emb_dir", required=True)
parser.add_argument("--label_dir", required=True)
parser.add_argument("--out_dir", required=True)
parser.add_argument("--dataset", required=True)
args = parser.parse_args()

# ECG-only: no tabular features
X_tr = np.nan_to_num(load_embeddings(args.emb_dir, 'train'), nan=0)
X_val = np.nan_to_num(load_embeddings(args.emb_dir, 'val'), nan=0)
X_te = np.nan_to_num(load_embeddings(args.emb_dir, 'test'), nan=0)

e_tr, t_tr = load_labels(args.label_dir, 'train')
e_val, t_val = load_labels(args.label_dir, 'val')
e_te, t_te = load_labels(args.label_dir, 'test')

y_tr = np.array([(bool(e), t) for e, t in zip(e_tr, t_tr)], dtype=[('event', bool), ('time', float)])
y_val = np.array([(bool(e), t) for e, t in zip(e_val, t_val)], dtype=[('event', bool), ('time', float)])

print(f"Train: X={X_tr.shape}, Val: X={X_val.shape}, Test: X={X_te.shape}")

# Grid search (same as original coxnet)
best_c = 0.0
best_model = None
for l1r in [0.01, 0.25, 0.5, 0.75, 1.0]:
    for alpha in [1e-3, 1e-2, 1e-1, 0.5, 1.0]:
        m = CoxnetSurvivalAnalysis(l1_ratio=l1r, alphas=[alpha], max_iter=2000, normalize=True)
        m.fit(X_tr, y_tr)
        risk = m.predict(X_val)
        c_val = concordance_index_censored(y_val['event'], y_val['time'], risk)[0]
        print(f"  l1r={l1r:.2f}  a={alpha:.0e}  val c={c_val:.4f}", end="")
        if c_val > best_c:
            best_c = c_val; best_model = m
            print(" ***")
        else:
            print()

print(f"\nBest val c: {best_c:.4f}")
risk_test = best_model.predict(X_te)
c_test = concordance_index_censored(e_te.astype(bool), t_te, risk_test)[0]
print(f"Test c-index: {c_test:.4f}")

Path(args.out_dir).mkdir(parents=True, exist_ok=True)
np.savez_compressed(f'{args.out_dir}/plot_data.npz',
    t_test=t_te, e_test=e_te.astype(bool), risk_test=risk_test,
    best_pc=777, dataset=args.dataset)
print(f"Saved {args.out_dir}/plot_data.npz")
