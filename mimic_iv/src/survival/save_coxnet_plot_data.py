#!/usr/bin/env python3
"""Quick script: train no-PCA Coxnet and save plot_data.npz for re-plotting."""
import numpy as np, sys
from pathlib import Path
sys.path.insert(0, 'mimic_iv/src/survival')
from train_coxnet_survival import load_embeddings, load_tabular, load_labels
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import concordance_index_censored

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--emb_dir", required=True)
parser.add_argument("--label_dir", required=True)
parser.add_argument("--tabular_dir", required=True)
parser.add_argument("--out_dir", required=True)
parser.add_argument("--dataset", required=True)
args = parser.parse_args()

X_tr = np.nan_to_num(np.concatenate([load_embeddings(args.emb_dir,'train'), load_tabular(args.tabular_dir,'train')],1), nan=0)
X_te = np.nan_to_num(np.concatenate([load_embeddings(args.emb_dir,'test'), load_tabular(args.tabular_dir,'test')],1), nan=0)
e_tr,t_tr = load_labels(args.label_dir,'train'); e_te,t_te = load_labels(args.label_dir,'test')
y_tr = np.array([(bool(e),t) for e,t in zip(e_tr,t_tr)], dtype=[('event',bool),('time',float)])

m = CoxnetSurvivalAnalysis(l1_ratio=0.01, alphas=[0.001], max_iter=2000, normalize=True)
m.fit(X_tr, y_tr)
risk = m.predict(X_te)
c = concordance_index_censored(e_te.astype(bool), t_te, risk)[0]
print(f'{args.dataset.upper()} test c-index: {c:.4f}')

Path(args.out_dir).mkdir(parents=True, exist_ok=True)
np.savez_compressed(f'{args.out_dir}/plot_data.npz', t_test=t_te, e_test=e_te.astype(bool), risk_test=risk, best_pc=777, dataset=args.dataset)
print(f'Saved {args.out_dir}/plot_data.npz')
