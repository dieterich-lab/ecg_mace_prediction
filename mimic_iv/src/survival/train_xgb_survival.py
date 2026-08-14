#!/usr/bin/env python3
"""XGBoost Binary Classification with ECG Embeddings + Clinical Features.

Features: 768-dim ECG embeddings + age + sex + 7 ICD comorbidities = 777 dims.
Model: XGBoost binary:logistic.
Evaluation: AUROC, AUPRC, c-index, Kaplan-Meier curves by predicted risk tertile.
"""

import argparse, json, os, pickle
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from lifelines import KaplanMeierFitter
from sklearn.metrics import roc_auc_score, average_precision_score
from sksurv.metrics import concordance_index_censored


def load_blob(npy_path):
    hp = npy_path.replace(".npy", "_header.pkl")
    if os.path.exists(hp):
        with open(hp, "rb") as f: h = pickle.load(f)
        a = np.fromfile(npy_path, dtype=np.dtype(h.get("dtype", "float32")))
        return a.reshape(h["shape"]).reshape(-1)
    return np.load(npy_path, allow_pickle=True)


def load_embeddings(emb_dir, split):
    per_split = os.path.join(emb_dir, f"embeddings_{split}.npy")
    if os.path.exists(per_split):
        return np.load(per_split)
    combined = os.path.join(emb_dir, "embeddings.npy")
    splits_file = os.path.join(emb_dir, "splits.npy")
    if os.path.exists(combined) and os.path.exists(splits_file):
        all_emb = np.load(combined)
        all_splits = np.load(splits_file, allow_pickle=True)
        return all_emb[all_splits == split]
    raise FileNotFoundError(f"No embeddings for {split} in {emb_dir}")


def load_tabular(tabular_dir, split):
    tab_path = os.path.join(tabular_dir, f"tabular_{split}.npy")
    if os.path.exists(tab_path):
        return np.load(tab_path).astype(np.float32)
    return None


def load_labels(label_dir, split):
    path = os.path.join(label_dir, f"{split}_labels", "y.npy")
    y = load_blob(path)
    if y.ndim == 2:
        return y[:, 1].astype(int), y[:, 0].astype(np.float32)  # event, time
    return y.astype(int), np.full(len(y), 365.0, dtype=np.float32)  # binary, time


def plot_km(y_times, y_events, risk_scores, out_path, title):
    """Kaplan-Meier curves with confidence intervals by risk tertile."""
    tertile = pd.qcut(risk_scores, 3, labels=["Low Risk", "Medium Risk", "High Risk"])

    fig, ax = plt.subplots(figsize=(9, 7))
    colors = ["#2E86AB", "#F18F01", "#C73E1D"]

    for i, label in enumerate(["Low Risk", "Medium Risk", "High Risk"]):
        mask = tertile == label
        kmf = KaplanMeierFitter()
        kmf.fit(y_times[mask], y_events[mask], label=label)
        kmf.plot_survival_function(ax=ax, color=colors[i], linewidth=2.5,
                                    ci_show=True, ci_alpha=0.15, ci_force_lines=False)

    ax.set_xlabel("Time (days)", fontsize=14, fontweight="bold")
    ax.set_ylabel("Survival Probability", fontsize=14, fontweight="bold")
    ax.set_title(title, fontsize=15, fontweight="bold")
    ax.set_ylim(0, 1.05); ax.legend(fontsize=12); ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(out_path, dpi=300, bbox_inches="tight"); plt.close()
    print(f"KM plot → {out_path}")


FEATURE_NAMES = (
    [f"emb_{i}" for i in range(768)] +
    ["age", "sex_male", "heart_failure", "ckd", "diabetes",
     "hypertension", "prior_mi", "afib", "stroke"]
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--emb_dir", required=True)
    parser.add_argument("--label_dir", required=True)
    parser.add_argument("--tabular_dir", default=None)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--dataset", default="mimic")
    args = parser.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    # Load per split
    data = {}
    for split in ["train", "val", "test"]:
        emb = load_embeddings(args.emb_dir, split)
        tab = load_tabular(args.tabular_dir, split) if args.tabular_dir else None
        e, t = load_labels(args.label_dir, split)

        if tab is not None:
            X = np.concatenate([emb, tab], axis=1).astype(np.float32)
        else:
            X = emb.astype(np.float32)

        data[split] = {"X": X, "e": e, "t": t}
        print(f"{split}: X={X.shape}  pos={e.sum()}  ({e.mean()*100:.1f}%)")

    # Train binary XGBoost
    dtrain = xgb.DMatrix(data["train"]["X"], label=data["train"]["e"])
    dval = xgb.DMatrix(data["val"]["X"], label=data["val"]["e"])

    params = {
        "objective": "binary:logistic", "eval_metric": "auc",
        "tree_method": "hist", "learning_rate": 0.02, "max_depth": 6,
        "min_child_weight": 10, "subsample": 0.8, "colsample_bytree": 0.8,
        "reg_lambda": 1.0, "reg_alpha": 0.1, "max_bin": 256, "random_state": 42,
    }

    model = xgb.train(params, dtrain, num_boost_round=5000,
                      evals=[(dtrain, "train"), (dval, "val")],
                      early_stopping_rounds=200, verbose_eval=100)
    model.save_model(str(out_dir / "xgb_binary_model.json"))

    # Predict on test
    dtest = xgb.DMatrix(data["test"]["X"])
    probs = model.predict(dtest)
    e_test, t_test = data["test"]["e"], data["test"]["t"]

    auroc = roc_auc_score(e_test, probs)
    auprc = average_precision_score(e_test, probs)
    c_idx = concordance_index_censored(e_test.astype(bool), t_test, probs)[0]
    print(f"\nTest AUROC: {auroc:.4f}  |  AUPRC: {auprc:.4f}  |  c-index: {c_idx:.4f}")
    # KM curves — XGBoost binary
    plot_km(t_test, e_test.astype(bool), probs,
            out_dir / "km_curves_test.png",
            f"{args.dataset.upper()} — XGBoost Binary: KM by Risk Tertile")

    # Feature importance — XGBoost (with real feature names)
    fig, ax = plt.subplots(figsize=(10, 8))
    importance = model.get_score(importance_type="gain")
    # Map f0, f1, ... to real names
    named_importance = {}
    for k, v in importance.items():
        idx = int(k.replace("f", ""))
        name = FEATURE_NAMES[idx] if idx < len(FEATURE_NAMES) else k
        # Aggregate embedding features into one bar for cleaner viz
        if name.startswith("emb_"):
            named_importance["ECG embeddings (768)"] = named_importance.get("ECG embeddings (768)", 0) + v
        else:
            named_importance[name] = v
    top = sorted(named_importance.items(), key=lambda x: x[1], reverse=True)[:15]
    names, scores = zip(*top)
    ax.barh(range(len(names)), scores, color="#2E86AB")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=10)
    ax.set_xlabel("Gain", fontweight="bold"); ax.invert_yaxis()
    ax.set_title(f"{args.dataset.upper()} — Feature Importance", fontweight="bold")
    plt.tight_layout(); plt.savefig(out_dir / "feature_importance.png", dpi=300, bbox_inches="tight"); plt.close()

    json.dump({"dataset": args.dataset, "n_features": int(data["test"]["X"].shape[1]),
               "xgb_binary": {"auroc": float(auroc), "auprc": float(auprc), "c_index": float(c_idx)},
               "n_test": int(len(probs)), "prevalence": float(e_test.mean())},
              open(out_dir / "results.json", "w"), indent=2)
    print(f"Results → {out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
