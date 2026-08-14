#!/usr/bin/env python3
"""Coxnet (Elastic-Net Cox) Survival Analysis with ECG Embeddings + Clinical Features.

Features: 768-dim ECG embeddings + age + sex + 7 ICD comorbidities = 777 dims.
Model: sksurv CoxnetSurvivalAnalysis (convex, trains in seconds/minutes).
Evaluation: c-index, Kaplan-Meier curves by predicted risk tertile.
"""

import argparse, json, os, pickle, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from sksurv.metrics import concordance_index_censored
from sksurv.linear_model import CoxnetSurvivalAnalysis


# ---- Data loading (shared with train_xgb_survival.py) ----

def load_blob(npy_path):
    hp = npy_path.replace(".npy", "_header.pkl")
    if os.path.exists(hp):
        with open(hp, "rb") as f:
            h = pickle.load(f)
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
    return y.astype(int), np.full(len(y), 365.0, dtype=np.float32)


# ---- Plotting ----

def plot_km(y_times, y_events, risk_scores, out_path, title):
    """Kaplan-Meier curves with prominent 95% CI shading; CI numbers in console."""
    from lifelines.statistics import multivariate_logrank_test

    tertile = pd.qcut(risk_scores, 3, labels=["Low Risk", "Medium Risk", "High Risk"])

    fig, ax = plt.subplots(figsize=(11, 7))
    colors = {"Low Risk": "#2E86AB", "Medium Risk": "#F18F01", "High Risk": "#C73E1D"}

    for label in ["Low Risk", "Medium Risk", "High Risk"]:
        mask = tertile == label
        kmf = KaplanMeierFitter()
        kmf.fit(y_times[mask], y_events[mask],
                label=f"{label} (n={mask.sum():,})")

        ci = kmf.confidence_interval_
        t_vals = kmf.survival_function_.index.values.astype(float)
        surv_vals = np.nan_to_num(kmf.survival_function_.values.ravel(), nan=1.0)
        lo_vals = np.nan_to_num(ci.iloc[:, 0].values, nan=1.0)
        hi_vals = np.nan_to_num(ci.iloc[:, 1].values, nan=1.0)

        # Manual step edges: duplicate each point for stair-step fill
        t_step = np.concatenate([[0], np.repeat(t_vals, 2)])
        lo_step = np.concatenate([[1.0], np.repeat(lo_vals, 2)])
        hi_step = np.concatenate([[1.0], np.repeat(hi_vals, 2)])
        sv_step = np.concatenate([[1.0], np.repeat(surv_vals, 2)])

        ax.fill_between(t_step, lo_step, hi_step,
                        color=colors[label], alpha=0.3, linewidth=0, zorder=2)
        ax.plot(t_step, sv_step, color=colors[label], linewidth=2.8, zorder=4,
                label=f"{label} (n={mask.sum():,})")

    try:
        lr = multivariate_logrank_test(y_times, tertile, y_events)
        ax.text(0.98, 0.06, f"Log-rank p = {lr.p_value:.2e}",
                transform=ax.transAxes, ha="right", fontsize=12, zorder=10,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85))
    except Exception:
        pass

    ax.set_xlabel("Time (days)", fontsize=14, fontweight="bold")
    ax.set_ylabel("Survival Probability", fontsize=14, fontweight="bold")
    ax.set_title(title, fontsize=15, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=11, framealpha=0.9)
    ax.grid(True, alpha=0.2, zorder=0)
    plt.tight_layout(); plt.savefig(out_path, dpi=300, bbox_inches="tight"); plt.close()
    print(f"KM plot → {out_path}")


# ---- Main ----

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

    # Prepare structured array for sksurv
    X_tr = np.nan_to_num(data["train"]["X"], nan=0.0)
    X_val = np.nan_to_num(data["val"]["X"], nan=0.0)
    X_te = np.nan_to_num(data["test"]["X"], nan=0.0)

    y_train = np.array([(bool(e), t) for e, t in zip(data["train"]["e"], data["train"]["t"])],
                        dtype=[("event", bool), ("time", float)])
    y_val   = np.array([(bool(e), t) for e, t in zip(data["val"]["e"], data["val"]["t"])],
                        dtype=[("event", bool), ("time", float)])

    e_test, t_test = data["test"]["e"], data["test"]["t"]

    # ---- Coxnet: grid over l1_ratio and alpha ----
    print("\n=== Training CoxnetSurvivalAnalysis (elastic-net Cox) ===")
    best_c = 0.0
    best_model = None

    for l1r in [0.01, 0.25, 0.5, 0.75, 1.0]:
        for alpha in [1e-3, 1e-2, 1e-1, 0.5, 1.0]:
            model = CoxnetSurvivalAnalysis(
                l1_ratio=l1r, alphas=[alpha], max_iter=2000,
                normalize=True, tol=1e-5
            )
            model.fit(X_tr, y_train)
            risk = model.predict(X_val)
            c_val = concordance_index_censored(
                y_val["event"], y_val["time"], risk
            )[0]
            print(f"  l1_ratio={l1r:.2f}  alpha={alpha:.0e}  val c-index={c_val:.4f}")
            if c_val > best_c:
                best_c = c_val
                best_model = model

    print(f"\nBest val c-index: {best_c:.4f}")

    # Evaluate on test
    risk_test = best_model.predict(X_te)
    c_test = concordance_index_censored(e_test.astype(bool), t_test, risk_test)[0]
    print(f"Test c-index: {c_test:.4f}")

    # KM curves
    plot_km(t_test, e_test.astype(bool), risk_test,
            out_dir / "km_coxnet_test.png",
            f"{args.dataset.upper()} — Coxnet (Elastic-Net Cox): KM by Risk Tertile")

    # ---- Feature importance: top coefficients with real names ----
    FEATURE_NAMES = (
        [f"emb_{i}" for i in range(768)] +
        ["age", "sex_male", "heart_failure", "ckd", "diabetes",
         "hypertension", "prior_mi", "afib", "stroke"]
    )

    coef = np.abs(best_model.coef_).ravel()  # ensure 1D
    top_idx = np.argsort(coef)[::-1][:20]

    # Build named importance, aggregating embeddings into one bar
    named_imp = {}
    for idx in top_idx:
        idx = int(idx)
        name = FEATURE_NAMES[idx] if idx < len(FEATURE_NAMES) else f"f{idx}"
        if name.startswith("emb_"):
            name = "ECG embeddings (768)"
        named_imp[name] = named_imp.get(name, 0) + coef[idx]

    top_items = sorted(named_imp.items(), key=lambda x: x[1], reverse=True)[:15]
    names, scores = zip(*top_items)

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(range(len(names)), scores, color="#2E86AB")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=10)
    ax.set_xlabel("|Coefficient| (sum of absolute weights)", fontweight="bold")
    ax.set_title(f"{args.dataset.upper()} — Coxnet Feature Importance", fontweight="bold")
    ax.invert_yaxis()
    plt.tight_layout(); plt.savefig(out_dir / "coxnet_coefficients.png", dpi=300, bbox_inches="tight"); plt.close()
    print(f"Feature importance → {out_dir / 'coxnet_coefficients.png'}")

    # Save
    json.dump({
        "dataset": args.dataset,
        "n_features": int(X_te.shape[1]),
        "coxnet": {
            "val_c_index": float(best_c),
            "test_c_index": float(c_test),
            "l1_ratio": float(best_model.l1_ratio_),
            "alpha": float(best_model.alphas_[0]),
        },
        "n_test": int(len(risk_test)),
        "prevalence": float(e_test.mean()),
    }, open(out_dir / "results_coxnet.json", "w"), indent=2)
    print(f"Results → {out_dir / 'results_coxnet.json'}")
    print("Done.")


if __name__ == "__main__":
    main()
