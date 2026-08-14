#!/usr/bin/env python3
"""PCA + Coxnet Survival Analysis.

1. Standardize 777-dim fusion features (768 ECG + 9 clinical).
2. Fit PCA on training set; transform all splits.
3. Grid-search Coxnet over n_components, l1_ratio, alpha.
4. Evaluate best model on test set; plot KM curves, variance explained,
   and PCA loading-based feature importance.
"""

import argparse, json, os, pickle, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sksurv.metrics import concordance_index_censored
from sksurv.linear_model import CoxnetSurvivalAnalysis


# ---- Data loading ----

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
    # Try per-split labels first
    per_split = os.path.join(label_dir, f"{split}_labels", "y.npy")
    if os.path.exists(per_split):
        y = load_blob(per_split)
        if y.ndim == 2:
            return y[:, 1].astype(int), y[:, 0].astype(np.float32)
        return y.astype(int), np.full(len(y), 365.0, dtype=np.float32)
    # Combined labels with splits
    labels_path = os.path.join(label_dir, "labels.npy")
    splits_path = os.path.join(label_dir, "splits.npy")
    if os.path.exists(labels_path) and os.path.exists(splits_path):
        all_labels = np.load(labels_path, allow_pickle=True)
        all_splits = np.load(splits_path, allow_pickle=True)
        mask = all_splits == split
        y = all_labels[mask]
        if y.ndim == 2:
            return y[:, 1].astype(int), y[:, 0].astype(np.float32)
        return y.astype(int), np.full(len(y), 365.0, dtype=np.float32)
    raise FileNotFoundError(f"No labels for {split} in {label_dir}")


# ---- Plotting ----

def plot_km(y_times, y_events, risk_scores, out_path, title):
    """Kaplan-Meier curves with prominent 95% CI shading; CI numbers in console."""
    from lifelines.statistics import multivariate_logrank_test

    tertile = pd.qcut(risk_scores, 3, labels=["Low Risk", "Medium Risk", "High Risk"])

    fig, ax = plt.subplots(figsize=(11, 7))
    colors = {"Low Risk": "#2E86AB", "Medium Risk": "#F18F01", "High Risk": "#C73E1D"}
    ci_table = {}

    for label in ["Low Risk", "Medium Risk", "High Risk"]:
        mask = tertile == label
        kmf = KaplanMeierFitter()
        kmf.fit(y_times[mask], y_events[mask],
                label=f"{label} (n={mask.sum():,})")

        # Lifelines' own CI rendering — proven to work
        kmf.plot_survival_function(
            ax=ax, color=colors[label], linewidth=2.8,
            ci_show=True, ci_alpha=0.35, ci_legend=False
        )

        ci = kmf.confidence_interval_
        t_vals = kmf.survival_function_.index.values.astype(float)
        surv_vals = np.nan_to_num(kmf.survival_function_.values.ravel(), nan=1.0)
        lo_vals = np.nan_to_num(ci.iloc[:, 0].values, nan=1.0)
        hi_vals = np.nan_to_num(ci.iloc[:, 1].values, nan=1.0)

        # Interpolate CI at key days
        for t_day in [90, 180, 365]:
            try:
                if t_day <= t_vals[-1]:
                    surv = float(np.interp(t_day, t_vals, surv_vals))
                    lo = float(np.interp(t_day, t_vals, lo_vals))
                    hi = float(np.interp(t_day, t_vals, hi_vals))
                    ci_table[(label, t_day)] = (surv, lo, hi)
                else:
                    ci_table[(label, t_day)] = None
            except Exception:
                ci_table[(label, t_day)] = None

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

    # Print CI table to console and save as CSV
    csv_path = str(out_path).replace(".png", "_ci_table.csv")
    rows = []
    print(f"\n  Survival % [95% CI] @ Day 90 / 180 / 365:")
    header = f"{'':>12s}  {'Day 90':>18s}  {'Day 180':>18s}  {'Day 365':>18s}"
    print(header)
    print("-" * len(header))
    for label in ["Low Risk", "Medium Risk", "High Risk"]:
        parts = [f"{label:>12s}"]
        csv_row = {"Risk Group": label}
        for t_day in [90, 180, 365]:
            entry = ci_table.get((label, t_day))
            if entry is not None:
                surv, lo, hi = entry
                parts.append(f"  {surv*100:5.1f}% [{lo*100:5.1f}–{hi*100:5.1f}%]")
                csv_row[f"Surv_Day{t_day}_pct"] = round(surv * 100, 2)
                csv_row[f"CI_lower_Day{t_day}_pct"] = round(lo * 100, 2)
                csv_row[f"CI_upper_Day{t_day}_pct"] = round(hi * 100, 2)
            else:
                parts.append("       —")
        print("".join(parts))
        rows.append(csv_row)
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"CI table → {csv_path}")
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

    FEATURE_NAMES = (
        [f"emb_{i}" for i in range(768)] +
        ["age", "sex_male", "heart_failure", "ckd", "diabetes",
         "hypertension", "prior_mi", "afib", "stroke"]
    )

    # ---- Load data ----
    data = {}
    for split in ["train", "val", "test"]:
        emb = load_embeddings(args.emb_dir, split)
        tab = load_tabular(args.tabular_dir, split) if args.tabular_dir else None
        e, t = load_labels(args.label_dir, split)

        if tab is not None:
            X = np.concatenate([emb, tab], axis=1).astype(np.float64)
        else:
            X = emb.astype(np.float64)

        X = np.nan_to_num(X, nan=0.0)
        data[split] = {"X": X, "e": e, "t": t}
        print(f"{split}: X={X.shape}  pos={e.sum()}  ({e.mean()*100:.1f}%)")

    # ---- Standardize ----
    scaler = StandardScaler()
    X_tr_raw = scaler.fit_transform(data["train"]["X"])
    X_val_raw = scaler.transform(data["val"]["X"])
    X_te_raw = scaler.transform(data["test"]["X"])

    # ---- PCA on train ----
    print("\n=== Fitting PCA on training data ===")
    pca_full = PCA().fit(X_tr_raw)

    # Variance explained plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    cumsum = np.cumsum(pca_full.explained_variance_ratio_)
    ax1.plot(cumsum, color="#2E86AB", linewidth=2)
    thresholds = {0.5: "50%", 0.7: "70%", 0.8: "80%", 0.9: "90%", 0.95: "95%"}
    for thresh, label in thresholds.items():
        k = np.searchsorted(cumsum, thresh)
        if k < len(cumsum):
            ax1.axvline(k, color="gray", linestyle="--", alpha=0.5)
            ax1.text(k + 5, thresh - 0.03, f"{k} PCs\n{label}", fontsize=8)
    ax1.set_xlabel("Number of Components", fontweight="bold")
    ax1.set_ylabel("Cumulative Explained Variance", fontweight="bold")
    ax1.set_title(f"{args.dataset.upper()} — PCA Variance Explained", fontweight="bold")
    ax1.grid(True, alpha=0.25)

    ax2.bar(range(1, 31), pca_full.explained_variance_ratio_[:30], color="#2E86AB")
    ax2.set_xlabel("Principal Component", fontweight="bold")
    ax2.set_ylabel("Explained Variance Ratio", fontweight="bold")
    ax2.set_title("Top 30 PCs — Individual Variance", fontweight="bold")
    ax2.grid(True, alpha=0.25)
    plt.tight_layout(); plt.savefig(out_dir / "pca_variance.png", dpi=300, bbox_inches="tight"); plt.close()
    print(f"PCA variance plot → {out_dir / 'pca_variance.png'}")

    # Report how many PCs needed
    for thresh, label in thresholds.items():
        k = np.searchsorted(cumsum, thresh)
        print(f"  {label} variance: {k} components")

    # ---- PCA + Coxnet grid search ----
    PC_LIST = [16, 32, 64, 128, 256]
    L1_RATIOS = [0.01, 0.1, 0.5]          # >0.5 all zero → c-index 0.5, skip
    ALPHAS = [1e-3, 1e-2, 1e-1]

    y_train = np.array([(bool(e), t) for e, t in zip(data["train"]["e"], data["train"]["t"])],
                        dtype=[("event", bool), ("time", float)])
    y_val   = np.array([(bool(e), t) for e, t in zip(data["val"]["e"], data["val"]["t"])],
                        dtype=[("event", bool), ("time", float)])

    e_test, t_test = data["test"]["e"], data["test"]["t"]

    print("\n=== PCA + Coxnet Grid Search ===")
    best_c = 0.0
    best_config = None
    best_model = None
    results = []

    for n_pc in PC_LIST:
        pca = PCA(n_components=n_pc)
        X_tr = pca.fit_transform(X_tr_raw)
        X_val = pca.transform(X_val_raw)

        for l1r in L1_RATIOS:
            for alpha in ALPHAS:
                model = CoxnetSurvivalAnalysis(
                    l1_ratio=l1r, alphas=[alpha], max_iter=2000,
                    normalize=False, tol=1e-5
                )
                try:
                    model.fit(X_tr, y_train)
                    risk = model.predict(X_val)
                    c_val = concordance_index_censored(y_val["event"], y_val["time"], risk)[0]
                except (ArithmeticError, ValueError) as e:
                    print(f"  PC={n_pc:3d}  l1r={l1r:.2f}  α={alpha:.0e}  SKIP ({e})")
                    results.append({"n_pc": n_pc, "l1_ratio": l1r, "alpha": alpha, "val_c_index": 0.0})
                    continue
                results.append({
                    "n_pc": n_pc, "l1_ratio": l1r, "alpha": alpha, "val_c_index": c_val
                })
                marker = " ***" if c_val > best_c else ""
                print(f"  PC={n_pc:3d}  l1r={l1r:.2f}  α={alpha:.0e}  val c-idx={c_val:.4f}{marker}")
                sys.stdout.flush()
                if c_val > best_c:
                    best_c = c_val
                    best_config = {"n_pc": n_pc, "l1_ratio": l1r, "alpha": alpha}
                    best_model = model
                    # Save the PCA for this best config
                    best_pca = pca

    # ---- Re-fit best on train+val, evaluate on test ----
    print(f"\nBest config: PC={best_config['n_pc']}, l1r={best_config['l1_ratio']:.2f}, "
          f"α={best_config['alpha']:.0e}, val c-idx={best_c:.4f}")

    # Transform test with best PCA
    best_pca_final = PCA(n_components=best_config["n_pc"])
    X_tr_final = best_pca_final.fit_transform(X_tr_raw)  # re-fit on train only
    X_te_final = best_pca_final.transform(X_te_raw)

    final_model = CoxnetSurvivalAnalysis(
        l1_ratio=best_config["l1_ratio"], alphas=[best_config["alpha"]],
        max_iter=2000, normalize=False, tol=1e-5
    )
    final_model.fit(X_tr_final, y_train)
    risk_test = final_model.predict(X_te_final)
    c_test = concordance_index_censored(e_test.astype(bool), t_test, risk_test)[0]
    print(f"Test c-index: {c_test:.4f}")

    # ---- Save predictions for fast re-plotting ----
    plot_data_path = out_dir / "plot_data.npz"
    np.savez_compressed(
        plot_data_path,
        t_test=t_test, e_test=e_test.astype(bool), risk_test=risk_test,
        best_pc=best_config["n_pc"], dataset=args.dataset,
    )
    print(f"Prediction data saved → {plot_data_path}")

    # ---- KM curves ----
    plot_km(t_test, e_test.astype(bool), risk_test,
            out_dir / "km_coxnet_pca_test.png",
            f"{args.dataset.upper()} — PCA+Coxnet (PC={best_config['n_pc']}): KM by Risk Tertile")

    # ---- Feature importance via PCA loadings ----
    # Top PCs' loadings mapped back to original feature names
    loadings = np.abs(best_pca_final.components_)  # (n_pc, 777)
    # Weight each PC by its Coxnet coefficient magnitude
    coef = np.abs(final_model.coef_).ravel()
    weighted_loadings = loadings * coef[:, np.newaxis]  # broadcasting: (n_pc, 777) * (n_pc, 1)
    feature_importance = weighted_loadings.sum(axis=0)  # sum over PCs → (777,)

    # Aggregate embeddings into one bar
    named_imp = {}
    for idx in range(len(feature_importance)):
        name = FEATURE_NAMES[idx] if idx < len(FEATURE_NAMES) else f"f{idx}"
        if name.startswith("emb_"):
            name = "ECG embeddings (768)"
        named_imp[name] = named_imp.get(name, 0) + feature_importance[idx]

    top_items = sorted(named_imp.items(), key=lambda x: x[1], reverse=True)[:15]
    names, scores = zip(*top_items)

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(range(len(names)), scores, color="#2E86AB")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=10)
    ax.set_xlabel("Weighted |Loading| × |Coefficient|", fontweight="bold")
    ax.set_title(f"{args.dataset.upper()} — PCA+Coxnet Feature Importance", fontweight="bold")
    ax.invert_yaxis()
    plt.tight_layout(); plt.savefig(out_dir / "coxnet_pca_importance.png", dpi=300, bbox_inches="tight"); plt.close()
    print(f"Feature importance → {out_dir / 'coxnet_pca_importance.png'}")

    # ---- Save results ----
    json.dump({
        "dataset": args.dataset,
        "n_features_original": int(data["test"]["X"].shape[1]),
        "best_config": best_config,
        "val_c_index": float(best_c),
        "test_c_index": float(c_test),
        "pca_variance_explained": float(
            np.cumsum(pca_full.explained_variance_ratio_)[best_config["n_pc"] - 1]
        ),
        "n_test": int(len(risk_test)),
        "prevalence": float(e_test.mean()),
        "grid_results": results,
    }, open(out_dir / "results_coxnet_pca.json", "w"), indent=2)
    print(f"Results → {out_dir / 'results_coxnet_pca.json'}")
    print("Done.")


if __name__ == "__main__":
    main()
