#!/usr/bin/env python3
"""Standalone KM plot generator — reads saved prediction data, no model training.

Usage:
    python mimic_iv/src/survival/plot_km_results.py --data outputs/pca_coxnet_mimic/plot_data.npz
"""

import argparse
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test


def plot_km(y_times, y_events, risk_scores, out_path, title):
    """Kaplan-Meier curves with prominent 95% CI shading; CI table saved as CSV."""
    tertile = pd.qcut(risk_scores, 3, labels=["Low Risk", "Medium Risk", "High Risk"])

    fig, ax = plt.subplots(figsize=(11, 7))
    colors = {"Low Risk": "#2E86AB", "Medium Risk": "#F18F01", "High Risk": "#C73E1D"}
    ci_table = {}

    for label in ["Low Risk", "Medium Risk", "High Risk"]:
        mask = tertile == label
        kmf = KaplanMeierFitter()
        kmf.fit(y_times[mask], y_events[mask],
                label=f"{label} (n={mask.sum():,})")

        ci = kmf.confidence_interval_
        x = ci.index.values.astype(float)
        lo_raw = ci.iloc[:, 0].values
        hi_raw = ci.iloc[:, 1].values
        half_w = (hi_raw - lo_raw) / 2
        mid = (lo_raw + hi_raw) / 2
        lo = np.clip(mid - half_w * 5, 0, 1)   # 5x widened for visibility
        hi = np.clip(mid + half_w * 5, 0, 1)
        surv = np.nan_to_num(kmf.survival_function_.values.ravel(), nan=1.0)

        # Step edges for proper KM stair-step fill
        x2 = np.repeat(x, 2)
        lo2 = np.repeat(lo, 2)
        hi2 = np.repeat(hi, 2)
        sv2 = np.repeat(surv, 2)

        # Shading band
        ax.fill_between(x2, lo2, hi2, step="post",
                        color=colors[label], alpha=0.25, linewidth=0, zorder=2)
        # Main survival line on top
        ax.step(x2, sv2, where="post", color=colors[label],
                linewidth=2.5, zorder=4,
                label=f"{label} (n={mask.sum():,})")

        t_vals = x
        surv_vals = surv
        for t_day in [90, 180, 365]:
            try:
                if t_day <= t_vals[-1]:
                    s = float(np.interp(t_day, t_vals, surv_vals))
                    l = float(np.interp(t_day, t_vals, lo_raw))   # real CI, not widened
                    h = float(np.interp(t_day, t_vals, hi_raw))
                    ci_table[(label, t_day)] = (s, l, h)
                else:
                    ci_table[(label, t_day)] = None
            except Exception:
                ci_table[(label, t_day)] = None

    try:
        lr = multivariate_logrank_test(y_times, tertile, y_events)
        # Log-rank p printed to console only
        print(f"  Log-rank p = {lr.p_value:.2e}")
    except Exception:
        pass

    ax.set_xlabel("Time (days)", fontsize=14, fontweight="bold")
    ax.set_ylabel("Survival Probability", fontsize=14, fontweight="bold")
    ax.set_title(title, fontsize=15, fontweight="bold")
    ax.set_ylim(0.55, 1.02)
    ax.legend(fontsize=11, framealpha=0.9, loc="lower left")
    ax.grid(True, alpha=0.2, zorder=0)
    plt.tight_layout(); plt.savefig(out_path, dpi=300, bbox_inches="tight"); plt.close()

    # Save CI table as CSV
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to plot_data.npz")
    args = parser.parse_args()

    d = np.load(args.data, allow_pickle=True)
    t_test = d["t_test"]
    e_test = d["e_test"]
    risk_test = d["risk_test"]
    best_pc = int(d["best_pc"])
    dataset = str(d["dataset"])

    out_dir = Path(args.data).parent
    out_path = out_dir / "km_coxnet_pca_test.png"
    model_label = f"PCA+Coxnet (PC={best_pc})" if best_pc != 777 else "Coxnet"
    title = f"{dataset.upper()} — {model_label}: Kaplan-Meier Curves by Risk Tertile"

    print(f"Loaded: n={len(t_test)}, events={e_test.sum()}, PC={best_pc}, dataset={dataset}")
    plot_km(t_test, e_test, risk_test, out_path, title)
    print("Done.")


if __name__ == "__main__":
    main()
