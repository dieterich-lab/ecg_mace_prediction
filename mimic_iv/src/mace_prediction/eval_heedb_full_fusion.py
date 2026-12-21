#!/usr/bin/env python3
"""Evaluate the HEEDB full-cohort fusion model and emit the arrays the survival
and reporting stages consume.

Arms
----
fusion      784-feature LightGBM head trained on the full-cohort train split
ecg_only    the fine-tuned encoder's own classifier logit (same forward pass that
            produced the embeddings, so no second GPU sweep is needed)

Calibration
-----------
The head is fitted with `scale_pos_weight`, so its raw scores are not
probabilities. A Platt map (logistic on the logit) is fitted on the VAL split and
applied to TEST, mirroring what `make_fusion_val_preds.py` does for the 945 k
arm. Raw and calibrated metrics are both reported.

Outputs (few files, all small)
------------------------------
    outputs/heedb_full_eval/preds_test.npz     y, prob_fusion, prob_ecg_only
    outputs/heedb_full_eval/results_df.pkl     DataFrame for survival_analysis.py
    outputs/heedb_full_eval/metrics.json       everything reported in the paper
"""

from __future__ import annotations

import os

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             roc_auc_score, roc_curve)

ROOT = Path(os.environ.get("MACE_ROOT", "/prj/acribis/ecg_mace_prediction"))  # MACE_ROOT: shadow tree (final_v2)
EMB_DIR = ROOT / "heedb_v5/data/embeddings_v5_full12"
TAB_DIR = ROOT / "heedb_v5/outputs/tab_full_splits"
FUSION_DIR = ROOT / "heedb_v5/outputs/fusion_v5_full12_784"
META_DIR = ROOT / "heedb_v5/data/heedb_fairseq_full"
CHUNK = 500_000


def log(msg: str = "") -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def platt_fit(score: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit p = sigmoid(a*logit + b) by Newton steps on the log-loss."""
    z = np.log(np.clip(score, 1e-6, 1 - 1e-6) / (1 - np.clip(score, 1e-6, 1 - 1e-6)))
    a, b = 1.0, 0.0
    for _ in range(100):
        p = 1.0 / (1.0 + np.exp(-(a * z + b)))
        w = p * (1 - p) + 1e-12
        g_a = float(((p - y) * z).sum())
        g_b = float((p - y).sum())
        h_aa = float((w * z * z).sum()) + 1e-9
        h_ab = float((w * z).sum())
        h_bb = float(w.sum()) + 1e-9
        det = h_aa * h_bb - h_ab * h_ab
        da = (h_bb * g_a - h_ab * g_b) / det
        db = (h_aa * g_b - h_ab * g_a) / det
        a -= da
        b -= db
        if max(abs(da), abs(db)) < 1e-10:
            break
    return a, b


def platt_apply(score: np.ndarray, a: float, b: float) -> np.ndarray:
    z = np.log(np.clip(score, 1e-6, 1 - 1e-6) / (1 - np.clip(score, 1e-6, 1 - 1e-6)))
    return 1.0 / (1.0 + np.exp(-(a * z + b)))


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    fpr, tpr, _ = roc_curve(y, p)
    return {
        "n": int(len(y)),
        "events": int(y.sum()),
        "prevalence_pct": round(float(y.mean() * 100), 3),
        "auroc": round(float(roc_auc_score(y, p)), 4),
        "auprc": round(float(average_precision_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "mean_predicted_pct": round(float(p.mean() * 100), 3),
        "observed_pct": round(float(y.mean() * 100), 3),
        "oe_ratio": round(float(p.mean() / max(y.mean(), 1e-9)), 3),
        "youden_sens": round(float(tpr[np.argmax(tpr - fpr)]), 4),
        "youden_spec": round(float(1 - fpr[np.argmax(tpr - fpr)]), 4),
    }


def calib_slope_intercept(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Logistic recalibration of the predicted logit (slope 1, intercept 0 = perfect)."""
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    a, b = platt_fit(1.0 / (1.0 + np.exp(-z)), y)
    return round(float(a), 4), round(float(b), 4)


def load_split(split: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (embeddings mmap, logits) for a split."""
    emb = np.load(EMB_DIR / f"embeddings_{split}.npy", mmap_mode="r")
    lg = np.load(EMB_DIR / f"logits_{split}.npy")
    return emb, lg


def predict_head(model, split: str) -> np.ndarray:
    emb = np.load(EMB_DIR / f"embeddings_{split}.npy", mmap_mode="r")
    tab = np.load(TAB_DIR / f"tabular_{split}.npy", mmap_mode="r")
    n = len(emb)
    out = np.empty(n, dtype=np.float32)
    for s in range(0, n, CHUNK):
        e = min(s + CHUNK, n)
        X = np.concatenate([np.asarray(emb[s:e], dtype=np.float32),
                            np.asarray(tab[s:e], dtype=np.float32)], axis=1)
        out[s:e] = model.predict_proba(X)[:, 1].astype(np.float32)
        log(f"    {split}: {e:,}/{n:,} scored")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=Path, default=ROOT / "outputs/heedb_full12_eval")
    ap.add_argument("--n_boot", type=int, default=200)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    model = joblib.load(FUSION_DIR / "lgbm_fusion.pkl")
    log(f"fusion head: {model.n_features_in_} features")

    y = {s: np.load(EMB_DIR / f"labels_{s}.npy").astype(np.int8)
         for s in ("train", "val", "test")}

    # ---- score val (calibration) and test (reporting) -----------------------
    p_val = predict_head(model, "val")
    p_test = predict_head(model, "test")

    a, b = platt_fit(p_val, y["val"].astype(np.int8))
    p_test_cal = platt_apply(p_test, a, b)
    p_val_cal = platt_apply(p_val, a, b)
    log(f"Platt map fitted on val: a={a:.4f} b={b:.4f}")

    _, logit_test = load_split("test")
    prob_ecg = 1.0 / (1.0 + np.exp(-logit_test.astype(np.float64)))

    res = {
        "cohort": "HEEDB-MGH (full cohort)",
        "population": {
            "train_ecgs": int(len(y["train"])),
            "val_ecgs": int(len(y["val"])),
            "test_ecgs": int(len(y["test"])),
        },
        "fusion_raw": metrics(y["test"].astype(int), p_test.astype(np.float64)),
        "fusion_calibrated": metrics(y["test"].astype(int), p_test_cal),
        "ecg_only": metrics(y["test"].astype(int), prob_ecg),
        "platt": {"a": round(float(a), 5), "b": round(float(b), 5),
                  "fitted_on": "val split"},
        "calibration_in_the_large": {},
    }
    slope, icept = calib_slope_intercept(y["test"].astype(int), p_test_cal)
    res["calibration_in_the_large"] = {"slope": slope, "intercept": icept,
                                       "target": {"slope": 1.0, "intercept": 0.0}}
    res["delta_auroc_calibrated_minus_ecg"] = round(
        res["fusion_calibrated"]["auroc"] - res["ecg_only"]["auroc"], 4)

    # ---- bootstrap the AUROC delta (ECG-level) ------------------------------
    if args.n_boot > 0:
        rng = np.random.default_rng(42)
        n = len(p_test)
        yy = y["test"].astype(int)
        d = np.empty(args.n_boot)
        for i in range(args.n_boot):
            idx = rng.integers(0, n, n)
            ye = yy[idx]
            if ye.min() == ye.max():
                d[i] = np.nan
                continue
            d[i] = (roc_auc_score(ye, p_test_cal[idx].astype(np.float64))
                    - roc_auc_score(ye, prob_ecg[idx]))
        d = d[np.isfinite(d)]
        res["delta_auroc_ci95"] = [round(float(np.percentile(d, 2.5)), 4),
                                   round(float(np.percentile(d, 97.5)), 4)]
        res["delta_auroc_boot_n"] = int(len(d))
        res["delta_auroc_note"] = "ECG-level bootstrap; clustering at patient level would widen the CI"
        log(f"  delta AUROC {res['delta_auroc_calibrated_minus_ecg']:+.4f} "
            f"CI {res['delta_auroc_ci95']}")

    # ---- per-patient ids for clustered survival bootstrap -------------------
    m = pd.read_csv(META_DIR / "test_metadata.csv",
                    usecols=["BDSPPatientID", "ECGAcquisitionTime"])
    assert len(m) == len(p_test), f"metadata rows {len(m)} != preds {len(p_test)}"

    np.savez_compressed(args.out_dir / "preds_test.npz",
                        y=y["test"], prob_fusion=p_test_cal.astype(np.float32),
                        prob_fusion_raw=p_test.astype(np.float32),
                        prob_ecg_only=prob_ecg.astype(np.float32))
    df = pd.DataFrame({
        "y_true": y["test"].astype(int),
        "prob_fusion": p_test_cal.astype(np.float32),
        "prob_ecg_only": prob_ecg.astype(np.float32),
        "subject_id": m["BDSPPatientID"].to_numpy(),
        "ecg_time": m["ECGAcquisitionTime"].to_numpy(),
    })

    # derived time-to-event, so survival_analysis.py can read this frame with no
    # special-casing (it consumes `time_to_event` / `event`).
    tte_path = ROOT / "heedb_v5/data/tte_full/tte_test.npy"
    if tte_path.exists():
        tte = np.load(tte_path)
        assert len(tte) == len(df), f"tte rows {len(tte)} != preds {len(df)}"
        df["time_to_event"] = tte[:, 0].astype(np.float32)
        df["event"] = tte[:, 1].astype(np.int32)
        agree = float((((tte[:, 0] <= 365.0) & (tte[:, 1] == 1)).astype(int)
                       == df["y_true"].to_numpy()).mean())
        log(f"  TTE merged; event-vs-label agreement {agree:.6f}")
        res["tte_label_agreement"] = round(agree, 6)
    else:
        log(f"  WARNING: {tte_path} missing -- survival stage will not run")

    with open(args.out_dir / "results_df.pkl", "wb") as f:
        pickle.dump({"HEEDB_full": df}, f)
    (args.out_dir / "metrics.json").write_text(json.dumps(res, indent=1))

    log("=" * 66)
    log(f"{'arm':<20} {'AUROC':>7} {'AUPRC':>7} {'Brier':>7} {'O:E':>6}")
    for k in ("ecg_only", "fusion_raw", "fusion_calibrated"):
        r = res[k]
        log(f"{k:<20} {r['auroc']:>7.4f} {r['auprc']:>7.4f} {r['brier']:>7.4f} {r['oe_ratio']:>6.2f}")
    log(f"delta (fusion_cal - ecg_only) = {res['delta_auroc_calibrated_minus_ecg']:+.4f} "
        f"[{res['delta_auroc_ci95'][0]:+.4f}, {res['delta_auroc_ci95'][1]:+.4f}]")
    log(f"wrote {args.out_dir}")


if __name__ == "__main__":
    sys.exit(main())
