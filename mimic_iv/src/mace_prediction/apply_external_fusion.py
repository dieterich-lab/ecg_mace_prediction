#!/usr/bin/env python3
"""apply_external_fusion.py — external clinical fusion (777 / 784) vs ECG-only.

Applies a saved MIMIC-GPU4 fusion model to an external cohort: GPU4 embeddings +
clinical features, and compares AUROC/AUPRC against the ECG-only eval logits.

The tabular width is derived from the model, so ONE script serves both arms:
  784 = 768 emb + age + sex + 14 ICD   (outputs/eval6_mimic/fusion_model_mimic.pkl)
  777 = 768 emb + age + sex +  7 ICD   (outputs/eval6_mimic/fusion_model_mimic_777.pkl)
The 7-flag set is a strict prefix of the 14-flag list.

NO lab values are used for any external cohort (missingness too high / not
comparable across cohorts). Flags a cohort cannot provide are passed as NaN so
that LightGBM treats them as missing rather than as "absent".

Assumes embeddings, features, and eval targets are all aligned in the same
manifest/metadata row order (verified for the prepared external cohorts).
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path("/prj/acribis/ecg_mace_prediction")
FLAG_COLS = [
    "heart_failure", "ckd", "diabetes", "hypertension", "prior_mi", "afib", "stroke",
    "hyperlipidemia", "pad", "valvular_heart_disease", "congenital_heart_disease",
    "abdominal_aortic_aneurysm", "coronary_artery_disease", "cancer",
]
TAB_COLS = ["anchor_age", "sex"] + FLAG_COLS


def _load_blob(d: Path, name: str) -> np.ndarray:
    hp = d / f"{name}_header.pkl"
    with open(hp, "rb") as f:
        h = pickle.load(f)
    return np.fromfile(d / f"{name}.npy", dtype=h["dtype"]).reshape(h["shape"]).reshape(-1)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True, choices=["dzhk", "heidelberg", "emory"])
    ap.add_argument("--emb_dir", type=Path, required=True)
    ap.add_argument("--feat_csv", type=Path, required=True)
    ap.add_argument("--eval_dir", type=Path, required=True)
    ap.add_argument("--fusion_pkl", type=Path, default=ROOT / "outputs/eval6_mimic/fusion_model_mimic.pkl")
    ap.add_argument("--out_dir", type=Path, default=None)
    ap.add_argument(
        "--model_sex_encoding", choices=["female", "male"], default="female",
        help="Which sex encoding the MODEL was trained on. Every external feature CSV "
             "stores sex as FEMALE=1 (MIMIC convention). MIMIC-trained models expect "
             "female=1 -> leave as 'female'. HEEDB-trained models were fitted on "
             "'sex_male' (male=1) -> pass 'male' to invert the column. Getting this "
             "wrong feeds the model a backwards sex signal.")
    args = ap.parse_args()

    emb = np.load(args.emb_dir / "embeddings.npy")
    feat = pd.read_csv(args.feat_csv)
    n = len(emb)
    n_emb = int(emb.shape[1])
    print(f"[{args.cohort}] emb {emb.shape} | feat rows {len(feat)}")
    if len(feat) != n:
        raise ValueError(f"feature rows {len(feat)} != embeddings {n}")

    # Load the model FIRST: its width decides how many tabular columns to use.
    #   784 = 768 emb + age + sex + 14 ICD
    #   777 = 768 emb + age + sex +  7 ICD
    # The 7-flag set is exactly a PREFIX of the 14-flag list — verified against
    # outputs/tripod_variants/heedb_fusion777/feature_names.json — so slicing is
    # safe and keeps one code path for both widths.
    model = joblib.load(args.fusion_pkl)
    n_total = int(getattr(model, "n_features_in_", 0))
    n_tab = n_total - n_emb
    if n_tab not in (9, 16):
        raise ValueError(
            f"model expects {n_total} features; with {n_emb} embeddings that is "
            f"{n_tab} tabular columns, but only 9 (777) or 16 (784) are supported")
    tab_cols = TAB_COLS[:n_tab]
    print(f"  model expects {n_total} = {n_emb} emb + {n_tab} tabular "
          f"({', '.join(tab_cols[2:])})")

    # Select the clinical columns in model order. Columns absent from a cohort's
    # CSV (e.g. the 4 flags DZHK has no source for) become NaN -> LightGBM treats
    # them as missing rather than as "absent".
    tab = feat.reindex(columns=tab_cols).to_numpy(dtype=np.float32)

    # Sex encoding. The CSVs are female=1; HEEDB-trained models want male=1
    # (heedb_v5/src/build_tabular_features.py builds `sex_male`). Feeding the
    # wrong polarity degrades every external cohort, so make it explicit.
    if args.model_sex_encoding == "male":
        tab[:, 1] = 1.0 - tab[:, 1]
        print("  sex: inverted to male=1 (model trained on `sex_male`)")

    all_nan = [c for i, c in enumerate(tab_cols[2:], start=2)
               if np.isnan(tab[:, i]).all()]
    print(f"  tab missing: age={int(np.isnan(tab[:, 0]).sum())} "
          f"sex={int(np.isnan(tab[:, 1]).sum())} "
          f"flag-cells={int(np.isnan(tab[:, 2:]).sum())} "
          f"fully-NaN flags={all_nan or 'none'}")

    X = np.concatenate([emb, tab], axis=1)
    if X.shape[1] != n_total:
        raise ValueError(f"assembled X has {X.shape[1]} cols but model wants {n_total}")
    prob_fus = model.predict_proba(X)[:, 1]
    fus_key = f"fusion_{n_total}"

    logits = _load_blob(args.eval_dir, "outputs_test")
    targets = _load_blob(args.eval_dir, "targets_test").astype(int)
    assert len(targets) == n, f"targets {len(targets)} != emb {n}"
    prob_ecg = sigmoid(logits)

    prev = targets.mean()
    res = {
        "cohort": args.cohort, "n": int(n), "pos": int(targets.sum()),
        "prev": float(prev),
        "ecg_only": {"auroc": float(roc_auc_score(targets, prob_ecg)),
                     "auprc": float(average_precision_score(targets, prob_ecg))},
        fus_key: {"auroc": float(roc_auc_score(targets, prob_fus)),
                  "auprc": float(average_precision_score(targets, prob_fus))},
    }
    print(f"\n=== external clinical ({n_total}) fusion vs ECG-only ===")
    for k in ["ecg_only", fus_key]:
        r = res[k]
        print(f"  {k:10s} AUROC={r['auroc']:.4f}  AUPRC={r['auprc']:.4f}")
    print(f"  D AUROC = {res[fus_key]['auroc']-res['ecg_only']['auroc']:+.4f}")
    print(f"  D AUPRC = {res[fus_key]['auprc']-res['ecg_only']['auprc']:+.4f}")
    res["delta_auroc"] = res[fus_key]["auroc"] - res["ecg_only"]["auroc"]
    res["delta_auprc"] = res[fus_key]["auprc"] - res["ecg_only"]["auprc"]
    res["feature_set"] = {"n_ecg": n_emb, "n_tab": n_tab,
                          "n_total": n_total, "labs": False,
                          "flags_all_nan": all_nan, "tab_cols": tab_cols,
                          "model_sex_encoding": args.model_sex_encoding}

    out_dir = args.out_dir or (ROOT / "outputs" /
                               f"{args.cohort}_external_fusion{n_total}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Provenance — record every input that determined this arm, so it can be
    # traced from the artifact alone. Without this, "which backbone produced
    # this arm?" rests on directory-naming convention and on remembering the
    # invocation, which is not good enough for a reported result.
    res["provenance"] = {
        "emb_dir": str(args.emb_dir),
        "feat_csv": str(args.feat_csv),
        "eval_dir": str(args.eval_dir),
        "fusion_pkl": str(args.fusion_pkl),
        "out_dir": str(out_dir),
        "model_sex_encoding": args.model_sex_encoding,
    }

    (out_dir / "external_fusion_results.json").write_text(json.dumps(res, indent=2))
    np.save(out_dir / "prob_ecg_only.npy", prob_ecg)
    np.save(out_dir / f"prob_fusion{n_total}.npy", prob_fus)
    np.save(out_dir / "targets.npy", targets)
    print(f"Saved -> {out_dir}")


if __name__ == "__main__":
    main()
