#!/usr/bin/env python3
"""build_binary_results_dfs.py — assemble results_dfs.pkl for TRIPOD-AI evaluation.

For MIMIC (GPU4) and HEEDB (v5), builds fusion feature matrices and trains
LightGBM fusion models. Dimensions: MIMIC fusion = 784 (768 ECG + age/sex +
14 ICDs), MIMIC fusion+labs = 792 (+8 labs), MIMIC fusion 777 = reproducibility
copy; HEEDB fusion = 784. Loads ECG-only logits from external eval runs.

ECG baseline (model-of-record, used identically on every cohort and on both
evaluation sides):
    checkpoints/mimic_grid_365_allcause_regv2_simple/
        grid365_regv2_lr1em05_do0p2_fr500_nopw_gpu4/checkpoint_best.pt
    embeddings: data/mimic_gpu4_embeddings/
The HEEDB-trained backbone (heedb_v5 rawnorm) is reported only as a labelled
sensitivity column for the external cohorts.

Saves into --out_dir:
  results_dfs.pkl                cohort -> DataFrame(y_true, prob_ecg_only,
                                 prob_fusion, prob_fusion_nolabs, age, sex_binary)
  fusion_model_{mimic,heedb}.pkl  LightGBM fusion models (SHAP)
  X_fusion_{mimic,heedb}_test.npz feature matrix (SHAP)

Run on a node with squashfuse (MIMIC squashfs) — use the general partition with
the squashfs archive mounted via the wrapper script.
"""

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path("/prj/acribis/ecg_mace_prediction")
sys.path.insert(0, str(ROOT / "mimic_iv" / "src" / "mace_prediction"))

from train_xgboost_multimodal import (  # noqa: E402
    build_feature_matrix, load_metadata, load_patients, LAB_COLS, ICD_COLS)
from external_demographics import get_demographics, get_time_to_event  # noqa: E402


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def train_lgbm(X_tr, y_tr, X_val, y_val, num_leaves=31, lr=0.05):
    pos_weight = (len(y_tr) - y_tr.sum()) / (y_tr.sum() + 1e-8)
    model = lgb.LGBMClassifier(
        objective="binary", metric="average_precision",
        n_estimators=500, learning_rate=lr, max_depth=6, num_leaves=num_leaves,
        min_child_samples=50, subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=pos_weight, random_state=42, n_jobs=-1, verbose=-1,
    )
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
              callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)])
    return model


def load_logits(dirpath):
    def blob(p):
        hp = p.replace(".npy", "_header.pkl")
        with open(hp, "rb") as f:
            h = pickle.load(f)
        return np.fromfile(p, dtype=np.dtype(h.get("dtype", "float32"))).reshape(h["shape"]).reshape(-1)
    return blob(f"{dirpath}/outputs_test.npy"), blob(f"{dirpath}/targets_test.npy").astype(int)


def compute_mimic_time_to_event(sqsh_root, cohort_csv, split="test", max_time=365.0):
    """Real days-to-MACE for a MIMIC split, aligned to that split's metadata row order
    (= the embeddings / eval order, both the seed-55 split).

    Anchor logic (identical to build_real_time_labels.build_mimic_real_labels):
    per patient, nearest future anchor > ECG time; anchors = deathtime for
    all-cause death and admittime for AMI/stroke admissions. Event if <= max_time.
    """
    cohort = pd.read_csv(cohort_csv)
    cohort["admittime_dt"] = pd.to_datetime(cohort["admittime"])
    cohort["deathtime_dt"] = pd.to_datetime(cohort["deathtime"])
    rows = []
    for _, r in cohort.iterrows():
        if pd.notna(r["deathtime_dt"]):
            rows.append((r["subject_id"], r["deathtime_dt"]))
        if r["mace_label"] == 1:
            rows.append((r["subject_id"], r["admittime_dt"]))
    anchors = (pd.DataFrame(rows, columns=["subject_id", "event_time"])
               .drop_duplicates().sort_values(["subject_id", "event_time"]))

    meta = pd.read_csv(sqsh_root / f"{split}_metadata.csv")
    meta["ecg_time_dt"] = pd.to_datetime(meta["ecg_time"])
    sid = meta["subject_id"].to_numpy()
    ecg = meta["ecg_time_dt"].to_numpy()
    n = len(meta)
    times = np.full(n, max_time, dtype=np.float64)
    events = np.zeros(n, dtype=np.float64)
    sid_to_idx = {}
    for i, s in enumerate(sid):
        sid_to_idx.setdefault(s, []).append(i)

    for s, grp in anchors.groupby("subject_id"):
        idxs = np.asarray(sid_to_idx.get(s, []), dtype=int)
        if len(idxs) == 0:
            continue
        at = grp["event_time"].to_numpy()
        e = ecg[idxs]
        pos = np.searchsorted(at, e, side="right")
        ok = pos < len(at)
        if not ok.any():
            continue
        ii = idxs[ok]
        days = (at[pos[ok]] - e[ok]) / np.timedelta64(1, "D")
        ev = days <= max_time
        times[ii] = np.minimum(days, max_time)
        events[ii] = ev.astype(np.float64)
    return times, events


def _sanity_time_to_event(df, label):
    """Print a quick sanity check that time_to_event aligns with the binary label."""
    tte = df["time_to_event"].to_numpy()
    ev = df["event"].to_numpy()
    pos = ev == 1
    frac_pos_soon = float((tte[pos] <= 365.0).mean()) if pos.any() else float("nan")
    med_t = float(np.median(tte[pos])) if pos.any() else float("nan")
    print(f"  {label:<8} tte n={len(tte):,} pos={int(pos.sum()):,} "
          f"pos_frac<=365d={frac_pos_soon:.3f} median_pos_tte={med_t:.0f}d")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--sqsh_root", required=True, help="Mounted squashfs root (for MIMIC metadata)")
    ap.add_argument("--model", choices=["mimic", "heedb"], default="mimic",
                    help="Which development model to build results for (external cohorts use that model's logits)")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results = {}

    if args.model == "mimic":
        # ===================== MIMIC (GPU4) =====================
        print("=== MIMIC (GPU4) ===")
        emb_dir = ROOT / "data" / "mimic_gpu4_embeddings"
        emb = np.load(emb_dir / "embeddings.npy")
        splits = np.load(emb_dir / "splits.npy", allow_pickle=True)
        y_all = np.load(emb_dir / "labels.npy").astype(int)

        metadata = load_metadata(Path(args.sqsh_root), ["train", "val", "test"])
        patients = load_patients(ROOT / "hosp" / "patients.csv.gz")
        lab = pd.read_csv(ROOT / "data/mimic_mace_prepared_allcause/h365/xgb_multimodal_365d/lab_features.csv")
        icd = pd.read_csv(ROOT / "outputs/xgb_multimodal_365d/icd_features.csv",
                          dtype={c: "int8" for c in ICD_COLS if c != "sample_id"})

        # ---- with labs (785: ECG + age/sex + 8 labs + 7 ICDs) ----
        tab_full = build_feature_matrix(emb, splits, metadata, patients, lab, icd)
        # Missingness is handled internally by LightGBM (NaN) — drop explicit _missing
        # indicator columns so the feature set matches the original best LGBM (785-dim).
        tab_full = tab_full.drop(columns=[c for c in tab_full.columns if c.endswith("_missing")])
        # ---- without labs (784 = 768 ECG + age/sex + 14 ICDs; head-to-head with HEEDB) ----
        tab_nolabs = build_feature_matrix(emb, splits, metadata, patients, None, icd)
        # ---- core 7-flag subset (777 = 768 ECG + age/sex + 7 ICDs) ----
        # Retained for reproducibility of the ORIGINAL 777-dim fusion model and to
        # support the 7-vs-14 comorbidity ablation. NOT the primary model (784 is).
        CORE_EXTRA_FLAGS = ["hyperlipidemia", "pad", "valvular_heart_disease",
                            "congenital_heart_disease", "abdominal_aortic_aneurysm",
                            "coronary_artery_disease", "cancer"]
        tab_core = tab_nolabs.drop(columns=CORE_EXTRA_FLAGS)

        X_full = np.concatenate([emb, tab_full.drop(columns=["split"]).values.astype(np.float32)], axis=1)
        X_nolabs = np.concatenate([emb, tab_nolabs.drop(columns=["split"]).values.astype(np.float32)], axis=1)
        X_core = np.concatenate([emb, tab_core.drop(columns=["split"]).values.astype(np.float32)], axis=1)
        age = tab_full["anchor_age"].values.astype(np.float32)
        sex = tab_full["sex"].values.astype(np.int8)

        tr = splits == "train"; va = splits == "val"; te = splits == "test"
        assert (X_core.shape[1], X_nolabs.shape[1], X_full.shape[1]) == (777, 784, 792), \
            (X_core.shape, X_nolabs.shape, X_full.shape)
        # (1) PRIMARY: 784 = ECG + age/sex + 14 ICDs, no labs (head-to-head with HEEDB 784)
        m_nolabs = train_lgbm(X_nolabs[tr], y_all[tr], X_nolabs[va], y_all[va])
        prob_fusion = m_nolabs.predict_proba(X_nolabs[te])[:, 1]
        # (2) MIMIC-only enhancement: 792 = 784 + 8 labs (NaN handled natively)
        m_full = train_lgbm(X_full[tr], y_all[tr], X_full[va], y_all[va])
        prob_fusion_labs = m_full.predict_proba(X_full[te])[:, 1]
        # (3) ORIGINAL variant: 777 = ECG + age/sex + 7 core ICDs, no labs
        m_core = train_lgbm(X_core[tr], y_all[tr], X_core[va], y_all[va])
        prob_fusion_777 = m_core.predict_proba(X_core[te])[:, 1]
        # ---- validation predictions (isotonic/Platt calibration is fit on val) ----
        val_prob_777 = m_nolabs.predict_proba(X_nolabs[va])[:, 1]   # legacy key name -> 784 array
        val_prob_785 = m_full.predict_proba(X_full[va])[:, 1]       # legacy key name -> 792 array
        val_prob_core777 = m_core.predict_proba(X_core[va])[:, 1]

        # ECG-only logits (from hydra_validate on GPU4 test split)
        ecg_logits, ecg_targets = load_logits(ROOT / "outputs/mimic_gpu4_internal")
        results["MIMIC"] = pd.DataFrame({
            "y_true": ecg_targets, "prob_ecg_only": sigmoid(ecg_logits),
            "prob_fusion": prob_fusion, "prob_fusion_labs": prob_fusion_labs,
            "prob_fusion_777": prob_fusion_777,
            "age": age[te], "sex_binary": (1 - sex[te]).astype(np.int8),
        })
        # ---- survival: real days-to-MACE for the test split (gpu4 = seed-55 test) ----
        cohort_csv = (ROOT / "data/mimic_mace_prepared_allcause/h365"
                      / "allcause_horizon_run_20260330_164524/horizon_365d"
                      / "mimic_iv_mace_allcause_cohort_365d.csv")
        tte, ev = compute_mimic_time_to_event(Path(args.sqsh_root), cohort_csv, "test")
        match = float((ev == results["MIMIC"].y_true.to_numpy()).mean())
        print(f"  MIMIC time-to-event: {len(tte):,} rows, event-vs-label match = {match:.4f}")
        results["MIMIC"]["time_to_event"] = tte
        results["MIMIC"]["event"] = ev.astype(int)
        _sanity_time_to_event(results["MIMIC"], "MIMIC")
        # ---- val time-to-event + val/test arrays for the calibration step ----
        val_tte, val_ev = compute_mimic_time_to_event(Path(args.sqsh_root), cohort_csv, "val")
        vm = float((val_ev == y_all[va]).mean())
        print(f"  MIMIC val time-to-event: {len(val_tte):,} rows, event-vs-label match = {vm:.4f}")
        np.savez_compressed(
            out / "calib_mimic.npz",
            val_prob_777=val_prob_777, val_prob_785=val_prob_785,
            val_prob_core777=val_prob_core777,
            val_y=y_all[va], val_time=val_tte, val_event=val_ev,
            test_prob_777=prob_fusion, test_prob_785=prob_fusion_labs,
            test_prob_core777=prob_fusion_777,
            test_y=results["MIMIC"]["y_true"].to_numpy(),
            test_time=tte, test_event=ev)
        # Primary SHAP artifacts = 784 (head-to-head fusion)
        feat_names = [f"emb_{i}" for i in range(768)] + list(tab_nolabs.drop(columns=["split"]).columns)
        np.savez_compressed(out / "X_fusion_mimic_test.npz", X=X_nolabs[te], feature_names=feat_names)
        joblib.dump(m_nolabs, out / "fusion_model_mimic.pkl")
        # With-labs artifacts (optional extra SHAP)
        feat_names_labs = [f"emb_{i}" for i in range(768)] + list(tab_full.drop(columns=["split"]).columns)
        np.savez_compressed(out / "X_fusion_mimic_labs_test.npz", X=X_full[te], feature_names=feat_names_labs)
        joblib.dump(m_full, out / "fusion_model_mimic_labs.pkl")
        # Original 7-flag (777) artifacts — reproducibility / 7-vs-14 ablation
        feat_names_core = [f"emb_{i}" for i in range(768)] + list(tab_core.drop(columns=["split"]).columns)
        np.savez_compressed(out / "X_fusion_mimic_777_test.npz",
                            X=X_core[te], feature_names=feat_names_core)
        joblib.dump(m_core, out / "fusion_model_mimic_777.pkl")
        (out / "fusion_777_recipe.json").write_text(json.dumps({
            "n_features": 777,
            "ecg": "data/mimic_gpu4_embeddings (768, unnormalised embeddings)",
            "tabular": ["anchor_age", "sex"] + [c for c in ICD_COLS if c not in CORE_EXTRA_FLAGS],
            "n_icd_flags": len(ICD_COLS) - len(CORE_EXTRA_FLAGS),
            "excluded_flags": CORE_EXTRA_FLAGS,
            "labs": False,
            "model": "LGBMClassifier(objective=binary, metric=average_precision, n_estimators=500,"
                     " learning_rate=0.05, max_depth=6, num_leaves=31, min_child_samples=50,"
                     " subsample=0.8, colsample_bytree=0.8, scale_pos_weight=balanced,"
                     " random_state=42)",
            "early_stopping_rounds": 50,
            "artifacts": ["fusion_model_mimic_777.pkl", "X_fusion_mimic_777_test.npz"],
            "auroc_test": float(roc_auc_score(results["MIMIC"].y_true, prob_fusion_777)),
            "auprc_test": float(average_precision_score(results["MIMIC"].y_true, prob_fusion_777)),
        }, indent=2))
        print(f"  MIMIC fusion(784)    AUROC = {roc_auc_score(results['MIMIC'].y_true, prob_fusion):.4f}")
        print(f"  MIMIC fusion_labs(792) AUROC = {roc_auc_score(results['MIMIC'].y_true, prob_fusion_labs):.4f}")
        print(f"  MIMIC fusion(777)    AUROC = {roc_auc_score(results['MIMIC'].y_true, prob_fusion_777):.4f}  "
              f"(reproducibility copy; primary is 784)")

    else:
        # ===================== HEEDB (v5-rawnorm) =====================
        print("=== HEEDB (v5-rawnorm) ===")
        h_dir = Path(os.environ.get("HEEDB_FUSION_DIR")
                     or (ROOT / "heedb_v5" / "outputs" / "fusion_v5_rawnorm_784"))
        print(f"  HEEDB fusion dir: {h_dir}")
        emb_h = np.load(h_dir / "embeddings_test.npy").astype(np.float32)
        tab_h = np.nan_to_num(np.load(h_dir / "tabular_test.npy").astype(np.float32), nan=0.0)
        y_h = np.load(h_dir / "labels_test.npy").ravel().astype(int)
        fus_model = joblib.load(h_dir / "lgbm_fusion.pkl")
        prob_fusion_h = fus_model.predict_proba(np.concatenate([emb_h, tab_h], axis=1))[:, 1]
        # ---- validation predictions (isotonic/Platt calibration is fit on val) ----
        emb_hv = np.load(h_dir / "embeddings_val.npy").astype(np.float32)
        tab_hv = np.nan_to_num(np.load(h_dir / "tabular_val.npy").astype(np.float32), nan=0.0)
        y_hv = np.load(h_dir / "labels_val.npy").ravel().astype(int)
        val_prob_h = fus_model.predict_proba(np.concatenate([emb_hv, tab_hv], axis=1))[:, 1]

        ecg_logits_h, ecg_targets_h = load_logits(ROOT / "outputs/heedb_v5_rawnorm_internal")
        results["HEEDB"] = pd.DataFrame({
            "y_true": ecg_targets_h, "prob_ecg_only": sigmoid(ecg_logits_h),
            "prob_fusion": prob_fusion_h, "prob_fusion_labs": np.nan,
            "age": tab_h[:, 0], "sex_binary": tab_h[:, 1].astype(int),
        })
        # ---- survival: real days-to-event from heedb_fairseq real labels (aligned) ----
        y_surv = np.load(ROOT / "heedb_v5/data/heedb_fairseq/test_labels/y.npy")
        tte_h, ev_h = y_surv[:, 0], y_surv[:, 1].astype(int)
        match_h = float((ev_h == results["HEEDB"].y_true.to_numpy()).mean())
        print(f"  HEEDB time-to-event: {len(tte_h):,} rows, event-vs-label match = {match_h:.4f}")
        results["HEEDB"]["time_to_event"] = tte_h
        results["HEEDB"]["event"] = ev_h
        _sanity_time_to_event(results["HEEDB"], "HEEDB")
        # ---- val time-to-event + val/test arrays for the calibration step ----
        y_surv_v = np.load(ROOT / "heedb_v5/data/heedb_fairseq/val_labels/y.npy")
        val_tte_h, val_ev_h = y_surv_v[:, 0], y_surv_v[:, 1].astype(int)
        vm_h = float((val_ev_h == y_hv).mean())
        print(f"  HEEDB val time-to-event: {len(val_tte_h):,} rows, event-vs-label match = {vm_h:.4f}")
        np.savez_compressed(
            out / "calib_heedb.npz",
            val_prob_777=val_prob_h, val_y=y_hv, val_time=val_tte_h, val_event=val_ev_h,
            test_prob_777=prob_fusion_h, test_y=results["HEEDB"]["y_true"].to_numpy(),
            test_time=tte_h, test_event=ev_h)
        joblib.dump(fus_model, out / "fusion_model_heedb.pkl")
        n_emb = emb_h.shape[1]
        tab_names_h = ["age", "sex_male"] + list(ICD_COLS)
        assert tab_h.shape[1] == len(tab_names_h), (
            f"HEEDB tabular width {tab_h.shape[1]} != {len(tab_names_h)} names; rebuild "
            f"tabular features with 14 ICDs (heedb_v5/slurm_scripts/run_prep_fusion_heedb_784.sh)")
        feat_names_h = [f"emb_{i}" for i in range(n_emb)] + tab_names_h
        assert fus_model.n_features_in_ == n_emb + len(tab_names_h), (
            f"HEEDB fusion model expects {fus_model.n_features_in_} features, "
            f"got {n_emb + len(tab_names_h)}")
        np.savez_compressed(out / "X_fusion_heedb_test.npz",
                            X=np.concatenate([emb_h, tab_h], axis=1), feature_names=feat_names_h)
        print(f"  HEEDB fusion({n_emb + len(tab_names_h)}) AUROC = {roc_auc_score(y_h, prob_fusion_h):.4f}")

    # ===================== External (ECG-only + demographics) =====================
    # MODEL-OF-RECORD. The external zero-shot ECG-only baseline must be the SAME
    # deployable model regardless of which internal cohort the evaluation is run
    # from, otherwise the same external cohort gets two different AUROCs depending
    # on the caller (e.g. Heidelberg 0.7126 from the MIMIC side vs 0.6202 from the
    # HEEDB side). GPU4 = checkpoints/mimic_grid_365_allcause_regv2_simple/
    # grid365_regv2_lr1em05_do0p2_fr500_nopw_gpu4/checkpoint_best.pt, which is the
    # checkpoint behind outputs/final_eval_365d_ogb_nopw_gpu4/summary_table.txt.
    EXT_MOR = {
        "DZHK": ROOT / "outputs/eval_dzhk_gpu4",
        "Heidelberg": ROOT / "outputs/eval_heidelberg_gpu4",
        "Emory": ROOT / "outputs/eval_emory_gpu4",
    }
    # HEEDB-fine-tuned zero-shot — kept ONLY as an explicitly labelled sensitivity
    # column (prob_ecg_only_heedb). Never overwrites prob_ecg_only.
    EXT_SENS = {
        "DZHK": ROOT / "outputs/eval_dzhk_heedb_rawnorm",
        "Heidelberg": ROOT / "outputs/eval_heidelberg_heedb_rawnorm",
        "Emory": ROOT / "outputs/eval_emory_heedb_rawnorm",
    }
    for cohort, d in EXT_MOR.items():
        lg, tg = load_logits(d)
        age, sex, n_missing = get_demographics(cohort)
        results[cohort] = pd.DataFrame({
            "y_true": tg, "prob_ecg_only": sigmoid(lg),
            "prob_fusion": np.nan, "prob_fusion_labs": np.nan,
            "age": age, "sex_binary": sex,
        })
        # sensitivity backbone (labelled, does not replace the model-of-record)
        ds = EXT_SENS.get(cohort)
        if ds is not None and (ds / "outputs_test.npy").exists():
            lgs, tgs = load_logits(ds)
            if len(lgs) == len(lg):
                results[cohort]["prob_ecg_only_heedb"] = sigmoid(lgs)
                print(f"  {cohort:<12} ECG-only (HEEDB sens.) AUROC = "
                      f"{roc_auc_score(tg, sigmoid(lgs)):.4f}")
            else:
                print(f"  {cohort:<12} WARN: HEEDB sens. length {len(lgs)} != {len(lg)} — skipped")
        # ---- external FUSION (784) predictions, row-aligned with the logits ----
        # Enables fusion subgroups / survival on the external cohorts.
        fd = ROOT / f"outputs/{cohort.lower()}_external_fusion784"
        fp, ft = fd / "prob_fusion784.npy", fd / "targets.npy"
        if fp.exists() and ft.exists():
            pf = np.load(fp).astype(float).ravel()
            yf = np.load(ft).astype(int).ravel()
            if len(pf) == len(lg) and float((yf == np.asarray(tg).astype(int)).mean()) == 1.0:
                results[cohort]["prob_fusion"] = pf
                print(f"  {cohort:<12} Fusion (784) AUROC = "
                      f"{roc_auc_score(yf, pf):.4f}  (row-aligned)")
            else:
                print(f"  {cohort:<12} WARN: external fusion784 not row-aligned — skipped")
        print(f"  {cohort:<12} demographics: {len(age):,} rows, {n_missing} missing age")
        # ---- survival: real days-to-event from metadata / cohort CSV ----
        try:
            tte_c = get_time_to_event(cohort)
            results[cohort]["time_to_event"] = tte_c
            results[cohort]["event"] = tg.astype(int)
            _sanity_time_to_event(results[cohort], cohort)
        except Exception as exc:
            print(f"  {cohort:<12} WARN: time_to_event not attached: {exc}")

    with open(out / "results_dfs.pkl", "wb") as f:
        pickle.dump(results, f)
    print(f"\nSaved {out / 'results_dfs.pkl'}")
    for name, d in results.items():
        print(f"  {name:<12} n={len(d):>8,}  ECG AUC={roc_auc_score(d.y_true, d.prob_ecg_only):.4f}")


if __name__ == "__main__":
    main()
