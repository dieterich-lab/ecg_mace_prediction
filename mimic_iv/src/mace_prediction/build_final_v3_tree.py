#!/usr/bin/env python3
"""Build the `results/final_v3/` shadow tree for the final downstream run.

What changes against final_v2 (decided 2026-11-20/24):
  MIMIC-IV   cohort v3 (data/mimic_cohort_v3: first MACE only, out-of-hospital deaths,
             1-year follow-up, full data window) and the ECG model re-fine-tuned on it
             (grid winner on validation AUPRC: lr 2e-5, dropout 0.2, schedule scaled to the
             cohort size; checkpoints/mimic_v3_grid_lr2e-5_do0.2). All five LightGBM arms
             (Tabular-16/-14, Fusion-784/-777/-792) retrained on v3 with the same recipe and
             the prior_mi-fixed features. MIMIC-backbone external scores re-computed with
             the v3 ECG model.
  UKHD       mask v3 (outputs/followup_check/ukhd_mask_v3.npy): full window AND real
             follow-up for event-free ECGs (8,996 ECGs) -- both backbones.
  HEEDB-EUH  mask v3 (outputs/followup_check/euh_mask_v3.npy): ECGs whose outcome cannot be
             known removed -- no patient id (27,328) or no 1-year follow-up (614); 623,518 ECGs.
  unchanged  HEEDB-MGH (cov2015 head) and DZHK.

Downstream scripts run with MACE_ROOT=<tree> and read/write only inside it; canonical
inputs are linked, every directory a script writes is real. Nothing in the canonical
project is modified. Refuses an existing non-empty tree.

  python build_final_v3_tree.py                    # real build (after the v3 inference job)
  python build_final_v3_tree.py --dryrun_gpu4 --out /tmp/x
        code-path test: GPU4 embeddings/logits restricted to the v3 rows stand in for the
        v3 model (numbers are NOT results)
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

CANON = Path("/prj/acribis/ecg_mace_prediction")
sys.path.insert(0, str(CANON / "mimic_iv/src/mace_prediction"))
COHORT = CANON / "data/mimic_cohort_v3"
UKHD_MASK = np.load(CANON / "outputs/followup_check/ukhd_mask_v3.npy")
# HEEDB-EUH: drop ECGs whose outcome cannot be known (no patient id / no follow-up);
# build_euh_mask_v3.py. Row order = emory_external_eval_raw test_metadata = all EUH arrays.
EUH_MASK = np.load(CANON / "outputs/followup_check/euh_mask_v3.npy")
EXT = {"DZHK": "dzhk", "Heidelberg": "heidelberg_ecglevel", "Emory": "emory"}

REAL_OUTPUT_DIRS = {
    "eval6full_mimic_rebuild", "eval6full_mimic", "eval6_mimic", "fusion_val", "tripod_variants",
    "xgb_multimodal_365d", "emory_fusion_features_14flag", "heidelberg_fusion_features_14flag_ecglevel",
    "dzhk_external_fusion784_heedb_full12", "emory_external_fusion784_heedb_full12",
    "heidelberg_external_fusion784_heedb_full12_ecglevel",
    "dzhk_external_fusion784", "emory_external_fusion784", "heidelberg_external_fusion784_ecglevel",
    "mimic_gpu4_internal",                     # ECG-only validation logits for calibration
    "heedb_full12_eval", "heedb_full12_downstream", "calibration_v2", "clinical_utility",
    "survival_paper", "survival_paper_full", "lead_time_sensitivity", "explainability_full",
}
V3: Path = CANON / "results/final_v3"


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(src, dst)


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, np.float64)))


def blob(p: Path) -> np.ndarray:
    h = pickle.load(open(str(p).replace(".npy", "_header.pkl"), "rb"))
    return np.fromfile(p, dtype=np.dtype(h.get("dtype", "float32"))).reshape(h["shape"]).reshape(-1)


# --------------------------------------------------------------------------- skeleton
def skeleton() -> None:
    if V3.exists() and any(p.name != "_logs" for p in V3.iterdir()):
        raise SystemExit(f"{V3} exists and is not empty -- refusing")
    V3.mkdir(parents=True, exist_ok=True)
    for top in ("mimic_iv", "hosp", "archives", "fairseq-signals", "configs"):
        link(CANON / top, V3 / top)
    # data/: real; MIMIC memmap folder real (v3 df_memmap.pkl), everything else linked
    for p in (CANON / "data").iterdir():
        if p.name != "mimic_mace_memmap":
            link(p, V3 / "data" / p.name)
    for p in (CANON / "data/mimic_mace_memmap").iterdir():
        if p.name != "df_memmap.pkl":
            link(p, V3 / "data/mimic_mace_memmap" / p.name)
    for p in (CANON / "heedb_v5").iterdir():
        if p.name != "outputs":
            link(p, V3 / "heedb_v5" / p.name)
    for p in (CANON / "heedb_v5/outputs").iterdir():
        if p.name not in ("tab_full_splits", "fusion_v5_full12_784"):
            link(p, V3 / "heedb_v5/outputs" / p.name)
    (V3 / "outputs").mkdir(parents=True)
    for p in (CANON / "outputs").iterdir():
        if p.name not in REAL_OUTPUT_DIRS:
            link(p, V3 / "outputs" / p.name)
    for d in REAL_OUTPUT_DIRS:
        (V3 / "outputs" / d).mkdir(exist_ok=True)
    for d in ("report/tables", "report/figures"):
        (V3 / d).mkdir(parents=True, exist_ok=True)
    log("skeleton built")


# --------------------------------------------------------------------------- HEEDB backbone
def heedb_side() -> None:
    E = CANON / "heedb_v5/data/embeddings_v5_full12"
    T = CANON / "heedb_v5/outputs/tab_full_splits_cov2015"
    F = CANON / "heedb_v5/outputs/fusion_v5_full12_784_cov2015"
    for sp in ("train", "val", "test"):
        link(T / f"tabular_{sp}.npy", V3 / "heedb_v5/outputs/tab_full_splits" / f"tabular_{sp}.npy")
        fd = V3 / "heedb_v5/outputs/fusion_v5_full12_784"
        link(E / f"embeddings_{sp}.npy", fd / f"embeddings_{sp}.npy")
        link(E / f"labels_{sp}.npy", fd / f"labels_{sp}.npy")
        link(T / f"tabular_{sp}.npy", fd / f"tabular_{sp}.npy")
    link(F / "lgbm_fusion.pkl", V3 / "heedb_v5/outputs/fusion_v5_full12_784/lgbm_fusion.pkl")
    for name, mask in {"dzhk_external_fusion784_heedb_full12": None,
                       "emory_external_fusion784_heedb_full12": EUH_MASK,
                       "heidelberg_external_fusion784_heedb_full12_ecglevel": UKHD_MASK}.items():
        old, new, out = CANON / "outputs" / name, CANON / "outputs" / f"{name}_cov2015", V3 / "outputs" / name
        y = np.load(old / "targets.npy")
        assert np.array_equal(y, np.load(new / "targets.npy"))
        arrs = {"targets": y, "prob_ecg_only": np.load(old / "prob_ecg_only.npy"),
                "prob_fusion784": np.load(new / "prob_fusion784.npy"),
                "prob_tabular16": np.load(new / "prob_tabular16.npy")}
        if mask is not None:
            assert len(mask) == len(y)
            arrs = {k: v[mask] for k, v in arrs.items()}
        for k, v in arrs.items():
            np.save(out / f"{k}.npy", v)
        meta = {"source_ecg_only": str(old), "source_fusion_tabular": str(new),
                "mask_v3": mask is not None, "n": int(len(arrs["targets"])),
                "auroc_fusion": round(float(roc_auc_score(arrs["targets"], arrs["prob_fusion784"])), 4)}
        (out / "external_fusion_results.json").write_text(json.dumps(meta, indent=2))
        log(f"{name}: n={meta['n']} HEEDB fusion AUROC {meta['auroc_fusion']}")
    ef = pd.read_csv(CANON / "outputs/emory_fusion_features_14flag_fixed/emory_fusion_features.csv")
    assert len(ef) == len(EUH_MASK)
    ef[EUH_MASK].to_csv(V3 / "outputs/emory_fusion_features_14flag/emory_fusion_features.csv", index=False)
    hd = pd.read_csv(CANON / "outputs/heidelberg_fusion_features_14flag_ecglevel_fixed/heidelberg_fusion_features.csv")
    assert len(hd) == len(UKHD_MASK)
    hd[UKHD_MASK].to_csv(V3 / "outputs/heidelberg_fusion_features_14flag_ecglevel/heidelberg_fusion_features.csv",
                         index=False)
    log("HEEDB side done")


# --------------------------------------------------------------------------- MIMIC inputs
def mimic_inputs(dryrun: bool):
    """Embeddings (train->val->test), ECG-only val/test logits, external embeddings+logits,
    all in cohort-v3 order. dryrun: GPU4 sources restricted to the v3 rows."""
    K = pd.read_csv(COHORT / "cohort_included.csv")
    K = pd.concat([K[K.split == s] for s in ("train", "val", "test")], ignore_index=True)
    if not dryrun:
        d = CANON / "data/mimic_v3_embeddings"
        emb, lab, spl = np.load(d / "embeddings.npy"), np.load(d / "labels.npy"), np.load(d / "splits.npy")
        lg = {s: (blob(CANON / f"outputs/mimic_v3_internal/outputs_{s}.npy"),
                  blob(CANON / f"outputs/mimic_v3_internal/targets_{s}.npy")) for s in ("val", "test")}
        ext = {k: (np.load(CANON / f"outputs/embeddings_{n}_mimic_v3/embeddings.npy"),
                   blob(CANON / f"outputs/eval_{n}_mimic_v3/outputs_test.npy"),
                   blob(CANON / f"outputs/eval_{n}_mimic_v3/targets_test.npy")) for k, n in EXT.items()}
        src = {"checkpoint": (CANON / "outputs/mimic_v3_internal/CHECKPOINT.txt").read_text().strip(),
               "embeddings": str(d), "logits": str(CANON / "outputs/mimic_v3_internal"),
               "external": "outputs/{embeddings,eval}_*_mimic_v3"}
    else:
        d = CANON / "data/mimic_gpu4_embeddings"
        idx = K.memmap_index.to_numpy()                 # df_memmap row = GPU4 embedding row
        emb = np.load(d / "embeddings.npy", mmap_mode="r")[idx]
        spl = np.load(d / "splits.npy", allow_pickle=True)[idx]
        lab = K.label.to_numpy()                        # v3 labels (GPU4 file has old labels)
        off = {"train": 0, "val": 471_117, "test": 568_499}
        lg = {}
        for s in ("val", "test"):
            o = blob(CANON / f"outputs/mimic_gpu4_internal/outputs_{s}.npy")
            r = K.memmap_index[K.split == s].to_numpy() - off[s]
            lg[s] = (o[r], K.label[K.split == s].to_numpy())
        ext = {k: (np.load(CANON / f"outputs/embeddings_{n}_gpu4/embeddings.npy"),
                   np.log(p / (1 - p)), np.load(CANON / f"outputs/{nm}/targets.npy"))
               for k, n, nm in (("DZHK", "dzhk", "dzhk_external_fusion784"),
                                ("Heidelberg", "heidelberg_ecglevel", "heidelberg_external_fusion784_ecglevel"),
                                ("Emory", "emory", "emory_external_fusion784"))
               for p in [np.clip(np.load(CANON / f"outputs/{nm}/prob_ecg_only.npy"), 1e-7, 1 - 1e-7)]}
        src = {"DRYRUN": "GPU4 stand-in, numbers are not results"}
    y = K.label.to_numpy().astype(int)
    assert len(emb) == len(K) and np.array_equal(np.asarray(spl).astype(str), K.split.to_numpy().astype(str))
    assert np.array_equal(np.asarray(lab).astype(int), y), "embedding labels != cohort v3"
    for s in ("val", "test"):
        assert np.array_equal(lg[s][1].astype(int), y[K.split.to_numpy() == s]), f"logit targets != cohort v3 ({s})"
    return K, emb, y, lg, ext, src


# --------------------------------------------------------------------------- MIMIC side
def mimic_side(dryrun: bool) -> dict:
    from build_binary_results_dfs import train_lgbm
    from train_xgboost_multimodal import ICD_COLS, build_feature_matrix, load_patients
    K, emb, y, lg, ext, src = mimic_inputs(dryrun)
    splits = K.split.to_numpy()
    tr, va, te = splits == "train", splits == "val", splits == "test"
    meta = K[["sample_id", "subject_id", "split"]]
    pats = load_patients(CANON / "hosp/patients.csv.gz")
    lab = pd.read_csv(CANON / "data/mimic_mace_prepared_allcause/h365/xgb_multimodal_365d/lab_features.csv")
    icd_new = CANON / "outputs/xgb_multimodal_365d_fixed/icd_features.csv"
    icd = pd.read_csv(icd_new, dtype={c: "int8" for c in ICD_COLS if c != "sample_id"})
    tab_full = build_feature_matrix(emb, splits, meta, pats, lab, icd)
    tab_full = tab_full.drop(columns=[c for c in tab_full.columns if c.endswith("_missing")])
    tab = build_feature_matrix(emb, splits, meta, pats, None, icd)
    cols16 = [c for c in tab.columns if c != "split"]
    core_extra = ["hyperlipidemia", "pad", "valvular_heart_disease", "congenital_heart_disease",
                  "abdominal_aortic_aneurysm", "coronary_artery_disease", "cancer"]
    cols777 = [c for c in cols16 if c not in core_extra]
    cols14 = [c for c in cols16 if c not in ("prior_mi", "stroke")]
    colsL = [c for c in tab_full.columns if c != "split"]
    T16 = tab[cols16].to_numpy(np.float32)
    X = {"tab16": T16, "tab14": tab[cols14].to_numpy(np.float32),
         "fusion784": np.concatenate([emb, T16], 1),
         "fusion777": np.concatenate([emb, tab[cols777].to_numpy(np.float32)], 1),
         "fusion792": np.concatenate([emb, tab_full[colsL].to_numpy(np.float32)], 1)}
    assert X["fusion784"].shape[1] == 784 and X["fusion792"].shape[1] == 792
    log("training the five MIMIC arms on cohort v3 (recipe: build_binary_results_dfs.train_lgbm)")
    M = {k: train_lgbm(X[k][tr], y[tr], X[k][va], y[va]) for k in X}
    P = {k: {s: M[k].predict_proba(X[k][m])[:, 1] for s, m in (("train", tr), ("val", va), ("test", te))} for k in M}
    p_ecg = {s: sig(lg[s][0]) for s in ("val", "test")}
    au = {k: round(float(roc_auc_score(y[te], P[k]["test"])), 4) for k in P}
    au["ecg_only"] = round(float(roc_auc_score(y[te], p_ecg["test"])), 4)
    log(f"MIMIC v3 test AUROC: {au}")

    # ---- results frame of record: MIMIC internal
    Kt = K[te].reset_index(drop=True)
    tt = Kt.days_to_event.to_numpy(float)
    m = pd.DataFrame({
        "y_true": y[te], "prob_ecg_only": p_ecg["test"],
        "prob_fusion": P["fusion784"]["test"], "prob_fusion_labs": P["fusion792"]["test"],
        "prob_fusion_777": P["fusion777"]["test"],
        "age": tab["anchor_age"].to_numpy(float)[te], "sex_binary": (1 - tab["sex"].to_numpy()[te]).astype(np.int8),
        # 365-day horizon, same convention as every other cohort frame: positives keep their
        # event time, negatives are censored at 365 d (cohort v3 guarantees >= 365 d observation).
        # (Fixed 2026-11-27: the first build stored any-time first MACE / NaN, i.e. 45 % "events".)
        "time_to_event": np.where(y[te] == 1, tt, 365.0), "event": y[te].astype(int),
        "prob_tabular16": P["tab16"]["test"], "prob_tabular14": P["tab14"]["test"]})
    assert (((m.time_to_event <= 365) & (m.event == 1)).astype(int) == m.y_true).all()
    R2 = {"MIMIC": m}

    # ---- external cohorts: demographics/HEEDB columns from the canonical frame, MIMIC
    #      arms re-scored with the v3 ECG model and the v3 LightGBM arms
    R = pd.read_pickle(CANON / "outputs/eval6full_mimic_rebuild/results_dfs.pkl")
    hd_dir = {"DZHK": "dzhk_external_fusion784_heedb_full12",
              "Heidelberg": "heidelberg_external_fusion784_heedb_full12_ecglevel",
              "Emory": "emory_external_fusion784_heedb_full12"}
    csv = {"DZHK": "outputs/dzhk_fusion_features_14flag/dzhk_fusion_features.csv",
           "Heidelberg": "outputs/heidelberg_fusion_features_14flag_ecglevel_fixed/heidelberg_fusion_features.csv",
           "Emory": "outputs/emory_fusion_features_14flag_fixed/emory_fusion_features.csv"}
    for k in EXT:
        df = R[k].copy()
        f = pd.read_csv(CANON / csv[k])
        E, lo, t = ext[k]
        assert len(f) == len(E) == len(df) == len(lo), k
        assert np.array_equal(np.asarray(t).astype(int), df["y_true"].to_numpy(int)), f"{k}: external rows/labels differ"
        a_f, a_d = f["anchor_age"].to_numpy(float), df["age"].to_numpy(float)
        assert (np.isclose(a_f, a_d, atol=0.51) | (np.isnan(a_f) & np.isnan(a_d))).mean() > 0.999, k
        T = f.reindex(columns=cols16).to_numpy(np.float32)
        df["prob_ecg_only"] = sig(lo)
        df["prob_tabular16"] = M["tab16"].predict_proba(T)[:, 1]
        df["prob_fusion"] = M["fusion784"].predict_proba(np.concatenate([E, T], 1))[:, 1]
        df["prob_fusion_777"] = M["fusion777"].predict_proba(
            np.concatenate([E, f.reindex(columns=cols777).to_numpy(np.float32)], 1))[:, 1]
        df["prob_fusion_labs"] = M["fusion792"].predict_proba(
            np.concatenate([E, f.reindex(columns=colsL).to_numpy(np.float32)], 1))[:, 1]
        if "prob_tabular14" in df.columns:
            df["prob_tabular14"] = M["tab14"].predict_proba(f.reindex(columns=cols14).to_numpy(np.float32))[:, 1]
        d0, d1 = CANON / "outputs" / hd_dir[k], CANON / "outputs" / f"{hd_dir[k]}_cov2015"
        assert np.array_equal(np.load(d0 / "targets.npy").astype(int), df["y_true"].to_numpy(int)), k
        df["prob_ecg_only_heedb"] = np.load(d0 / "prob_ecg_only.npy")
        df["prob_tabular16_heedb"] = np.load(d1 / "prob_tabular16.npy")
        df["prob_fusion_heedb"] = np.load(d1 / "prob_fusion784.npy")
        df["prob_fusion_777_heedb"] = np.nan
        df = df.drop(columns=[c for c in ("prob_tabular31", "prob_tabular19") if c in df.columns])
        if k == "Heidelberg":
            df = df[UKHD_MASK].reset_index(drop=True)
        if k == "Emory":
            df = df[EUH_MASK].reset_index(drop=True)
        R2[k] = df
        log(f"{k}: n={len(df):,} MIMIC v3 ECG {roc_auc_score(df.y_true, df.prob_ecg_only):.4f} "
            f"fusion {roc_auc_score(df.y_true, df.prob_fusion):.4f}")
    rd = V3 / "outputs/eval6full_mimic_rebuild"
    pd.to_pickle(R2, rd / "results_dfs.pkl")

    # ---- SHAP inputs and models
    names = {"fusion784": [f"emb_{i}" for i in range(768)] + cols16,
             "fusion777": [f"emb_{i}" for i in range(768)] + cols777,
             "fusion792": [f"emb_{i}" for i in range(768)] + colsL}
    for d in (rd, V3 / "outputs/eval6full_mimic"):
        joblib.dump(M["fusion784"], d / "fusion_model_mimic.pkl")
        joblib.dump(M["fusion777"], d / "fusion_model_mimic_777.pkl")
        joblib.dump(M["fusion792"], d / "fusion_model_mimic_labs.pkl")
        for a, f in (("fusion784", ""), ("fusion777", "_777"), ("fusion792", "_labs")):
            np.savez_compressed(d / f"X_fusion_mimic{f}_test.npz", X=X[a][te], feature_names=names[a])

    # ---- validation predictions for calibrate_all_arms
    np.savez_compressed(V3 / "outputs/eval6_mimic/calib_mimic.npz",
                        val_prob_777=P["fusion784"]["val"], val_prob_785=P["fusion792"]["val"],
                        val_prob_core777=P["fusion777"]["val"], val_y=y[va],
                        test_prob_777=P["fusion784"]["test"], test_prob_785=P["fusion792"]["test"],
                        test_prob_core777=P["fusion777"]["test"], test_y=y[te])
    for mid, k in (("mimic_fusion784", "fusion784"), ("mimic_fusion777", "fusion777")):
        np.savez_compressed(V3 / "outputs/fusion_val" / f"{mid}.npz", pred=P[k]["val"], label=y[va])
    for p in (CANON / "outputs/fusion_val").iterdir():
        if p.name.startswith("heedb_"):
            link(p, V3 / "outputs/fusion_val" / p.name)
    tv = V3 / "outputs/tripod_variants"
    for p in (CANON / "outputs/tripod_variants").iterdir():
        if p.name not in ("mimic_tabular16", "mimic_tabular14"):
            link(p, tv / p.name)
    for sub, k, cols in (("mimic_tabular16", "tab16", cols16), ("mimic_tabular14", "tab14", cols14)):
        d = tv / sub
        d.mkdir()
        joblib.dump(M[k], d / "model.pkl")
        for s, msk in (("train", tr), ("val", va), ("test", te)):
            np.save(d / f"{s}_preds.npy", P[k][s])
            np.save(d / f"{s}_labels.npy", y[msk])
        (d / "feature_names.json").write_text(json.dumps(cols, indent=2))
        (d / "results.json").write_text(json.dumps({"n_features": len(cols), "auroc_test": au[k],
                                                    "features": "prior_mi-fixed (I25.2), cohort v3"}, indent=2))
    # ECG-only validation logits (+ targets) for the ECG-only calibration map
    gi = V3 / "outputs/mimic_gpu4_internal"
    for nm, arr in (("outputs_val", lg["val"][0].astype(np.float32)), ("targets_val", lg["val"][1].astype(np.float32))):
        arr.tofile(gi / f"{nm}.npy")
        pickle.dump({"dtype": str(arr.dtype), "shape": arr.shape}, open(gi / f"{nm}_header.pkl", "wb"))
    assert np.array_equal(blob(gi / "targets_val.npy").astype(int), y[va])

    # ---- v3 df_memmap (row-aligned cohort list) and ICD features (same rows/order)
    D = pd.read_pickle(CANON / "data/mimic_mace_memmap/df_memmap.pkl")
    Dv = D.iloc[K.memmap_index.to_numpy()].reset_index(drop=True).copy()
    assert (Dv.sample_id.values == K.sample_id.values).all() and (Dv.split.values == K.split.values).all()
    Dv["mace"] = y
    pd.to_pickle(Dv, V3 / "data/mimic_mace_memmap/df_memmap.pkl")
    ic = pd.read_csv(icd_new).set_index(["split", "sample_id"]).loc[list(zip(K.split, K.sample_id))].reset_index()
    ic = ic[["sample_id", "split"] + [c for c in ic.columns if c not in ("sample_id", "split")]]
    ic.to_csv(V3 / "outputs/xgb_multimodal_365d/icd_features.csv", index=False)
    for p in (CANON / "outputs/xgb_multimodal_365d").iterdir():
        if p.name != "icd_features.csv":
            link(p, V3 / "outputs/xgb_multimodal_365d" / p.name)

    # ---- MIMIC-backbone external score dirs (decision curves, subgroups, calibration figure)
    for k, (name, mask) in {"DZHK": ("dzhk_external_fusion784", None), "Emory": ("emory_external_fusion784", EUH_MASK),
                            "Heidelberg": ("heidelberg_external_fusion784_ecglevel", UKHD_MASK)}.items():
        f = R2[k]
        out = V3 / "outputs" / name
        arrs = {"targets": f.y_true.to_numpy(), "prob_ecg_only": f.prob_ecg_only.to_numpy(),
                "prob_fusion784": f.prob_fusion.to_numpy(), "prob_tabular16": f.prob_tabular16.to_numpy()}
        for a, v in arrs.items():
            np.save(out / f"{a}.npy", v)
        (out / "external_fusion_results.json").write_text(json.dumps(
            {"source": "build_final_v3_tree.py (MIMIC v3 ECG model + v3 LightGBM arms)", "ukhd_mask_v3": mask is not None,
             "n": int(len(f)), "auroc_fusion": round(float(roc_auc_score(f.y_true, f.prob_fusion)), 4)}, indent=2))

    # ---- patient ids, row-aligned with every evaluation array (patient_ids.py):
    #      patient-clustered bootstrap CIs and the patient-level MACE row of Table 1
    pid = V3 / "outputs/patient_ids"
    pid.mkdir(exist_ok=True)
    np.save(pid / "MIMIC.npy", Kt.subject_id.to_numpy(np.int64))
    hm = pd.read_csv(CANON / "heedb_v5/data/heedb_fairseq_full/test_metadata.csv", usecols=["BDSPPatientID", "mace_1yr"])
    assert np.array_equal(hm.mace_1yr.to_numpy(int), np.load(CANON / "outputs/heedb_full12_eval/preds_test.npz")["y"].astype(int))
    np.save(pid / "HEEDB full.npy", hm.BDSPPatientID.to_numpy(np.int64))
    np.save(pid / "DZHK.npy", np.arange(len(R2["DZHK"]), dtype=np.int64))       # one ECG per participant
    u = pd.read_csv(CANON / "outputs/followup_check/ukhd_mask_v3.csv")
    u = u[u.keep_v3].reset_index(drop=True)
    assert np.array_equal(u.label.to_numpy(int), R2["Heidelberg"].y_true.to_numpy(int))
    np.save(pid / "Heidelberg.npy", u.pid.to_numpy(np.int64))
    import io
    import subprocess
    em = pd.read_csv(io.BytesIO(subprocess.run(
        ["unsquashfs", "-cat", str(CANON / "archives/emory_external_eval_raw.sqsh"), "test_metadata.csv"],
        capture_output=True, check=True).stdout), usecols=["BDSPPatientID", "mace_1yr"])
    em = em[EUH_MASK].reset_index(drop=True)
    assert np.array_equal(em.mace_1yr.to_numpy(int), R2["Emory"].y_true.to_numpy(int))
    eid = em.BDSPPatientID.to_numpy(float)
    miss = np.isnan(eid)                              # no patient id: each row its own cluster
    eid = np.where(miss, -(np.arange(len(eid)) + 1), eid).astype(np.int64)
    np.save(pid / "Emory.npy", eid)
    (pid / "README.txt").write_text(
        "One patient id per evaluation row, same order as the arrays/frames of each cohort.\n"
        f"Emory: {int(miss.sum()):,} rows without BDSPPatientID get unique negative ids (singletons).\n")
    log(f"patient ids written ({int(miss.sum()):,} HEEDB-EUH rows without an id)")

    # ---- sizes / values of record for build_table1, figures, paper assets, SHAP guard
    sizes = {"analysis_size": {"MIMIC": [int(te.sum()), int(Kt.subject_id.nunique()), int(y[te].sum())],
                               "DZHK": [995, 995, 47],
                               "Heidelberg": [int(len(R2["Heidelberg"])), None, int(R2["Heidelberg"].y_true.sum())]},
             "whole_size": {"MIMIC": [int(len(K)), int(K.subject_id.nunique())]},
             "expected_auroc": {"MIMIC": au["fusion784"]}}
    u = json.loads((CANON / "outputs/followup_check/ukhd_mask_v3.json").read_text())
    assert u["n_v3"] == sizes["analysis_size"]["Heidelberg"][0] and u["mace_v3"] == sizes["analysis_size"]["Heidelberg"][2]
    sizes["analysis_size"]["Heidelberg"][1] = u["patients_v3"]
    sizes["whole_size"]["Heidelberg"] = sizes["analysis_size"]["Heidelberg"][:2]
    ej = json.loads((CANON / "outputs/followup_check/euh_mask_v3.json").read_text())
    assert ej["n_v3"] == len(R2["Emory"]) and ej["mace_v3"] == int(R2["Emory"].y_true.sum())
    sizes["analysis_size"]["Emory"] = [ej["n_v3"], ej["patients_v3"], ej["mace_v3"]]
    sizes["whole_size"]["Emory"] = [ej["n_v3"], ej["patients_v3"]]
    (V3 / "cohort_sizes.json").write_text(json.dumps(sizes, indent=2))
    (V3 / "outputs/mimic_v3_models.json").write_text(json.dumps({"test_auroc": au, "sources": src}, indent=2))
    log(f"MIMIC side done; sizes {sizes}")
    return au


def main() -> None:
    global V3
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=V3)
    ap.add_argument("--dryrun_gpu4", action="store_true")
    a = ap.parse_args()
    if a.dryrun_gpu4 and a.out == CANON / "results/final_v3":
        ap.error("a dry run must not write into results/final_v3 -- pass --out")
    V3 = a.out
    skeleton()
    heedb_side()
    mimic_side(a.dryrun_gpu4)
    (V3 / "README_FINAL_V3.md").write_text(__doc__)
    bad = [str(Path(dp) / n) for dp, dn, fn in os.walk(V3, followlinks=False) for n in dn + fn
           if (Path(dp) / n).is_symlink() and not (Path(dp) / n).exists()]
    if bad:
        raise SystemExit(f"dangling links: {bad[:5]}")
    log(f"final_v3 tree ready at {V3}")


if __name__ == "__main__":
    main()
