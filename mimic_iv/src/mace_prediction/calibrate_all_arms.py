#!/usr/bin/env python3
"""calibrate_all_arms.py — post-hoc probability calibration for every reported arm.

Why
---
The LightGBM arms are trained with `class_weight`/`scale_pos_weight` balancing, which
inflates predicted risk by ~3x (e.g. MIMIC Fusion 784: mean predicted 0.3674 vs
observed 12.51%). Discrimination metrics (AUROC, AUPRC, C-index, DeLong, subgroups,
DCA, confusion matrices) are rank-based and therefore INVARIANT to this — but Brier
scores and reliability curves are not, and are currently dominated by the base-rate
distortion rather than by real calibration error.

Method
------
Fit a monotone post-hoc map on the **validation** split, apply it to **test**:

  * isotonic regression  (primary — non-parametric, monotone)
  * Platt scaling        (logistic on the logit — sensitivity analysis)

Both are fit on val; the one with the lower **validation** Brier is reported as
primary, the other is reported alongside. Test labels are never used for fitting.

External cohorts have no validation split, so they inherit the map of the model
deployed into them: MIMIC-trained arms use the MIMIC val-fit map, HEEDB-trained arms
use the HEEDB val-fit map. This is the honest zero-shot deployment scenario and is
recorded per row as `map_source`.

CRITICAL — legacy key names
---------------------------
`outputs/eval6_{side}/calib_{side}.npz` stores validation predictions under legacy
keys that are OFF BY ONE ARM. Verified empirically (arrays byte-identical to their
true counterparts in `results_dfs.pkl`):

    test_prob_777      == prob_fusion        -> this is the    784  arm
    test_prob_785      == prob_fusion_labs   -> this is the    792  arm
    test_prob_core777  == prob_fusion_777    -> this is the    777  arm

`LEGACY_KEYS` below encodes the corrected mapping. An earlier script
(`calibrate_fusion_models.py`) trusted the names literally and so labelled the 784
map "Fusion (777)" and the 792 map "Fusion + labs (785)" in
`outputs/calibration/calibration_summary.json`. The arithmetic there was right; only
the labels were wrong. This script leaves that directory untouched.

Inputs
------
    outputs/eval6full_{mimic,heedb}/results_dfs.pkl      test predictions + labels
    outputs/eval6_{mimic,heedb}/calib_{side}.npz         val preds (fusion arms)
    outputs/tripod_variants/{model}/val_preds.npy        val preds (tabular/fusion777)

Outputs (--out_dir, default outputs/calibration_v2)
------
    summary.json                     per (cohort, arm): raw + calibrated Brier, ratios
    maps/{model_id}.joblib           the fitted isotonic + Platt maps
    calibrated_{side}_{cohort}.npz   calibrated test probabilities per arm
"""
from __future__ import annotations

import os

import argparse
import json
import pickle
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

ROOT = Path(os.environ.get("MACE_ROOT", "/prj/acribis/ecg_mace_prediction"))  # MACE_ROOT: shadow tree (final_v2)
sys.path.insert(0, str(ROOT / "mimic_iv/src/mace_prediction"))

# Single source of truth for arm names, in a dependency-free module. The ECG-only
# label depends on the side AND the cohort (external panels use prob_ecg_only for the
# MIMIC-trained backbone on both builds), so the calibration summary MUST use the same
# resolver as binary_evaluation.py or Task 4 would look up a label that does not exist.
# Importing binary_evaluation here would drag in matplotlib/dcurves/sksurv/lifelines.
from arm_registry import resolve_label  # noqa: E402

EPS = 1e-6

# ---------------------------------------------------------------------------
# Corrected legacy key mapping. See module docstring — the npz key names lie.
# ---------------------------------------------------------------------------
LEGACY_KEYS = {
    "mimic_fusion784": "val_prob_777",       # actually the 784 model
    "mimic_fusion792": "val_prob_785",       # actually the 792 model
    "mimic_fusion777": "val_prob_core777",   # actually the 777 model
    "heedb_fusion784": "val_prob_777",       # HEEDB's own 784 model
}

# model_id -> (val_preds_path, val_labels_path) for the tripod_variants artifacts
VARIANT_MODELS = {
    "mimic_tab31": "mimic_tabular31",
    "mimic_tab19": "mimic_tabular19",
    "mimic_tab16": "mimic_tabular16",
    "heedb_tab16": "heedb_tabular16",
    "heedb_tab9": "heedb_tabular9",
    "heedb_fusion777": "heedb_fusion777",
}

# HEEDB ECG-only head. This is the ONE arm whose validation logits had to be produced
# explicitly (slurm_scripts/mace_prediction/run_eval_heedb_val_rawnorm.sh), because
# outputs/heedb_v5_rawnorm_internal/ held only test logits. Same checkpoint, data dir,
# config and batch size as the test run, with valid_subset=val.
# MIMIC ECG-only is the same situation and has its own equivalent script
# (run_eval_mimic_gpu4_val.sh -> outputs/mimic_gpu4_internal/outputs_val.npy).
# MIMIC ECG-only is close to calibrated already (1.09x), but producing the map makes the
# calibration table uniform instead of carrying a documented exception.
ECG_VAL = {
    # HEEDB val labels: `heedb_v5/data/heedb_fairseq_raw/` has been archived into
    # archives/heedb_fairseq_raw5s.sqsh, so the standalone val_labels/y.npy is not
    # on disk. Pass None and let the loader read `targets_val.npy` from the same
    # hydra_validate call that produced outputs_val.npy — identical row order,
    # exactly as done for MIMIC below.
    "heedb_ecg": (ROOT / "outputs/heedb_v5_rawnorm_internal/outputs_val.npy",
                  None),
    "mimic_ecg": (ROOT / "outputs/mimic_gpu4_internal/outputs_val.npy",
                  None),   # MIMIC val labels come from the sqsh mount; see below
}

# (arm column in results_dfs, model_id providing the calibration map, map_source)
# model_id None => no validation predictions exist; the arm is reported raw.
ARM_SPEC = {
    "MIMIC": [
        ("prob_ecg_only", "mimic_ecg", "MIMIC val"),
        ("prob_tabular31", "mimic_tab31", "MIMIC val"),
        ("prob_tabular19", "mimic_tab19", "MIMIC val"),
        ("prob_tabular16", "mimic_tab16", "MIMIC val"),
        ("prob_fusion", "mimic_fusion784", "MIMIC val"),
        ("prob_fusion_labs", "mimic_fusion792", "MIMIC val"),
        ("prob_fusion_777", "mimic_fusion777", "MIMIC val"),
    ],
    "HEEDB": [
        ("prob_ecg_only", "heedb_ecg", "HEEDB val"),
        ("prob_tabular_heedb16", "heedb_tab16", "HEEDB val"),
        ("prob_tabular_heedb9", "heedb_tab9", "HEEDB val"),
        ("prob_fusion", "heedb_fusion784", "HEEDB val"),
        ("prob_fusion_777", "heedb_fusion777", "HEEDB val"),
    ],
    # External cohorts: two backbones side by side. MIMIC-trained arms inherit the
    # MIMIC map, HEEDB-trained arms the HEEDB map. `prob_ecg_only` is the MIMIC-trained
    # backbone on BOTH builds (verified byte-identical), so it uses the MIMIC map here
    # exactly as it does internally.
    "EXTERNAL": [
        ("prob_ecg_only", "mimic_ecg", "MIMIC val"),
        ("prob_ecg_only_heedb", "heedb_ecg", "HEEDB val"),
        ("prob_tabular16", "mimic_tab16", "MIMIC val"),
        ("prob_tabular16_heedb", "heedb_tab16", "HEEDB val"),
        ("prob_fusion", "mimic_fusion784", "MIMIC val"),
        ("prob_fusion_heedb", "heedb_fusion784", "HEEDB val"),
        ("prob_fusion_777", "mimic_fusion777", "MIMIC val"),
        ("prob_fusion_777_heedb", "heedb_fusion777", "HEEDB val"),
    ],
}

ARM_LABELS = {
    "prob_ecg_only": "ECG-only (MIMIC-GPU4)",
    "prob_ecg_only_heedb": "ECG-only (HEEDB-v5)",
    "prob_tabular31": "Tabular-only (31, +labs)",
    "prob_tabular19": "Tabular-only (19, no labs)",
    "prob_tabular16": "Tabular-only (16, deploy)",
    "prob_tabular16_heedb": "Tabular-only (16, HEEDB)",
    "prob_tabular_heedb16": "Tabular-only (HEEDB 16)",
    "prob_tabular_heedb9": "Tabular-only (HEEDB 7-ICD)",
    "prob_fusion": "Fusion (784)",
    "prob_fusion_heedb": "Fusion (784, HEEDB)",
    "prob_fusion_777": "Fusion 7-ICD (777)",
    "prob_fusion_777_heedb": "Fusion 7-ICD (777, HEEDB)",
    "prob_fusion_labs": "Fusion + labs (792)",
}


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def load_fairseq_logits(path: Path) -> np.ndarray:
    """Read a fairseq MemmapReader artifact: raw .npy + sibling *_header.pkl.

    These files are NOT loadable with np.load() — they are raw float32 bytes with the
    dtype/shape in a separate header pickle.
    """
    with open(str(path).replace(".npy", "_header.pkl"), "rb") as f:
        h = pickle.load(f)
    return np.fromfile(path, dtype=np.dtype(h.get("dtype", "float32"))).reshape(
        h["shape"]).reshape(-1)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(x, float)))


def fit_map(val_p: np.ndarray, val_y: np.ndarray) -> dict:
    """Fit isotonic + Platt on validation; pick by validation Brier."""
    val_p = np.asarray(val_p, float)
    val_y = np.asarray(val_y, int)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(val_p, val_y)
    platt = LogisticRegression(solver="lbfgs", max_iter=1000)
    platt.fit(_logit(val_p).reshape(-1, 1), val_y)

    b = {
        "isotonic": float(brier_score_loss(val_y, iso.predict(val_p))),
        "platt": float(brier_score_loss(
            val_y, platt.predict_proba(_logit(val_p).reshape(-1, 1))[:, 1])),
        "uncalibrated": float(brier_score_loss(val_y, val_p)),
    }
    chosen = min(("isotonic", "platt"), key=lambda k: b[k])
    return {"isotonic": iso, "platt": platt, "chosen": chosen,
            "val_brier": {k: round(v, 5) for k, v in b.items()},
            "n_val": int(len(val_y))}


def apply_map(m: dict, test_p: np.ndarray, which: str | None = None) -> np.ndarray:
    """Apply the chosen (or a named) calibration map to test probabilities."""
    which = which or m["chosen"]
    test_p = np.asarray(test_p, float)
    if which == "isotonic":
        return m["isotonic"].predict(test_p)
    return m["platt"].predict_proba(_logit(test_p).reshape(-1, 1))[:, 1]


def load_val_sources(side: str) -> dict:
    """Build {model_id: (val_p, val_y)} for one side of the evaluation."""
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    calib = ROOT / f"outputs/eval6_{side.lower()}/calib_{side.lower()}.npz"
    if calib.exists():
        d = np.load(calib)
        for model_id, key in LEGACY_KEYS.items():
            if not model_id.startswith(side.lower()):
                continue
            if key in d.files:
                out[model_id] = (d[key], d["val_y"])
    for model_id, subdir in VARIANT_MODELS.items():
        if not model_id.startswith(side.lower()):
            continue
        vp = ROOT / f"outputs/tripod_variants/{subdir}/val_preds.npy"
        vl = ROOT / f"outputs/tripod_variants/{subdir}/val_labels.npy"
        if vp.exists() and vl.exists():
            out[model_id] = (np.load(vp).ravel().astype(float),
                             np.load(vl).ravel().astype(int))
    # Fusion arms: validation predictions do not ship with the models, so they are
    # re-scored on the validation split by make_fusion_val_preds.py. Without this
    # block every fusion arm was reported "RAW ONLY", i.e. the paper's primary
    # model carried no calibration map at all.
    for model_id in ("mimic_fusion784", "mimic_fusion777",
                     "heedb_fusion784", "heedb_fusion777"):
        if not model_id.startswith(side.lower()):
            continue
        f = ROOT / f"outputs/fusion_val/{model_id}.npz"
        if f.exists():
            z = np.load(f)
            out[model_id] = (z["pred"].ravel().astype(float),
                             z["label"].ravel().astype(int))
    # ECG-only head(s): fairseq logits -> probabilities, so the map is fit in the same
    # space as the test column (which is sigmoid(logits)).
    for model_id, (lp, yl) in ECG_VAL.items():
        if not model_id.startswith(side.lower()):
            continue
        if not lp.exists():
            print(f"  NOTE {model_id}: val logits not found ({lp}) — run the matching "
                  f"val-inference script")
            continue
        if yl is not None:
            vy = np.load(yl).ravel().astype(int)
        else:
            # MIMIC: the val label array mirrors the run's task.label_file, so read it
            # from the paired targets_val.npy that the same job wrote. Both come from
            # one hydra_validate call, so the row order is guaranteed to match.
            tv = lp.parent / "targets_val.npy"
            if not tv.exists():
                print(f"  NOTE {model_id}: neither {yl} nor {tv} found")
                continue
            vy = load_fairseq_logits(tv).ravel().astype(int)
        vp = _sigmoid(load_fairseq_logits(lp))
        if len(vp) != len(vy):
            print(f"  NOTE {model_id}: val preds {len(vp)} != labels {len(vy)} — skipped")
            continue
        out[model_id] = (vp, vy)
    return out


def verify_variant_pairing(df: pd.DataFrame, col: str, subdir: str) -> None:
    """Assert the variant's saved test_preds are what the evaluation actually used.

    Guards against fitting a map on val predictions from a *different* training run
    than the test predictions being corrected — which would silently mis-calibrate.
    """
    tp = ROOT / f"outputs/tripod_variants/{subdir}/test_preds.npy"
    if not tp.exists() or col not in df.columns:
        return
    a = np.load(tp).ravel().astype(float)
    b = df[col].to_numpy(float)
    if a.shape != b.shape:
        # Expected for external cohorts: the variant's saved test_preds are for the
        # model's own internal cohort, so there is nothing to cross-check here.
        return
    if not np.allclose(a, b, atol=1e-9):
        raise SystemExit(f"FATAL: {subdir}/test_preds.npy != results_dfs['{col}']; "
                         f"val and test preds are not from the same run.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=Path, default=ROOT / "outputs/calibration_v2")
    ap.add_argument("--results_suffix", default="",
                    help="suffix on the results dir, e.g. _rebuild. Default '' reads "
                         "outputs/eval6full_{mimic,heedb}/, which still carries the "
                         "superseded Heidelberg cohort (n=2,464) and pre-fix external "
                         "columns. Use _rebuild for anything reported.")
    args = ap.parse_args()
    out = args.out_dir
    (out / "maps").mkdir(parents=True, exist_ok=True)

    summary: dict[str, dict] = {}

    # ---- fit maps from BOTH sides up front ----
    # External cohorts mix MIMIC-trained and HEEDB-trained arms side by side, so a
    # per-side map dict would leave half of every external panel uncalibrated
    # (MIMIC-trained arms are only in ARM_SPEC["EXTERNAL"], not ARM_SPEC["MIMIC"]).
    maps: dict[str, dict] = {}
    print("=== fitting calibration maps on validation splits ===")
    for fit_side in ("MIMIC", "HEEDB"):
        for model_id, (vp, vy) in sorted(load_val_sources(fit_side).items()):
            if model_id in maps:
                continue
            m = fit_map(vp, vy)
            maps[model_id] = m
            print(f"  fit {model_id:<20} n_val={m['n_val']:>7,}  "
                  f"chose={m['chosen']:<9} val Brier "
                  f"{m['val_brier']['uncalibrated']:.5f} -> {m['val_brier'][m['chosen']]:.5f}")
            joblib.dump({"isotonic": m["isotonic"], "platt": m["platt"],
                         "chosen": m["chosen"], "val_brier": m["val_brier"]},
                        out / "maps" / f"{model_id}.joblib")
    print(f"  fitted {len(maps)} maps: {', '.join(sorted(maps))}")

    for side in ("MIMIC", "HEEDB"):
        rdf = ROOT / f"outputs/eval6full_{side.lower()}{args.results_suffix}/results_dfs.pkl"
        if not rdf.exists():
            print(f"skip {side}: no {rdf}")
            continue
        results = pd.read_pickle(rdf)
        print(f"\n=== {side} side  ({rdf.parent.name}) ===")

        # ---- apply per cohort ----
        for cohort, df in results.items():
            spec = ARM_SPEC["EXTERNAL"] if cohort not in ("MIMIC", "HEEDB") else ARM_SPEC[cohort]
            y = df["y_true"].to_numpy(int)
            prev = float(y.mean())
            rows: dict[str, dict] = {}
            arrays: dict[str, np.ndarray] = {"y_true": y}

            for col, model_id, map_source in spec:
                if col not in df.columns:
                    continue
                p = df[col].to_numpy(float)
                if np.isnan(p).all():
                    continue
                if model_id is not None:
                    verify_variant_pairing(df, col, VARIANT_MODELS.get(model_id, ""))
                # Same resolver as binary_evaluation.py, so summary.json keys are
                # exactly the `model` names Task 4 looks up.
                label = resolve_label(side, col, cohort)

                if model_id is None or model_id not in maps:
                    rows[label] = {
                        "source_col": col, "model_id": model_id,
                        "calibrated": False, "map_source": None,
                        "brier_raw": round(float(brier_score_loss(y, p)), 5),
                        "mean_pred_raw": round(float(p.mean()), 4),
                        "pred_obs_ratio_raw": round(float(p.mean() / max(prev, EPS)), 3),
                    }
                    continue

                m = maps[model_id]
                iso_p = apply_map(m, p, "isotonic")
                plt_p = apply_map(m, p, "platt")
                chosen_p = apply_map(m, p)
                arrays[f"{col}__isotonic"] = iso_p
                arrays[f"{col}__platt"] = plt_p
                arrays[f"{col}__calibrated"] = chosen_p
                rows[label] = {
                    "source_col": col, "model_id": model_id, "calibrated": True,
                    "map_source": map_source, "chosen": m["chosen"],
                    "val_brier": m["val_brier"],
                    "brier_raw": round(float(brier_score_loss(y, p)), 5),
                    "brier_isotonic": round(float(brier_score_loss(y, iso_p)), 5),
                    "brier_platt": round(float(brier_score_loss(y, plt_p)), 5),
                    "brier_calibrated": round(float(brier_score_loss(y, chosen_p)), 5),
                    "mean_pred_raw": round(float(p.mean()), 4),
                    "mean_pred_calibrated": round(float(chosen_p.mean()), 4),
                    "pred_obs_ratio_raw": round(float(p.mean() / max(prev, EPS)), 3),
                    "pred_obs_ratio_calibrated": round(
                        float(chosen_p.mean() / max(prev, EPS)), 3),
                }

            summary[cohort] = {"n": int(len(df)), "observed_risk": round(prev, 4),
                               "arms": rows}
            np.savez_compressed(out / f"calibrated_{side.lower()}_{cohort.lower()}.npz",
                                **arrays)

            print(f"  --- {cohort} (n={len(df):,}, observed {prev:.4f}) ---")
            for label, r in rows.items():
                if not r["calibrated"]:
                    print(f"    {label:<30} RAW ONLY  Brier={r['brier_raw']:.5f}  "
                          f"ratio={r['pred_obs_ratio_raw']:.2f}x")
                else:
                    print(f"    {label:<30} Brier {r['brier_raw']:.5f} -> "
                          f"{r['brier_calibrated']:.5f} ({r['chosen']})   "
                          f"ratio {r['pred_obs_ratio_raw']:.2f}x -> "
                          f"{r['pred_obs_ratio_calibrated']:.2f}x")

    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {out / 'summary.json'}")
    print(f"Saved fitted maps -> {out / 'maps'}/")

    # ---- report arms that could not be calibrated ----
    missing = sorted({r["source_col"] for c in summary.values()
                      for r in c["arms"].values() if not r["calibrated"]})
    if missing:
        print("\nNo validation predictions — reported raw:")
        for col in missing:
            print(f"  {ARM_LABELS.get(col, col)}  ({col})")

if __name__ == "__main__":
    main()
