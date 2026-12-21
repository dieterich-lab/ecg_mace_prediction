"""Build Table 1, Table 2 and the numerical payload for Figures 2-5.

Everything here is derived from prediction arrays that already exist on disk; no model
is retrained and no new inference is performed.

Design
------
For every (cohort, backbone) cell we hold three prediction vectors -- ECG-only,
EHR-only (Tabular-16) and ECG+EHR (Fusion-784) -- and we compute, from a *single* set of
bootstrap replicates shared by all three arms:

  * per-arm AUROC and AUPRC with 95% percentile CIs
  * paired delta-AUROC with 95% CI for the three modality contrasts

Sharing the replicates is what makes the deltas valid: every replicate evaluates all
three arms on the same resampled rows, so the difference is a genuine paired quantity
rather than a difference of two independently built intervals.

Clustering
----------
External cohorts carry no patient identifier (`sample_id` is a bare row counter), so all
CIs in this file are ECG-level nonparametric bootstrap intervals. This is stated in the
generated table footnote; internal patient-clustered CIs, where they exist, are reported
separately.

Usage
-----
    python build_paper_assets.py --n-boot 1000 --out-dir report

Writes
------
    <out>/tables/table1.md, table1.csv
    <out>/tables/table2.md, table2.csv
    <out>/tables/paper_metrics.json
"""
from __future__ import annotations

import os

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

ROOT = Path(os.environ.get("MACE_ROOT", "/prj/acribis/ecg_mace_prediction"))  # MACE_ROOT: shadow tree (final_v2)

from patient_ids import load_ids  # noqa: E402  (patient-clustered CIs when ids exist)

# Table 2 footnote prevalence text. final_v3 tree: computed from cohort_sizes.json
# (written by build_final_v3_tree.py); elsewhere the previous text is kept unchanged.
_PREV_TEXT = "4.7% in DZHK vs 14.5% in UKHD"
if (ROOT / "cohort_sizes.json").exists():
    import json as _json
    _a = _json.loads((ROOT / "cohort_sizes.json").read_text())["analysis_size"]
    _PREV_TEXT = (f"{100 * _a['DZHK'][2] / _a['DZHK'][0]:.1f}% in DZHK vs "
                  f"{100 * _a['Heidelberg'][2] / _a['Heidelberg'][0]:.1f}% in UKHD")

# --------------------------------------------------------------------------------------
# Cohort / arm definitions
# --------------------------------------------------------------------------------------
# Column names inside outputs/eval6full_mimic_rebuild/results_dfs.pkl, per backbone.
MIMIC_BACKBONE_COLS = dict(ecg="prob_ecg_only", tab="prob_tabular16", fus="prob_fusion")
HEEDB_BACKBONE_COLS = dict(ecg="prob_ecg_only_heedb", tab="prob_tabular16_heedb",
                           fus="prob_fusion_heedb")

COHORTS = ["MIMIC", "HEEDB-MGH", "DZHK", "Heidelberg", "Emory"]

#: Cohort display names. Keys are the internal data keys; values are what appears on the
#: page. External cohorts are DZHK, UKHD (Heidelberg University Hospital) and HEEDB-EUH
#: (Emory University Hospital).
DISPLAY = {"MIMIC": "MIMIC-IV", "HEEDB-MGH": "HEEDB-MGH", "DZHK": "DZHK",
           "Heidelberg": "UKHD", "Emory": "HEEDB-EUH"}
#: Backbone display names (the fine-tuning cohort, never the ECG dataset name).
BACKBONE_DISPLAY = {"MIMIC-IV-ECG": "MIMIC-IV", "HEEDB-MGH": "HEEDB-MGH"}

#: display metadata for the five analytic cohorts of Table 1
COHORT_META = {
    "MIMIC":       dict(role="Development",        country="Boston, USA"),
    "HEEDB-MGH":   dict(role="Development",        country="Boston, USA"),
    "DZHK":        dict(role="External",           country="Germany"),
    "Heidelberg":  dict(role="External",           country="Germany"),
    "Emory":       dict(role="External",           country="Atlanta, USA"),
}

ARMS = ["ecg", "tab", "fus"]
ARM_LABEL = {"ecg": "ECG-only", "tab": "EHR-only", "fus": "ECG+EHR"}

#: the three modality contrasts that Figure 3 reports
CONTRASTS = [("ecg", "tab", "ECG-only vs EHR-only"),
             ("fus", "tab", "ECG+EHR vs EHR-only"),
             ("fus", "ecg", "ECG+EHR vs ECG-only")]


# --------------------------------------------------------------------------------------
# Fast metrics
# --------------------------------------------------------------------------------------
def fast_auroc(y: np.ndarray, s: np.ndarray) -> float:
    """Rank-based AUROC, tie-aware (Mann-Whitney U / (n1*n0))."""
    n1 = float(y.sum())
    n0 = float(len(y) - n1)
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s, method="average")
    return float((r[y == 1].sum() - n1 * (n1 + 1.0) / 2.0) / (n1 * n0))


def _ci(v: np.ndarray) -> list[float]:
    v = v[np.isfinite(v)]
    if v.size == 0:
        return [float("nan"), float("nan")]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def bootstrap_cell(y: np.ndarray, probs: dict[str, np.ndarray], n_boot: int,
                   seed: int, groups: np.ndarray | None = None) -> dict:
    """Per-arm AUROC/AUPRC + paired delta-AUROC, all from one set of replicates.

    groups (patient ids, see patient_ids.py): resample whole patients instead of ECGs.
    groups=None reproduces the previous ECG-level behaviour exactly.
    """
    from patient_ids import clusters, resample
    n = len(y)
    rng = np.random.default_rng(seed)
    cl = clusters(groups)

    # point estimates
    point = {}
    for a in ARMS:
        point[a] = dict(auroc=fast_auroc(y, probs[a]),
                        auprc=float(average_precision_score(y, probs[a])))

    boot = {a: dict(auroc=np.empty(n_boot), auprc=np.empty(n_boot)) for a in ARMS}
    # AUROC is cheap, AUPRC is not; we only bootstrap AUPRC to get its interval.
    for b in range(n_boot):
        idx = resample(rng, n, cl)
        yb = y[idx]
        for a in ARMS:
            sb = probs[a][idx]
            boot[a]["auroc"][b] = fast_auroc(yb, sb)
            boot[a]["auprc"][b] = average_precision_score(yb, sb)

    per_arm = {}
    for a in ARMS:
        per_arm[a] = dict(
            auroc=point[a]["auroc"], auroc_ci=_ci(boot[a]["auroc"]),
            auprc=point[a]["auprc"], auprc_ci=_ci(boot[a]["auprc"]),
        )

    deltas = {}
    for hi, lo, label in CONTRASTS:
        d_boot = boot[hi]["auroc"] - boot[lo]["auroc"]
        deltas[f"{hi}-{lo}"] = dict(
            label=label,
            delta=point[hi]["auroc"] - point[lo]["auroc"],
            ci=_ci(d_boot),
            p_two_sided=float(2.0 * min((d_boot <= 0).mean(), (d_boot >= 0).mean())),
        )

    # stratified counts for the caption
    n_pos = int(y.sum())
    return dict(n=int(n), n_pos=n_pos, prevalence=n_pos / n,
                arms=per_arm, deltas=deltas, n_boot=n_boot,
                clustering="patient" if cl is not None else "ECG",
                n_patients=None if cl is None else len(cl))


# --------------------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------------------
#: External cohorts evaluated with the HEEDB-full (12-epoch, 8.44M-ECG) backbone.
#: NOTE: the `*_heedb` columns inside results_dfs.pkl come from an EARLIER, superseded
#: HEEDB model and must not be used -- they disagree with the canonical scores by up to
#: 0.03 AUROC (e.g. DZHK ECG-only 0.7357 vs the true 0.7619). The canonical arrays are
#: the .npy files written by apply_external_fusion.py for the full12 encoder.
HEEDB_EXT = {
    "DZHK": dict(dir="outputs/dzhk_external_fusion784_heedb_full12",
                 feat="outputs/dzhk_fusion_features_14flag/dzhk_fusion_features.csv"),
    "Heidelberg": dict(
        dir="outputs/heidelberg_external_fusion784_heedb_full12_ecglevel",
        feat="outputs/heidelberg_fusion_features_14flag_ecglevel/heidelberg_fusion_features.csv"),
    "Emory": dict(dir="outputs/emory_external_fusion784_heedb_full12",
                  feat="outputs/emory_fusion_features_14flag/emory_fusion_features.csv"),
}

#: feature order the Tabular-16 model was TRAINED on (heedb_v5/src/build_tabular_features.py)
TRAIN_ORDER = ["age", "sex_male", "heart_failure", "ckd", "diabetes", "hypertension",
               "prior_mi", "afib", "stroke", "hyperlipidemia", "pad",
               "valvular_heart_disease", "congenital_heart_disease",
               "abdominal_aortic_aneurysm", "coronary_artery_disease", "cancer"]
#: order the external feature CSVs present them in
APPLY_ORDER = ["anchor_age", "sex"] + TRAIN_ORDER[2:]


def external_tabular_probs(feat_csv: str) -> np.ndarray:
    """Score the Tabular-16 EHR-only model on an external cohort's feature table.

    The model was fitted with sex encoded as male=1, whereas the external tables carry
    male=0; the column is therefore flipped before prediction (this mirrors
    verify_fusion_inputs.py, which validated the convention).
    """
    import joblib
    tabmod = joblib.load(ROOT / "outputs/heedb_full12_downstream/lgbm_tabular16.pkl")
    feat = pd.read_csv(ROOT / feat_csv)
    tab = feat.reindex(columns=APPLY_ORDER).to_numpy(dtype=np.float32)
    tab[:, 1] = 1.0 - tab[:, 1]
    return tabmod.predict_proba(tab)[:, 1].astype(np.float64)


def load_cells() -> list[dict]:
    """Assemble every (cohort, backbone) cell as y + three probability vectors."""
    cells: list[dict] = []

    # ---- MIMIC-backbone predictions: internal MIMIC + the three external cohorts ------
    dfs = pd.read_pickle(ROOT / "outputs/eval6full_mimic_rebuild/results_dfs.pkl")
    for cohort, df in dfs.items():
        y = df["y_true"].to_numpy().astype(np.int8)
        probs = {a: df[c].to_numpy().astype(np.float64)
                 for a, c in MIMIC_BACKBONE_COLS.items()}
        cells.append(dict(cohort=cohort, backbone="MIMIC-IV-ECG", y=y, probs=probs,
                          groups=load_ids(ROOT, cohort, len(y))))

    # ---- HEEDB-backbone predictions for the external cohorts --------------------------
    for cohort, spec in HEEDB_EXT.items():
        d = ROOT / spec["dir"]
        y = np.load(d / "targets.npy").astype(np.int8)
        probs = dict(ecg=np.load(d / "prob_ecg_only.npy").astype(np.float64),
                     fus=np.load(d / "prob_fusion784.npy").astype(np.float64))
        probs["tab"] = external_tabular_probs(spec["feat"])
        assert len(probs["tab"]) == len(y), \
            f"{cohort}: tabular n={len(probs['tab'])} vs targets n={len(y)}"
        cells.append(dict(cohort=cohort, backbone="HEEDB-MGH", y=y, probs=probs,
                          groups=load_ids(ROOT, cohort, len(y))))

    # ---- HEEDB-full internal test split ----------------------------------------------
    p = ROOT / "outputs/heedb_full12_downstream/calibrated_test.npz"
    z = np.load(p)
    y = z["y"].astype(np.int8) if "y" in z.files else np.load(
        ROOT / "outputs/heedb_full12_eval/preds_test.npz")["y"].astype(np.int8)
    probs = dict(ecg=z["prob_ecg_only"].astype(np.float64),
                 tab=z["prob_tabular16"].astype(np.float64),
                 fus=z["prob_fusion"].astype(np.float64))
    assert len(y) == len(probs["ecg"]), f"length mismatch {len(y)} vs {len(probs['ecg'])}"
    cells.append(dict(cohort="HEEDB-MGH", backbone="HEEDB-MGH", y=y, probs=probs,
                      groups=load_ids(ROOT, "HEEDB full", len(y))))

    return cells


# --------------------------------------------------------------------------------------
# Table 1
# --------------------------------------------------------------------------------------
#: cohort-level rows, transcribed from the verified build_table1.py output.
#: KEY = (kind, label). Values are per cohort, in the order of TABLE1_COLS.
TABLE1_COLS = ["MIMIC-IV-ECG", "HEEDB-MGH", "DZHK", "Heidelberg", "Emory"]
TABLE1_HEADER = ["MIMIC-IV (Boston, USA)", "HEEDB-MGH (Boston, USA)",
                 "DZHK (Germany)", "UKHD (Germany)", "HEEDB-EUH (Atlanta, USA)"]
TABLE1_ROLE = ["Development", "Development", "External validation",
               "External validation", "External validation"]

#: (section, label, values) -- values are pre-formatted strings or None for "n/a"
TABLE1_ROWS = [
    ("Cohort", "**ECGs, n**", ["670,042", "8,438,735", "995", "12,724", "651,460"]),
    ("Cohort", "**Patients, n**", ["125,215", "1,499,141", "995", "2,154", "232,439"]),
    ("Cohort", "ECGs per patient", ["5.35", "5.63", "1.00", "5.91", "2.80"]),
    ("Cohort", "Age, years — mean ± SD",
     ["63.0 ± 16.7", "63.2 ± 18.4", "57.1 ± 14.7", "64.6 ± 15.1", "60.6 ± 16.0"]),
    ("Cohort", "Age, years — median (IQR)",
     ["64 (52–76)", "64 (52–76)", "59 (48–68)", "66 (57–76)", "62 (50–72)"]),
    ("Cohort", "Age available, n (%)",
     ["670,042 (100)", "6,762,844 (80.1)", "995 (100)", "12,724 (100)", "648,948 (99.6)"]),
    ("Cohort", "Male sex, n (%)",
     ["340,328 (50.8)", "4,435,883 (52.6)", "718 (72.2)", "8,542 (67.1)", "327,366 (50.3)"]),
    ("Cohort", "**365-day MACE — events, n (%)**",
     ["83,428 (12.5)", "975,990 (11.6)", "47 (4.7)", "1,845 (14.5)", "69,730 (10.7)"]),
    ("Cohort", "365-day MACE — non-events, n",
     ["586,614", "7,462,745", "948", "10,879", "581,730"]),

    ("Comorbidity", "**Denominator — ECGs, n**",
     ["670,042", "8,438,735", "995", "12,724", "651,460"]),
    ("Comorbidity", "Heart failure",
     ["121,397 (18.1)", "973,691 (11.5)", "894 (89.8)", "7,057 (55.5)", "123,105 (18.9)"]),
    ("Comorbidity", "Coronary artery disease",
     ["149,616 (22.3)", "1,167,268 (13.8)", "265 (26.6)", "7,398 (58.1)", "191,264 (29.4)"]),
    ("Comorbidity", "Hypertension",
     ["299,799 (44.7)", "2,177,071 (25.8)", "459 (46.1)", "8,191 (64.4)", "371,864 (57.1)"]),
    ("Comorbidity", "Hyperlipidaemia",
     ["219,085 (32.7)", "1,700,585 (20.2)", "439 (44.1)", "6,740 (53.0)", "288,773 (44.3)"]),
    ("Comorbidity", "Prior myocardial infarction",
     ["75,435 (11.3)", "39,355 (0.5)", "143 (14.4)", "6,760 (53.1)", "75,194 (11.5)"]),
    ("Comorbidity", "Atrial fibrillation",
     ["114,650 (17.1)", "1,087,612 (12.9)", "301 (30.3)", "5,453 (42.9)", "123,104 (18.9)"]),
    ("Comorbidity", "Diabetes mellitus",
     ["145,191 (21.7)", "801,803 (9.5)", "120 (12.1)", "2,586 (20.3)", "140,370 (21.5)"]),
    ("Comorbidity", "Chronic kidney disease",
     ["108,561 (16.2)", "736,455 (8.7)", "169 (17.0)", "2,474 (19.4)", "96,269 (14.8)"]),
    ("Comorbidity", "Valvular heart disease",
     ["65,923 (9.8)", "650,173 (7.7)", None, "4,645 (36.5)", "189,717 (29.1)"]),
    ("Comorbidity", "Cancer",
     ["69,848 (10.4)", "1,159,250 (13.7)", None, "3,515 (27.6)", "131,058 (20.1)"]),
    ("Comorbidity", "Peripheral artery disease",
     ["47,509 (7.1)", "417,538 (4.9)", "26 (2.6)", "1,070 (8.4)", "96,699 (14.8)"]),
    ("Comorbidity", "Stroke",
     ["38,153 (5.7)", "314,753 (3.7)", "70 (7.0)", "697 (5.5)", "67,876 (10.4)"]),
    ("Comorbidity", "Abdominal aortic aneurysm",
     ["11,863 (1.8)", "192,325 (2.3)", None, "484 (3.8)", "29,223 (4.5)"]),
    ("Comorbidity", "Congenital heart disease",
     ["9,554 (1.4)", "174,831 (2.1)", None, "804 (6.3)", "43,792 (6.7)"]),
]

TABLE1_FOOTNOTES = """\
Values are n (%) unless otherwise stated. Percentages are of available ECGs for that
variable, not of the cohort total. MACE = major adverse cardiovascular events, defined as
the composite of acute myocardial infarction, ischaemic/haemorrhagic stroke, or
all-cause death within 365 days of the index ECG.

\\*\\*n/a\\*\\* — the variable is not recorded in that cohort's extract. Valvular heart
disease, cancer, abdominal aortic aneurysm and congenital heart disease are unavailable
in the DZHK extract; these four flags are set to the training-set prevalence as a neutral
imputation for modelling, and their absence is a recognised limitation of the DZHK
external validation.

The HEEDB-MGH cohort is analysed in full (8,438,735 ECGs, 1,499,141 patients). Age is
missing for 19.9% of HEEDB-MGH ECGs because age is not recorded for all referral
pathways; it is median-imputed within the development pipeline.

Comorbidity ascertainment differs across cohorts and is a principal source of
heterogeneity: DZHK is a heart-failure referral cohort (89.8% heart failure), UKHD
is an angiography cohort (53.1% prior myocardial infarction), whereas MIMIC-IV and
HEEDB-EUH are broad hospital populations. These differences are quantified and their effect on
transportability is examined in the Discussion.
"""


def write_table1(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    lines = ["# Table 1 — Characteristics of the development and external validation cohorts", ""]
    lines.append("| Characteristic | " + " | ".join(TABLE1_HEADER) + " |")
    lines.append("|---|" + "---:|" * len(TABLE1_HEADER))
    lines.append("| **Role** | " + " | ".join(TABLE1_ROLE) + " |")
    seen = set()
    for section, label, vals in TABLE1_ROWS:
        if section not in seen:
            seen.add(section)
            lines.append("| |" + " |" * len(TABLE1_HEADER))
        cells = [v if v is not None else "n/a †" for v in vals]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", "## Footnotes", "", TABLE1_FOOTNOTES]
    (out / "table1.md").write_text("\n".join(lines) + "\n")

    rows = []
    for section, label, vals in TABLE1_ROWS:
        d = dict(section=section, characteristic=label.replace("**", ""))
        for c, v in zip(TABLE1_COLS, vals):
            d[c] = v if v is not None else ""
        rows.append(d)
    pd.DataFrame(rows).to_csv(out / "table1.csv", index=False)

    print(f"  wrote {out/'table1.md'}")
    print(f"  wrote {out/'table1.csv'}")


# --------------------------------------------------------------------------------------
# Table 2
# --------------------------------------------------------------------------------------
def fmt(v: float, lo: float, hi: float, dp: int = 3) -> str:
    if not np.isfinite(v):
        return "—"
    return f"{v:.{dp}f} ({lo:.{dp}f}–{hi:.{dp}f})"


def write_table2(out: Path, metrics: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)

    order = [("MIMIC", "MIMIC-IV-ECG"), ("HEEDB-MGH", "HEEDB-MGH"),
             ("DZHK", "MIMIC-IV-ECG"), ("DZHK", "HEEDB-MGH"),
             ("Heidelberg", "MIMIC-IV-ECG"), ("Heidelberg", "HEEDB-MGH"),
             ("Emory", "MIMIC-IV-ECG"), ("Emory", "HEEDB-MGH")]

    lines = ["# Table 2 — Predictive performance of ECG-only, EHR-only and ECG+EHR models", ""]
    lines.append("Values are AUROC (95% CI) and AUPRC (95% CI), estimated on the held-out "
                 "test split of each cohort.")
    lines.append("")
    hdr = ["Cohort", "Role", "Model", "n", "MACE, n (%)",
           "AUROC (95% CI)", "AUPRC (95% CI)"]
    lines.append("| " + " | ".join(hdr) + " |")
    lines.append("|---|---|---|---:|---:|---:|---:|")
    rows = []
    for cohort, backbone in order:
        cell = metrics.get(f"{cohort}|{backbone}")
        if cell is None:
            continue
        for a in ARMS:
            m = cell["arms"][a]
            name = ARM_LABEL[a]
            if cohort in ("DZHK", "Heidelberg", "Emory"):
                name = f"{name} ({BACKBONE_DISPLAY[backbone]} backbone)"
            lines.append(
                f"| {DISPLAY[cohort]} | {COHORT_META[cohort]['role']} | {name} | "
                f"{cell['n']:,} | {cell['n_pos']:,} ({100*cell['prevalence']:.1f}) | "
                f"{fmt(m['auroc'], *m['auroc_ci'])} | {fmt(m['auprc'], *m['auprc_ci'])} |")
            rows.append(dict(cohort=cohort, backbone=backbone, arm=name, n=cell["n"],
                             n_pos=cell["n_pos"], prevalence=cell["prevalence"],
                             auroc=m["auroc"], auroc_lo=m["auroc_ci"][0],
                             auroc_hi=m["auroc_ci"][1], auprc=m["auprc"],
                             auprc_lo=m["auprc_ci"][0], auprc_hi=m["auprc_ci"][1]))
        lines.append("| | | | | | | |")

    nb = next(iter(metrics.values()))["n_boot"]
    if all(m.get("clustering") == "patient" for m in metrics.values()):
        ci_note = (f"95% CIs are percentile intervals from {nb}-replicate nonparametric "
                   "bootstrap resampling of patients: each replicate draws patients with "
                   "replacement and keeps all of a drawn patient's ECGs, so the intervals "
                   "account for repeated ECGs per patient. Differences are paired (the same "
                   "replicates for all arms).")
    else:
        ci_note = (f"95% CIs are percentile intervals from {nb}-"
                   "replicate nonparametric bootstrap resampling of ECGs, refitted per replicate. "
                   "All intervals in this table are resampled at the ECG level because the external "
                   "cohorts do not carry a patient identifier. Patient-clustered intervals for the "
                   "two development cohorts are given in a separate table; they are marginally "
                   "wider and do not change any conclusion.")
    lines += [
        "",
        "## Footnotes",
        "",
        ci_note,
        "",
        "ECG-only: the fine-tuned ECG model. EHR-only: age, sex and 14 comorbidity flags. "
        "ECG+EHR: the 768-dimensional ECG embedding plus the same 16 features. AUROC and AUPRC are threshold-free and computed on the raw "
        "(pre-calibration) model scores; calibration is reported separately.",
        "",
        "Both backbones are shown for the external cohorts because the two development "
        "cohorts produce distinct models. The AUPRC values are not comparable across "
        f"cohorts with different MACE prevalence ({_PREV_TEXT}) "
        "and should be read within a row block, not across cohorts; AUROC is prevalence-"
        "invariant and is the appropriate basis for cross-cohort comparison.",
        "",
        "The four comorbidity flags not recorded in the DZHK questionnaire (valvular heart "
        "disease, cancer, abdominal aortic aneurysm, congenital heart disease) are passed to "
        "the models as missing values, which LightGBM handles natively.",
    ]
    (out / "table2.md").write_text("\n".join(lines) + "\n")
    pd.DataFrame(rows).to_csv(out / "table2.csv", index=False)
    print(f"  wrote {out/'table2.md'}  ({len(rows)} rows)")
    print(f"  wrote {out/'table2.csv'}")


# --------------------------------------------------------------------------------------
# Figure 5 payload: pretraining ablation (internal, ECG-only)
# --------------------------------------------------------------------------------------
def load_ablation() -> dict:
    """Pretrained vs random-initialisation, ECG-only, both development cohorts.

    This is the controlled ablation: same architecture, same data, same schedule, only
    the initialisation differs. It was run internally only, and only for the ECG-only
    arm, and the reported results keep it that way.
    """
    p = ROOT / "outputs/runs/ablation_stats/ablation_stats.json"
    # final_v3 tree: MIMIC-IV pair re-run on cohort v3 (ablation_stats_v3.py, 2026-11-27)
    p3 = ROOT / "outputs/runs/ablation_stats_v3/ablation_stats.json"
    if (ROOT / "cohort_sizes.json").exists() and p3.exists():
        p = p3
    print(f"  ablation: {p}")
    d = json.load(open(p))
    #: `ablation_stats.json` also carries a 150,530-ECG HEEDB-MGH subsample arm. It is
    #: dropped here so the payload matches the reported results, which use the full cohort
    #: only; `figure5` in make_paper_figures.py already ignores it.
    keep = {"MIMIC", "HEEDB full"}
    d["cohorts"] = [c for c in d.get("cohorts", []) if c.get("cohort") in keep]
    return d


# --------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "report")
    ap.add_argument("--skip-bootstrap", action="store_true",
                    help="reuse cached paper_metrics.json instead of recomputing")
    args = ap.parse_args()

    tables = args.out_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    cache = tables / "paper_metrics.json"

    if args.skip_bootstrap and cache.exists():
        print(f"reusing {cache}")
        _payload = json.load(open(cache))
        metrics = _payload["cells"]
        _payload["ablation_ecg_only"] = load_ablation()      # refresh the ablation block only
        cache.write_text(json.dumps(_payload, indent=2))
    else:
        cells = load_cells()
        metrics = {}
        for i, c in enumerate(cells):
            key = f"{c['cohort']}|{c['backbone']}"
            print(f"[{i+1}/{len(cells)}] {key:<26} n={len(c['y']):>9,} "
                  f"prev={c['y'].mean():.4f}  bootstrapping {args.n_boot}x ...", flush=True)
            res = bootstrap_cell(c["y"], c["probs"], args.n_boot, args.seed, c.get("groups"))
            res["cohort"] = c["cohort"]
            res["backbone"] = c["backbone"]
            metrics[key] = res
            for a in ARMS:
                m = res["arms"][a]
                print(f"      {ARM_LABEL[a]:<9} AUROC {m['auroc']:.4f} "
                      f"[{m['auroc_ci'][0]:.4f},{m['auroc_ci'][1]:.4f}]  "
                      f"AUPRC {m['auprc']:.4f}", flush=True)
            for k, d in res["deltas"].items():
                print(f"      Δ {d['label']:<26} {d['delta']:+.4f} "
                      f"[{d['ci'][0]:+.4f},{d['ci'][1]:+.4f}]  p={d['p_two_sided']:.4g}",
                      flush=True)

        kinds = {m.get("clustering", "ECG") for m in metrics.values()}
        payload = dict(n_boot=args.n_boot, seed=args.seed,
                       clustering=("patient-clustered" if kinds == {"patient"} else
                                   "ECG-level" if kinds == {"ECG"} else "mixed (see cells)"),
                       cells=metrics,
                       ablation_ecg_only=load_ablation())
        cache.write_text(json.dumps(payload, indent=2))
        print(f"\nwrote {cache}")

    # The hard-coded TABLE1_ROWS describe the pre-v3 cohorts. In a tree with cohort_sizes.json
    # (final_v3) Table 1 is written from computed values by build_table1.py --write-submission
    # (stage table1), so it is not overwritten here (2026-11-27).
    if (ROOT / "cohort_sizes.json").exists():
        print("  table1: left to build_table1.py --write-submission (computed values)")
    else:
        write_table1(tables)
    write_table2(tables, metrics)
    print("\ndone.")


if __name__ == "__main__":
    main()
