"""arm_registry.py — the arm (model) registry and its label resolution.

Deliberately dependency-free (stdlib only). Four scripts need arm labels —
`binary_evaluation.py`, `add_confusion_matrices.py`, `calibrate_all_arms.py` and
`calibration_report.py`. Keeping the registry here rather than in
`binary_evaluation.py` means the helper scripts do not have to import that module,
which would drag in matplotlib, dcurves, scikit-survival, lifelines and numba just to
look up a display name (and would create an import cycle with `calibration_report`).

The one subtlety is `prob_ecg_only`, which DOES NOT hold a fixed model. See
`resolve_label` below.
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# The 13 evaluated arms. Label -> probability column name.
#   ECG-only (MIMIC-GPU4)      : ECG-FM alone, MIMIC fine-tune (model of record)
#   ECG-only (HEEDB-v5)        : ECG-FM alone, HEEDB fine-tune (external head-to-head)
#   Tabular-only (31, +labs)   : age/sex + 6 labs + 6 missing + 14 ICD + 3 adm
#   Tabular-only (19, no labs) : age/sex + 14 ICD + 3 adm
#   Tabular-only (16, deploy)  : age/sex + 14 ICD  (only features every external EHR has)
#   Tabular-only (HEEDB 16/9)  : HEEDB-specific tabular arms
#   Fusion (784)               : 768 ECG + age/sex + 14 ICD  -> head-to-head w/ HEEDB
#   Fusion 7-ICD (777)         : 768 ECG + age/sex + 7 ICD   -> 7-vs-14 ICD ablation
#   Fusion + labs (792)        : 784 + 8 labs (MIMIC-only enhancement)
# ---------------------------------------------------------------------------
MODEL_COLS = [
    ("ECG-only (MIMIC-GPU4)", "prob_ecg_only"),
    ("ECG-only (HEEDB-v5)", "prob_ecg_only_heedb"),
    ("Tabular-only (31, +labs)", "prob_tabular31"),
    ("Tabular-only (19, no labs)", "prob_tabular19"),
    ("Tabular-only (16, deploy)", "prob_tabular16"),
    ("Tabular-only (16, HEEDB)", "prob_tabular16_heedb"),
    ("Tabular-only (HEEDB 16)", "prob_tabular_heedb16"),
    ("Tabular-only (HEEDB 7-ICD)", "prob_tabular_heedb9"),
    ("Fusion (784)", "prob_fusion"),
    ("Fusion (784, HEEDB)", "prob_fusion_heedb"),
    ("Fusion 7-ICD (777)", "prob_fusion_777"),
    ("Fusion 7-ICD (777, HEEDB)", "prob_fusion_777_heedb"),
    ("Fusion + labs (792)", "prob_fusion_labs"),
]

# Fusion arms only. Kept for reference / legacy callers; the significance tasks
# now use `pairings_for()`, which is side-scoped (see below).
FUSION_COLS = [
    ("Fusion (784)", "prob_fusion"),
    ("Fusion (784, HEEDB)", "prob_fusion_heedb"),
    ("Fusion 7-ICD (777)", "prob_fusion_777"),
    ("Fusion 7-ICD (777, HEEDB)", "prob_fusion_777_heedb"),
    ("Fusion + labs (792)", "prob_fusion_labs"),
]

MODEL_BY_COL = {col: name for name, col in MODEL_COLS}

# ---------------------------------------------------------------------------
# SIDE SCOPING — one backbone per side, everywhere.
#
# An external cohort dataframe carries BOTH backbones' predictions (8 `prob_*`
# columns in a single frame: the MIMIC-trained and the HEEDB-trained version of
# each of ECG-only / tabular16 / fusion784 / fusion777). Reporting that as one
# 8-arm table is what allowed an HEEDB-trained fusion arm to be tested against a
# MIMIC-trained ECG-only baseline, and it also made the folder name a poor guide
# to the backbone — `outputs/eval6full_heedb/` contained four MIMIC-trained arms.
#
# Each side therefore reports ONLY its own backbone. Internally the two sides were
# never mixed (their arm sets are disjoint apart from `prob_ecg_only` and the
# fusion columns, which are side-local there). Externally the arms split 4 / 4.
# ---------------------------------------------------------------------------
INTERNAL_COLS = {
    "MIMIC": ["prob_ecg_only", "prob_tabular31", "prob_tabular19",
              "prob_tabular16", "prob_fusion", "prob_fusion_777",
              "prob_fusion_labs"],
    "HEEDB": ["prob_ecg_only", "prob_tabular_heedb16", "prob_tabular_heedb9",
              "prob_fusion", "prob_fusion_777"],
}

EXTERNAL_COLS = {
    "MIMIC": ["prob_ecg_only", "prob_tabular16", "prob_fusion",
              "prob_fusion_777"],
    "HEEDB": ["prob_ecg_only_heedb", "prob_tabular16_heedb",
              "prob_fusion_heedb", "prob_fusion_777_heedb"],
}

# Columns present in an external frame that belong to the OTHER side. They are
# not an error, but they must not appear in this side's tables or figures.
FOREIGN_EXTERNAL_COLS = {
    s: [c for t, cols in EXTERNAL_COLS.items() if t != s for c in cols]
    for s in EXTERNAL_COLS
}

SIDES = ("MIMIC", "HEEDB")


def is_internal(cohort: str) -> bool:
    return cohort in INTERNAL_COLS


def cols_for(side: str, cohort: str | None = None) -> list:
    """Probability columns this side reports for this cohort.

    An internal cohort belongs to exactly one side, so asking the MIMIC side about
    the internal HEEDB cohort returns [] rather than a wrong arm set.
    """
    if cohort is None:
        return list(INTERNAL_COLS[side])
    if is_internal(cohort):
        return list(INTERNAL_COLS[side]) if cohort == side else []
    return list(EXTERNAL_COLS[side])


def foreign_cols_for(side: str, cohort: str | None = None) -> list:
    """External columns belonging to the other side (empty for internal cohorts)."""
    if cohort is None or is_internal(cohort):
        return []
    return list(FOREIGN_EXTERNAL_COLS[side])


# ---------------------------------------------------------------------------
# The three pre-specified pairings, each evaluated with BOTH DeLong's test on
# AUROC and the paired bootstrap on the C-index:
#
#     Fusion  vs Tabular
#     Fusion  vs ECG
#     ECG     vs Tabular
#
# The `Tabular` slot is deliberately the FEATURE-MATCHED arm (age, sex, 14 ICD),
# because Fusion 1 is 768 ECG + age, sex, 14 ICD = 784. So Fusion-vs-Tabular is a
# clean ablation: the only thing that changes is whether the ECG embedding is
# present. (MIMIC additionally has the lab-augmented tabular arm, `Tabular_labs`,
# which is NOT feature-matched to Fusion 1 and is reported separately.)
#
# Every pairing is same-provenance by construction: for a given (side, cohort)
# all three slots come from that side's own backbone.
# ---------------------------------------------------------------------------
CLASS_COLS = {
    ("MIMIC", "MIMIC"): {"ECG": "prob_ecg_only", "Tabular": "prob_tabular16",
                         "Tabular_labs": "prob_tabular31",
                         "Fusion": "prob_fusion"},
    ("HEEDB", "HEEDB"): {"ECG": "prob_ecg_only",
                         "Tabular": "prob_tabular_heedb16",
                         "Fusion": "prob_fusion"},
    ("MIMIC", "external"): {"ECG": "prob_ecg_only", "Tabular": "prob_tabular16",
                            "Fusion": "prob_fusion"},
    ("HEEDB", "external"): {"ECG": "prob_ecg_only_heedb",
                            "Tabular": "prob_tabular16_heedb",
                            "Fusion": "prob_fusion_heedb"},
}

PAIRINGS = [("Fusion", "Tabular"), ("Fusion", "ECG"), ("ECG", "Tabular")]


def class_cols_for(side: str, cohort: str) -> dict:
    """{'ECG','Tabular','Fusion'[, 'Tabular_labs']} -> column, for this side/cohort.

    Returns {} for combinations that cannot exist (e.g. the internal HEEDB cohort
    on the MIMIC side), so callers can guard instead of crashing.
    """
    if is_internal(cohort) and cohort != side:
        return {}
    key = (side, "MIMIC" if cohort == "MIMIC" else
           "HEEDB" if cohort == "HEEDB" else "external")
    return dict(CLASS_COLS.get(key, {}))


def pairings_for(side: str, cohort: str) -> list:
    """[(a_role, b_role, col_a, col_b, label_a, label_b)] for the 3 pre-specified
    pairings, restricted to arms this cohort actually has."""
    cc = class_cols_for(side, cohort)
    out = []
    for a, b in PAIRINGS:
        if a not in cc or b not in cc:
            continue
        out.append((a, b, cc[a], cc[b],
                    resolve_label(side, cc[a], cohort),
                    resolve_label(side, cc[b], cohort)))
    return out

# ---------------------------------------------------------------------------
# `prob_ecg_only` is SIDE- AND COHORT-DEPENDENT. Verified against the source
# artifacts:
#   * internal MIMIC  prob_ecg_only == outputs/mimic_gpu4_internal
#       (MIMIC head)                              -> "ECG-only (MIMIC-GPU4)"
#   * internal HEEDB  prob_ecg_only == outputs/heedb_v5_rawnorm_internal
#       (HEEDB head, AUROC 0.8404)                -> "ECG-only (HEEDB-v5)"
#   * external cohorts: prob_ecg_only is BYTE-IDENTICAL on both builds, i.e. it is
#       the MIMIC-trained backbone in the head-to-head -> "ECG-only (MIMIC-GPU4)"
# The registry names that one column "ECG-only (MIMIC-GPU4)" unconditionally, so
# without this correction the HEEDB build quoted a wrong model name on every row,
# figure title and confusion-matrix filename. Only the INTERNAL HEEDB row is renamed.
# ---------------------------------------------------------------------------
ECG_ONLY_LABEL = {"MIMIC": "ECG-only (MIMIC-GPU4)", "HEEDB": "ECG-only (HEEDB-v5)"}


def resolve_label(side, col: str, cohort: str | None = None) -> str:
    """Registry label for `col`, corrected for the internal-HEEDB ECG-only arm."""
    if (col == "prob_ecg_only" and side == "HEEDB"
            and cohort in (None, "HEEDB")):
        return ECG_ONLY_LABEL["HEEDB"]
    return MODEL_BY_COL.get(col, col)


def model_cols_for(side, cohort: str | None = None):
    """Arms THIS SIDE reports for this cohort, with labels resolved.

    Side-scoped: an external cohort frame holds both backbones' columns, but each
    side reports only its own — MIMIC side gets the MIMIC-trained arms, HEEDB side
    the HEEDB-trained ones. Internal cohorts are unchanged (they were never mixed).
    """
    return [(resolve_label(side, col, cohort), col)
            for col in cols_for(side, cohort)]
