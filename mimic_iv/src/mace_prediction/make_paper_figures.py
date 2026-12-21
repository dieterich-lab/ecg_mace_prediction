"""Render the study figures.

Inputs
------
  report/tables/paper_metrics.json       (written by build_paper_assets.py)
  outputs/eval6full_mimic_rebuild/results_dfs.pkl
  outputs/heedb_full12_eval/results_df.pkl

Outputs
-------
  report/figures/Figure*.png  at 300 dpi
  plus vector .pdf twins, which is what the journal actually wants

Figures
-------
Figure 1 study design · Figure 2 incremental contribution (paired ΔAUROC) ·
        Figure 3 Kaplan–Meier risk stratification · Figure 4 pretraining ablation
Further: S1 AUROC by cohort (dot plot) · S2 ECG-only vs ECG+EHR per backbone · S3 calibration ·
        S4 calibration after local intercept update (recalibration_in_the_large.py) ·
        S5/S6 Kaplan–Meier within sex and age strata (MIMIC-IV / HEEDB-MGH)
Okabe-Ito palette; the three models keep their colour in every figure.
"""
from __future__ import annotations

import os

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

ROOT = Path(os.environ.get("MACE_ROOT", "/prj/acribis/ecg_mace_prediction"))  # MACE_ROOT: shadow tree (final_v2)

# Figure 1 cohort counts. final_v3 tree: from cohort_sizes.json (build_final_v3_tree.py);
# elsewhere the previous values are kept unchanged.
FIG1_COUNTS = {"MIMIC": "670,042 ECGs  ·  125,215 patients", "UKHD": "12,724 ECGs · 2,154 patients",
               "EUH": "651,460 ECGs · 232,439 patients"}
if (ROOT / "cohort_sizes.json").exists():
    import json as _json
    _w = _json.loads((ROOT / "cohort_sizes.json").read_text())["whole_size"]
    FIG1_COUNTS = {"MIMIC": f"{_w['MIMIC'][0]:,} ECGs  ·  {_w['MIMIC'][1]:,} patients",
                   "UKHD": f"{_w['Heidelberg'][0]:,} ECGs · {_w['Heidelberg'][1]:,} patients",
                   "EUH": f"{_w['Emory'][0]:,} ECGs · {_w['Emory'][1]:,} patients"}

# --------------------------------------------------------------------------------------
# House style
# --------------------------------------------------------------------------------------
MM = 1 / 25.4                      # mm -> inches
W_SUPP = 172 * MM                  # width of the secondary figures (<= 17.4 cm)
W1, W15, W2 = 85 * MM, 140 * MM, 180 * MM   # single, 1.5-column, double-column widths
# Line art at >=600 dpi (1200 recommended); vector PDF twins
# are supplied alongside, which is the preferred format for charts.
DPI = 600
PAD_IN = 0.02      # tight-bbox padding (inches); 2026-12-04: keeps full-width figures <= 18 cm
FORMATS = ("png", "tif")   # 2026-12-04: submission uses PNG + 600 dpi TIFF only (no PDF)

C_ECG = "#0072B2"     # blue
C_EHR = "#E69F00"     # amber
C_FUS = "#009E73"     # bluish green (Okabe-Ito triplet: colour-blind safe)
C_MIMIC = "#6A3D9A"   # purple  -- MIMIC-IV-ECG backbone
C_HEEDB = "#B15928"   # brown   -- HEEDB-MGH backbone
C_GREY = "#4D4D4D"

# Minimum type size. Lettering no smaller than 2 mm in height, which
# rules out anything below about 6 pt at final printed size.
MIN_PT = 6.0

ARM_STYLE = {
    "ecg": dict(color=C_ECG, marker="o", label="ECG-only"),
    "tab": dict(color=C_EHR, marker="s", label="EHR-only"),
    "fus": dict(color=C_FUS, marker="D", label="ECG+EHR"),
}

#: Cohort display names. Keys are the internal data keys used to look results up; values
#: are what appears on the page. External cohorts are DZHK, UKHD (Heidelberg University
#: Hospital) and HEEDB-EUH (Emory University Hospital).
DISPLAY = {"MIMIC": "MIMIC-IV", "HEEDB-MGH": "HEEDB-MGH", "DZHK": "DZHK",
           "Heidelberg": "UKHD", "Emory": "HEEDB-EUH"}
INTERNAL = {"MIMIC", "HEEDB-MGH"}


def apply_style() -> None:
    plt.rcParams.update({
        "figure.dpi": DPI, "savefig.dpi": DPI,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],   # Liberation Sans = Arial metrics (journal: Arial/Helvetica acceptable)
        "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
        "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
        "legend.fontsize": 6.6,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.4, "ytick.major.size": 2.4,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "mathtext.fontset": "dejavusans",
    })


# 2026-12-15: italic capital P (ESC style) in the KM legends, set in the figure sans font
MATH_SANS = {"mathtext.fontset": "custom", "mathtext.rm": "sans", "mathtext.it": "sans:italic",
             "mathtext.bf": "sans:bold"}


def save(fig, out: Path, stem: str) -> None:
    """Write every figure as PNG, vector PDF and LZW-compressed TIFF.

    Journals ask for raster figures as .tif/.tiff (or .raw) and prefer vector
    .pdf/.eps/.svg for charts, so all three are emitted: the PDF is the submission
    primary, the TIFF is the raster fallback at 600 dpi (their line-art minimum),
    and the PNG is for review and slides.
    """
    out.mkdir(parents=True, exist_ok=True)
    for ext in FORMATS:
        p = out / f"{stem}.{ext}"
        kw = {}
        if ext == "tif":
            kw["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(p, dpi=DPI, bbox_inches="tight", pad_inches=PAD_IN, facecolor="white", **kw)
        if ext == "tif":
            # matplotlib emits RGBA; flatten onto white so production is not left with an
            # alpha channel in a format that is expected to be opaque RGB.
            from PIL import Image
            im = Image.open(p)
            if im.mode != "RGB":
                bg = Image.new("RGB", im.size, (255, 255, 255))
                bg.paste(im, (0, 0), im.split()[-1])
                bg.save(p, format="TIFF", compression="tiff_lzw", dpi=(DPI, DPI))
        print(f"   {p}")
    plt.close(fig)


def panel_letter(ax, s: str, dx: float = -0.16, dy: float = 1.06) -> None:
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=9, fontweight="bold",
            va="top", ha="left")


# --------------------------------------------------------------------------------------
# Figure 1 -- study design
# --------------------------------------------------------------------------------------
def figure1(out: Path) -> None:
    """Top-down schematic. Vertical flow avoids the arrow crossings that a
    left-to-right layout forces once both cohorts share both initialisations."""
    fig, ax = plt.subplots(figsize=(W2, 0.56 * W2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 68)
    ax.axis("off")

    def box(x, y, w, h, title, body="", fc="#FFFFFF", ec=C_GREY, lw=0.8,
            ts=6.8, bs=6.0, gap=3.4, tc="#111111", body_italic_last=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.28,rounding_size=0.9",
                                    fc=fc, ec=ec, lw=lw, zorder=2))
        ax.text(x + w / 2, y + h - 1.5, title, ha="center", va="top", fontsize=ts,
                fontweight="bold", zorder=3, linespacing=1.25, color=tc)
        if body:
            lines = body.split("\n")
            if body_italic_last and len(lines) > 1:
                head = "\n".join(lines[:-1])
                ax.text(x + w / 2, y + h - 1.5 - gap, head, ha="center", va="top",
                        fontsize=bs, color="#222222", linespacing=1.45, zorder=3)
                n_head = len(lines) - 1
                # one line of body text in data units: (bs*1.45 pt -> mm) / (mm per unit).
                # The canvas is 68 units tall over 0.56*180 mm, i.e. 1.482 mm per unit.
                line_units = bs * 1.45 * 0.3528 / 1.482
                ax.text(x + w / 2,
                        y + h - 1.5 - gap - n_head * line_units - 0.9,   # +0.9: no overlap (2026-11-27)
                        lines[-1], ha="center", va="top", fontsize=bs,
                        color=C_ECG, style="italic", zorder=3)
            else:
                ax.text(x + w / 2, y + h - 1.5 - gap, body, ha="center", va="top",
                        fontsize=bs, color="#222222", linespacing=1.45, zorder=3)

    def down(x, y1, y2):
        ax.add_patch(FancyArrowPatch((x, y1), (x, y2), arrowstyle="-|>",
                                     mutation_scale=7.5, color=C_GREY, lw=0.9,
                                     zorder=1, shrinkA=0.5, shrinkB=1.0))

    # ---- row 1: development cohorts ---------------------------------------------
    ax.text(50, 66.4, "Development cohorts", ha="center", va="bottom",
            fontsize=7.2, fontweight="bold", color=C_GREY)
    box(6, 54.4, 40, 11.0, "MIMIC-IV",
        FIG1_COUNTS["MIMIC"] + "\npatient-disjoint train / validation / test",
        fc="#F3EAF7", ec=C_MIMIC)
    box(54, 54.4, 40, 11.0, "HEEDB-MGH",
        "8,438,735 ECGs  ·  1,499,141 patients\npatient-disjoint train / validation / test",
        fc="#FBEDE6", ec=C_HEEDB)

    # ---- row 2: initialisation ---------------------------------------------------
    box(6, 37.0, 88, 13.0, "Initialisation of the ECG encoder",
        "shared pre-trained ECG-FM weights (transformer pre-trained on unlabelled ECG, "
        "no outcome information)\nversus randomly initialised weights — identical "
        "architecture, data and schedule\n"
        "the difference between these two is isolated in the ECG-only arm (Figure 4)",
        fc="#EAF4FB", ec=C_ECG, gap=4.1, body_italic_last=True)

    down(26, 54.0, 50.4)
    down(74, 54.0, 50.4)

    # ---- row 3: fine-tuning ------------------------------------------------------
    box(6, 24.0, 88, 8.6, "MACE fine-tuning, performed separately in each cohort",
        "each development cohort yields its own model family; the two are never pooled",
        fc="#FFFFFF", ec=C_GREY, gap=3.2)
    down(50, 36.5, 32.9)

    # ---- row 4: the nested model set --------------------------------------------
    box(6, 12.4, 88, 8.2, "Three nested models per family",
        "ECG-only      ·      EHR-only (age, sex, 14 comorbidities)      ·      ECG+EHR (ECG + the same 16 features)",
        fc="#FFFFFF", ec=C_GREY, gap=3.6)

    # ---- row 5: external validation ---------------------------------------------
    down(50, 12.0, 9.7)
    ax.plot([19.7, 80.3], [9.5, 9.5], color=C_GREY, lw=0.9, zorder=1)
    ax.text(6.0, 11.75, "External validation", ha="left", va="top", fontsize=6.6,
            fontweight="bold", color=C_GREY)
    ax.text(94.0, 11.75, "no training or tuning data · scored once", ha="right",
            va="top", fontsize=MIN_PT, style="italic", color=C_GREY)
    for x, name, n in [(6.0, "DZHK", "995 ECGs · 995 patients"),
                       (36.3, "UKHD", FIG1_COUNTS["UKHD"]),
                       (66.6, "HEEDB-EUH", FIG1_COUNTS["EUH"])]:
        box(x, 0.4, 27.4, 7.3, name, n, fc="#FFFFFF", ec=C_GREY, ts=6.4, bs=6.0, gap=2.9)
    for x in (19.7, 50.0, 80.3):
        down(x, 9.5, 8.1)

    save(fig, out, "Figure1_study_design")


# --------------------------------------------------------------------------------------
# Shared loader for Figures 2 and 3
# --------------------------------------------------------------------------------------
def load_metrics(path: Path) -> dict:
    return json.load(open(path))["cells"]


def cell_order(metrics: dict, layout: str) -> list[tuple[str, str | None]]:
    """Return the (cohort, backbone) rows to draw."""
    if layout == "A":
        return [("MIMIC", "MIMIC-IV-ECG"), ("HEEDB-MGH", "HEEDB-MGH"),
                ("DZHK", "MIMIC-IV-ECG"), ("DZHK", "HEEDB-MGH"),
                ("Heidelberg", "MIMIC-IV-ECG"), ("Heidelberg", "HEEDB-MGH"),
                ("Emory", "MIMIC-IV-ECG"), ("Emory", "HEEDB-MGH")]
    return [("MIMIC", "MIMIC-IV-ECG"), ("HEEDB-MGH", "HEEDB-MGH"),
            ("DZHK", None), ("Heidelberg", None), ("Emory", None)]


def row_label(cohort: str, backbone: str | None, layout: str) -> str:
    if layout == "A":
        return f"{DISPLAY[cohort]}\n({backbone})"
    return DISPLAY[cohort]


# --------------------------------------------------------------------------------------
# Figure 2 -- absolute performance
# --------------------------------------------------------------------------------------
def _layout(groups: list[str], sub_labels: list[str], gap: float = 0.75):
    """Lay rows out downwards from y=0.

    Returns the y for every (group, sub-row) pair, plus each group's vertical span, so
    that backgrounds and separators can be drawn without guessing offsets.
    """
    ys, spans = [], []
    y = 0.0
    for g in groups:
        top = y
        for s in sub_labels:
            ys.append((y, g, s))
            y -= 1.0
        spans.append((g, top + 0.45, y + 1.0 - 0.45))
        y -= gap
    bottom = y
    return ys, spans, bottom


def _draw_group_labels(ax, spans, x: float = -0.155) -> None:
    for name, y_top, y_bot in spans:
        ax.text(x, (y_top + y_bot) / 2, name, transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=6.9, fontweight="bold",
                linespacing=1.2)


def _legacy_figure2(out: Path, metrics: dict, layout: str) -> None:
    """Superseded by the two-facet Figure 2 below. Kept only for traceability."""
    if layout == "A":
        groups = ["MIMIC-IV\n(MIMIC-IV backbone)", "HEEDB-MGH\n(HEEDB-MGH backbone)",
                  "DZHK\n(MIMIC backbone)", "DZHK\n(HEEDB backbone)",
                  "Heidelberg\n(MIMIC backbone)", "Heidelberg\n(HEEDB backbone)",
                  "Emory\n(MIMIC backbone)", "Emory\n(HEEDB backbone)"]
        keys = list(zip(["MIMIC", "HEEDB-MGH", "DZHK", "DZHK", "Heidelberg", "Heidelberg",
                         "Emory", "Emory"],
                        ["MIMIC-IV-ECG", "HEEDB-MGH", "MIMIC-IV-ECG", "HEEDB-MGH",
                         "MIMIC-IV-ECG", "HEEDB-MGH", "MIMIC-IV-ECG", "HEEDB-MGH"]))
    else:
        groups = ["MIMIC-IV-ECG", "HEEDB-MGH", "DZHK", "Heidelberg", "Emory"]
        keys = [("MIMIC", None), ("HEEDB-MGH", None), ("DZHK", None),
                ("Heidelberg", None), ("Emory", None)]

    sub = ["ECG", "EHR", "ECG+EHR"]
    ys, spans, bottom = _layout(groups, sub)
    # one key per ROW, not per group
    row_keys = [k for k in keys for _ in sub]

    fig, ax = plt.subplots(figsize=(W2, 0.9 + 0.052 * len(ys) * 1.0 + 0.15 * len(groups)))

    # alternate group background for internal vs external
    for (name, y_top, y_bot), (cohort, _) in zip(spans, keys):
        if cohort in INTERNAL:
            ax.axhspan(y_bot, y_top, color="#000000", alpha=0.035, zorder=0)

    arms = ("ecg", "tab", "fus")
    for (y, gname, sname), (cohort, backbone) in zip(ys, row_keys):
        for ai, a in enumerate(arms):
            if sname != sub[ai]:
                continue
            st = ARM_STYLE[a]
            if layout == "A":
                m = metrics[f"{cohort}|{backbone}"]["arms"][a]
                lo, hi = m["auroc_ci"]
                ax.plot([lo, hi], [y, y], color=st["color"], lw=1.15,
                        solid_capstyle="butt", zorder=2)
                ax.plot([m["auroc"]], [y], st["marker"], color=st["color"], ms=4.2,
                        mec="white", mew=0.5, zorder=3)
            else:
                for bi, bb in enumerate(["MIMIC-IV-ECG", "HEEDB-MGH"]):
                    key = f"{cohort}|{bb}"
                    if key not in metrics:
                        continue
                    m = metrics[key]["arms"][a]
                    lo, hi = m["auroc_ci"]
                    yy = y + (0.16 if bi == 0 else -0.16)
                    filled = bi == 0
                    ax.plot([lo, hi], [yy, yy], color=st["color"], lw=1.05,
                            alpha=1.0 if filled else 0.65, solid_capstyle="butt", zorder=2)
                    ax.plot([m["auroc"]], [yy], st["marker"], ms=4.2,
                            color=st["color"] if filled else "white",
                            mec=st["color"], mew=0.85, zorder=3)

    # group separators
    for i, (name, y_top, y_bot) in enumerate(spans[:-1]):
        ax.axhline(y_bot - 0.36, color="#CCCCCC", lw=0.4, zorder=1)

    ax.set_yticks([y for y, _, _ in ys])
    ax.set_yticklabels([s for _, _, s in ys])
    ax.set_ylim(bottom + 0.5, 1.15)
    ax.set_xlim(0.50, 0.94)
    ax.set_xlabel("AUROC (95% CI)")
    ax.grid(axis="x", lw=0.35, color="#DDDDDD", zorder=0)
    ax.set_axisbelow(True)
    ax.axvline(0.5, color=C_GREY, lw=0.6, ls=":", zorder=1)
    _draw_group_labels(ax, spans)

    handles = [plt.Line2D([], [], color=ARM_STYLE[a]["color"], marker=ARM_STYLE[a]["marker"],
                          ls="-", lw=1.15, ms=4.2, label=ARM_STYLE[a]["label"])
               for a in arms]
    if layout == "C":
        handles += [plt.Line2D([], [], color=C_GREY, marker="o", ls="none", ms=4.2,
                               label="MIMIC-IV backbone"),
                    plt.Line2D([], [], color=C_GREY, marker="o", ls="none", ms=4.2,
                               mfc="white", mew=0.85, label="HEEDB-MGH backbone")]
    ax.legend(handles=handles, loc="lower right", handletextpad=0.5,
              borderaxespad=0.2, labelspacing=0.35)

    ax.text(0.985, 1.005, "grey band = development cohort", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=MIN_PT, color=C_GREY, style="italic")

    fig.subplots_adjust(left=0.30, right=0.985, top=0.975, bottom=0.075)
    save(fig, out, f"Figure2_absolute_performance_{layout}")


CM = 1 / 2.54
C_ADD_EHR, C_ADD_ECG = C_EHR, C_ECG          # marker colour = the data source that is added


def _num(v: float) -> str:
    """3-decimal number with a true minus sign."""
    return f"{v:.3f}".replace("-", "\u2212")


def _ci_txt(d: float, lo: float, hi: float) -> str:
    sep = "\u2013" if lo >= 0 and hi >= 0 else " to "
    return f"{_num(d)} ({_num(lo)}{sep}{_num(hi)})"


def figure_incremental(out: Path, metrics: dict, layout: str = "A") -> None:
    """Figure 2 (revised 2026-12-04): paired ΔAUROC for two contrasts, eight cohort-model rows.

    EHR added to ECG = ECG+EHR minus ECG-only ('fus-ecg'); ECG added to EHR = ECG+EHR minus
    EHR-only ('fus-tab'). Values and patient-clustered 95 % CIs are read from paper_metrics.json
    (nothing recomputed); also written to Figure2_values.json.
    """
    rows = [("head", "Development", None),
            ("row", "MIMIC-IV", "MIMIC|MIMIC-IV-ECG"), ("row", "HEEDB-MGH", "HEEDB-MGH|HEEDB-MGH"),
            ("head", "External", None)]
    for cname, key in (("DZHK", "DZHK"), ("UKHD", "Heidelberg"), ("HEEDB-EUH", "Emory")):
        rows += [("sub", cname, None), ("row2", "MIMIC-IV model", f"{key}|MIMIC-IV-ECG"),
                 ("row2", "HEEDB-MGH model", f"{key}|HEEDB-MGH")]
    contrasts = [("fus-ecg", "EHR added to ECG", C_ADD_EHR, "o", +0.13),
                 ("fus-tab", "ECG added to EHR", C_ADD_ECG, "s", -0.13)]
    with plt.rc_context({"xtick.labelsize": 7, "ytick.labelsize": 7}):
        W, lh = 17.3, 0.40                               # width, line height (cm)
        x_lab, x_ax, w_ax = 0.05, 3.55, 7.6
        x_c1, x_c2 = x_ax + w_ax + 1.6, x_ax + w_ax + 4.55       # text-column centres
        bm, tm = 1.45, 0.95
        n = len(rows)
        H = bm + n * lh + tm
        fig = plt.figure(figsize=(W * CM, H * CM))
        ax = fig.add_axes([x_ax / W, bm / H, w_ax / W, n * lh / H])
        ax.set_ylim(n - 0.5, -0.5)
        lo_x, hi_x = -0.07, 0.33
        ax.set_xlim(lo_x, hi_x)
        ax.set_xticks(np.arange(-0.05, 0.31, 0.05))
        ax.set_xticklabels([_num(v).replace("0.000", "0") if abs(v) < 1e-9 else _num(v)[:-1] for v in
                            np.arange(-0.05, 0.31, 0.05)])
        ax.grid(axis="x", lw=0.35, color="#E2E2E2", zorder=0)
        ax.set_axisbelow(True)
        ax.axvline(0, color="black", lw=0.7, zorder=1)
        ax.set_yticks([])
        for sp in ("left", "right", "top"):
            ax.spines[sp].set_visible(False)
        ax.set_xlabel("Difference in AUROC (95% CI)", fontsize=7.5, labelpad=2)
        fig.text((x_ax + w_ax) / W, 0.3 / H, "higher with added data \u2192", ha="right", va="bottom",
                 fontsize=7, color=C_GREY)
        vals = {"contrasts": {k: lbl for k, lbl, *_ in contrasts},
                "source": "paper_metrics.json (patient-clustered bootstrap, 1000 replicates, seed 42)", "rows": []}
        ytxt = lambda y: (bm + (n - 0.5 - y) * lh) / H                      # data row -> figure y
        for y, (kind, label, key) in enumerate(rows):
            bold = kind in ("head", "sub")
            indent = {"head": 0.0, "row": 0.25, "sub": 0.25, "row2": 0.5}[kind]
            fig.text((x_lab + indent) / W, ytxt(y), label, ha="left", va="center", fontsize=7.5 if kind == "head" else 7,
                     fontweight="bold" if bold else "normal")
            if key is None:
                continue
            cell = metrics[key]["deltas"]
            rec = {"label": label, "cell": key}
            for ck, lbl, col, mk, off in contrasts:
                d = cell[ck]
                lo, hi = d["ci"]
                ax.plot([lo, hi], [y - off, y - off], color=col, lw=1.1, solid_capstyle="butt", zorder=2)
                ax.plot([d["delta"]], [y - off], mk, ms=3.6, color=col, mec="white", mew=0.4, zorder=3)
                fig.text((x_c1 if ck == "fus-ecg" else x_c2) / W, ytxt(y), _ci_txt(d["delta"], lo, hi),
                         ha="center", va="center", fontsize=7)
                rec[lbl] = {"delta": d["delta"], "ci": [lo, hi], "p_two_sided": d.get("p_two_sided"),
                            "text": _ci_txt(d["delta"], lo, hi)}
            # parent cohort for external sub-rows
            if kind == "row2":
                rec["cohort"] = next(r[1] for r in rows[:y][::-1] if r[0] == "sub")
            vals["rows"].append(rec)
        y_head = (bm + n * lh + 0.18) / H
        for xc, (ck, lbl, col, mk, _o) in zip((x_c1, x_c2), contrasts):
            fig.text(xc / W, y_head, lbl, ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        handles = [plt.Line2D([], [], color=col, marker=mk, ms=3.6, lw=1.1, mec="white", mew=0.4, label=lbl)
                   for _k, lbl, col, mk, _o in contrasts]
        fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=7,
                   bbox_to_anchor=((x_ax + w_ax / 2) / W, (bm + n * lh + 0.05) / H), handlelength=1.8,
                   columnspacing=1.6)
        save(fig, out, "Figure2_incremental_contribution")
    (out / "Figure2_values.json").write_text(json.dumps(vals, indent=1))
    print(f"   {out / 'Figure2_values.json'}")


# --------------------------------------------------------------------------------------
# Figure 4 -- Kaplan-Meier risk stratification
# --------------------------------------------------------------------------------------
TERT_COLORS = ["#2166AC", "#E8A33D", "#B22222"]   # blue / orange / dark red
TERT_NAMES = ["Low risk", "Medium risk", "High risk"]

#: multiplier applied to the Greenwood interval before drawing it. 1.0 = the true 95 % CI.
#: (Was 5.0 until 2026-11-27, to make very narrow bands visible; changed on user request so
#: every KM band is the actual 95 % Greenwood interval.)
CI_SCALE = 1.0
#: y-axis floor of the KM panels: the MIMIC-IV cohort-v3 high-risk tertile ends at ~53-55 %,
#: so the old floor (54-55 %) clipped it; 40 % leaves an empty lower-left corner for the legend.
KM_YMIN = 40

#: shared x ladder for the survival figure, used by both the KM panel and the at-risk table
TICK_TIMES = (0, 60, 120, 180, 240, 300, 365)


#: --patient-clustered (2026-11-30): same ECG-level curves, but bands from a patient-clustered
#: bootstrap and a cluster-robust Cox test instead of Greenwood bands and the log-rank test.
#: Default since 2026-12-04 (final Figure 3, S5, S6); earlier Greenwood versions removed.
PATIENT_CLUSTERED = True    # final figures (2026-12-04): patient-clustered bands and test
PC_NBOOT = 200
PC_SUFFIX = ""              # final names carry no suffix (CLEANUP_2026-12-04.md)
_PID_KEY = {"MIMIC-IV": "MIMIC", "HEEDB-MGH": "HEEDB full"}


def _pids(name: str) -> np.ndarray:
    return np.load(ROOT / "outputs/patient_ids" / f"{_PID_KEY[name]}.npy", allow_pickle=True)


def _cluster_km_band(t, e, pid, n_boot=None, seed=42):
    """Patient-clustered bootstrap 95 % band on a daily grid (0..365).

    Exact for these data: every event-free ECG is censored at day 365 and no earlier, so the
    Kaplan-Meier estimate equals 1 - (weighted) cumulative incidence of the event times.
    Each replicate draws patients with replacement and keeps all their ECGs (weights).
    """
    n_boot = n_boot or PC_NBOOT
    assert not np.any((e == 0) & (t < 365)), "censoring before day 365: band formula not valid"
    day = np.clip(np.ceil(t).astype(int), 0, 365)
    ev = e == 1
    _, pidx = np.unique(pid, return_inverse=True)
    P = int(pidx.max()) + 1
    rng = np.random.default_rng(seed)
    S = np.empty((n_boot, 366))
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, P, P), minlength=P)[pidx].astype(float)
        d = np.bincount(day[ev], weights=w[ev], minlength=366)
        S[b] = 1.0 - np.cumsum(d) / w.sum()
    lo, hi = np.percentile(S, [2.5, 97.5], axis=0)
    return np.arange(366), lo, hi


def _cluster_test(t, e, grp, pid) -> str:
    """Cox model on tertile indicators with patient-clustered (robust) variance; joint Wald test."""
    from lifelines import CoxPHFitter
    from scipy.stats import chi2
    df = pd.DataFrame({"T": t, "E": e, "g1": (grp == 1).astype(float),
                       "g2": (grp == 2).astype(float), "pid": pid})
    c = CoxPHFitter().fit(df, "T", "E", cluster_col="pid")
    b = c.params_[["g1", "g2"]].to_numpy()
    V = c.variance_matrix_.loc[["g1", "g2"], ["g1", "g2"]].to_numpy()
    pval = float(chi2.sf(float(b @ np.linalg.solve(V, b)), 2))
    print(f"      robust Cox: HR mid {np.exp(b[0]):.2f}, high {np.exp(b[1]):.2f}, p = {pval:.3g}", flush=True)
    _cluster_test.last = {"hr_middle": float(np.exp(b[0])), "hr_high": float(np.exp(b[1])), "p": pval}
    return ("patient-clustered Cox p < 0.001" if pval < 1e-3
            else f"patient-clustered Cox p = {pval:.3f}")


def _load_survival_frames() -> dict[str, pd.DataFrame]:
    frames = {}
    d = pd.read_pickle(ROOT / "outputs/eval6full_mimic_rebuild/results_dfs.pkl")
    frames["MIMIC-IV"] = d["MIMIC"][["prob_fusion", "time_to_event", "event"]].copy()
    h = pd.read_pickle(ROOT / "outputs/heedb_full12_eval/results_df.pkl")["HEEDB_full"]
    frames["HEEDB-MGH"] = h[["prob_fusion", "time_to_event", "event"]].copy()
    if PATIENT_CLUSTERED:
        for k in frames:
            ids = _pids(k)
            assert len(ids) == len(frames[k]), k
            frames[k]["pid"] = ids
    return frames


def _km(t, e, tmax=365.0):
    """Kaplan-Meier survival curve, returned as step arrays + Greenwood 95% CI."""
    order = np.argsort(t, kind="mergesort")
    t, e = t[order], e[order]
    uniq = np.unique(t[e == 1])
    uniq = uniq[uniq <= tmax]
    n = len(t)
    surv, var, prev, at_risk = 1.0, 0.0, 1.0, n
    ts, ss, los, his = [0.0], [1.0], [1.0], [1.0]
    for u in uniq:
        d = np.sum((t == u) & (e == 1))
        c_at = np.sum(t < u)
        ni = n - c_at
        if ni <= 0:
            break
        prev = surv
        surv *= (1.0 - d / ni)
        var += d / (ni * (ni - d)) if ni > d else 0.0
        se = np.sqrt(var)
        # Greenwood on the log-log scale, per Klein & Moeschberger
        if 0 < surv < 1 and se > 0:
            logl = np.log(-np.log(surv))
            se_ll = se / abs(np.log(surv))   # Greenwood var of log S; fixed 2026-11-30 (was divided by S too)
            lo = surv ** np.exp(1.96 * se_ll)
            hi = surv ** np.exp(-1.96 * se_ll)
        else:
            lo = hi = surv
        ts += [u, u]
        ss += [prev, surv]
        los += [lo, lo]
        his += [hi, hi]
    ts.append(tmax); ss.append(surv); los.append(lo); his.append(hi)
    return np.array(ts), np.array(ss), np.array(los), np.array(his)


def _at_risk(t, e, times):
    return [int(np.sum(t >= x)) for x in times]


TERT_LABELS = ["Low", "Middle", "High"]


def km_values() -> dict:
    """Kaplan-Meier curves, patient-clustered bands, at-risk counts and robust Cox test per cohort."""
    frames = _load_survival_frames()
    res = {"ticks": list(TICK_TIMES), "bands": f"patient-clustered bootstrap, {PC_NBOOT} replicates, seed 42",
           "test": "Cox model of the tertiles with patient-clustered robust variance (joint Wald, 2 df)",
           "cohorts": {}}
    for name, df in frames.items():
        p = df["prob_fusion"].to_numpy()
        t = df["time_to_event"].to_numpy(dtype=float)
        e = df["event"].to_numpy(dtype=int)
        pid = df["pid"].to_numpy()
        q1, q2 = np.quantile(p, [1 / 3, 2 / 3])
        grp = np.where(p <= q1, 0, np.where(p <= q2, 1, 2))
        _cluster_test(t, e, grp, pid)
        c = {"n_ecgs": int(len(p)), "n_patients": int(len(np.unique(pid))), "cutpoints": [float(q1), float(q2)],
             "cox": _cluster_test.last, "tertiles": []}
        for g in range(3):
            m = grp == g
            ts, ss, _lo, _hi = _km(t[m], e[m])
            gx, blo, bhi = _cluster_km_band(t[m], e[m], pid[m])
            c["tertiles"].append({"label": TERT_LABELS[g], "n": int(m.sum()), "events": int(e[m].sum()),
                                  "surv_365": float(ss[-1]), "ci_365": [float(blo[-1]), float(bhi[-1])],
                                  "km_t": ts.round(4).tolist(), "km_s": ss.round(6).tolist(),
                                  "band_day": gx.tolist(), "band_lo": blo.round(6).tolist(),
                                  "band_hi": bhi.round(6).tolist(),
                                  "at_risk": _at_risk(t[m], e[m], list(TICK_TIMES))})
            print(f"   {name} {TERT_LABELS[g]}: 365-d {ss[-1] * 100:.1f} % [{blo[-1] * 100:.1f}, {bhi[-1] * 100:.1f}]",
                  flush=True)
        res["cohorts"][name] = c
    return res


def figure4(out: Path, values: Path | None = None) -> None:
    """Figure 3 (revised 2026-12-04): Kaplan-Meier by tertile of ECG+EHR risk, MIMIC-IV and HEEDB-MGH.

    Computes (or, with values=..., reads) Figure3_values.json, then draws. Tertiles named Low /
    Middle / High in the legend and the at-risk table; patient-clustered bands and Cox test.
    """
    if values is not None:
        v = json.loads(Path(values).read_text())
    else:
        v = km_values()
    with plt.rc_context({"xtick.labelsize": 7, "ytick.labelsize": 7}):
        W, lm, gx, w = 17.3, 1.95, 2.25, None
        w = (W - lm - gx - 0.55) / 2
        bm, h_tab, gap, h_km, tm = 0.15, 1.25, 1.0, 5.6, 0.75
        H = bm + h_tab + gap + h_km + tm
        fig = plt.figure(figsize=(W * CM, H * CM))
        for i, (name, c) in enumerate(v["cohorts"].items()):
            x0 = lm + i * (w + gx)
            ax = fig.add_axes([x0 / W, (bm + h_tab + gap) / H, w / W, h_km / H])
            for g, tt in enumerate(c["tertiles"]):
                col = TERT_COLORS[g]
                ax.fill_between(tt["band_day"], np.array(tt["band_lo"]) * 100, np.array(tt["band_hi"]) * 100,
                                step="post", color=col, alpha=0.30, linewidth=0, zorder=1)
                ax.step(tt["km_t"], np.array(tt["km_s"]) * 100, where="post", color=col, lw=1.0, zorder=3,
                        label=f"{tt['label']} (n = {tt['n']:,}): {tt['surv_365'] * 100:.1f}% at 365 days")
            ax.set_xlim(0, 365)
            ax.set_xticks(v["ticks"])
            ax.set_ylim(KM_YMIN, 101)
            ax.set_yticks([40, 50, 60, 70, 80, 90, 100])
            ax.set_xlabel("Time since ECG (days)", fontsize=7.5, labelpad=2)
            if i == 0:
                ax.set_ylabel("MACE-free survival (%)", fontsize=7.5)
            ax.set_title(name, fontsize=8, fontweight="bold", pad=4)
            ax.grid(lw=0.35, color="#E6E6E6")
            ax.set_axisbelow(True)
            p = c["cox"]["p"]
            leg = ax.legend(loc="lower left", fontsize=7, handlelength=1.4, handletextpad=0.5, labelspacing=0.3,
                            borderaxespad=0.35, frameon=True, framealpha=1.0, edgecolor="none",
                            title=(r"Cox $\mathit{P}$ < 0.001" if p < 1e-3 else rf"Cox $\mathit{{P}}$ = {p:.3f}") + " (patient-clustered)",
                            title_fontsize=7)
            leg._legend_box.align = "left"
            leg.get_title().set_color(C_GREY)
            fig.text((x0 - 1.75) / W, (bm + h_tab + gap + h_km + 0.45) / H, "AB"[i], fontsize=9.5,
                     fontweight="bold", va="center")
            # numbers at risk: own axes sharing the x scale; numbers centred under the ticks
            rax = fig.add_axes([x0 / W, bm / H, w / W, h_tab / H], sharex=ax)
            rax.set_ylim(3.6, -0.6)
            rax.axis("off")
            rax.text(-0.7 / w, -0.45, "Number at risk", ha="left", va="center", fontsize=7, fontweight="bold",
                     transform=rax.get_yaxis_transform(), clip_on=False)
            for g, tt in enumerate(c["tertiles"]):
                yr = 0.55 + g * 0.95
                rax.text(-0.7 / w, yr, tt["label"], ha="right", va="center", fontsize=7, color=TERT_COLORS[g],
                         fontweight="bold", clip_on=False, transform=rax.get_yaxis_transform())
                for xv, cnt in zip(v["ticks"], tt["at_risk"]):
                    rax.text(xv, yr, f"{cnt:,}", ha="center", va="center", fontsize=7, color=TERT_COLORS[g])
        save(fig, out, "Figure3_km_risk_stratification")
    if values is None:
        (out / "Figure3_values.json").write_text(json.dumps(v))
        print(f"   {out / 'Figure3_values.json'}")


# --------------------------------------------------------------------------------------
# Figure 5 -- pretraining ablation (internal, ECG-only)
# --------------------------------------------------------------------------------------
def figure5(out: Path, ablation: dict) -> None:
    """Pretrained vs random initialisation, ECG-only, both development cohorts.

    Deliberately internal-only and ECG-only: this is the controlled ablation, and the
    reported results keep it that way. Showing external cohorts here would confound the
    initialisation effect with transport effects.
    """
    want = {"MIMIC": "MIMIC-IV", "HEEDB full": "HEEDB-MGH"}
    rows = []
    for c in ablation["cohorts"]:
        if c["cohort"] not in want:
            continue
        arms = {a["arm"]: a for a in c["arms"]}
        pre = next(a for k, a in arms.items() if "pretrained" in k)
        scr = next(a for k, a in arms.items() if "scratch" in k)
        pair = next(p for p in c["pairs"] if "minus" in p["comparison"])
        rows.append((want[c["cohort"]], pre, scr, pair))
    if not rows:
        print("   ! no pretraining ablation rows found; skipping Figure 5")
        return

    groups = [r[0] for r in rows]
    sub = ["Pretrained", "Random-init"]
    ys, spans, bottom = _layout(groups, sub, gap=0.95)

    fig, ax = plt.subplots(figsize=(132 * MM, 2.8))
    styles = [dict(color=C_ECG, marker="o"), dict(color=C_EHR, marker="s")]

    for (y, gname, sname), (_, pre, scr, pair) in zip(ys, [rows[0], rows[0],
                                                           rows[1], rows[1]]):
        arm = pre if sname == sub[0] else scr
        st = styles[0] if sname == sub[0] else styles[1]
        lo, hi = arm["auroc_ci"]
        ax.plot([lo, hi], [y, y], color=st["color"], lw=1.4, solid_capstyle="butt",
                zorder=2)
        ax.plot([arm["auroc"]], [y], st["marker"], color=st["color"], ms=5.0,
                mec="white", mew=0.6, zorder=3)
        ax.text(hi + 0.0016, y, f"{arm['auroc']:.4f}", va="center", ha="left",
                fontsize=6.2, color=st["color"])

    for name, y_top, y_bot in spans[:-1]:
        ax.axhline(y_bot - 0.42, color="#CCCCCC", lw=0.4, zorder=1)

    ax.set_yticks([y for y, _, _ in ys])
    ax.set_yticklabels([s for _, _, s in ys])
    ax.set_ylim(bottom + 0.45, 0.75)
    ax.set_xlim(0.728, 0.872)
    ax.set_xlabel("AUROC, ECG-only model (95% CI)")
    ax.grid(axis="x", lw=0.35, color="#DDDDDD", zorder=0)
    ax.set_axisbelow(True)
    _draw_group_labels(ax, spans, x=-0.235)

    handles = [plt.Line2D([], [], color=C_ECG, marker="o", ls="-", lw=1.4, ms=5.0,
                          label="Pretrained ECG-FM initialisation"),
               plt.Line2D([], [], color=C_EHR, marker="s", ls="-", lw=1.4, ms=5.0,
                          label="Random initialisation")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.02),
              ncol=2, handletextpad=0.5, columnspacing=2.0)

    fig.subplots_adjust(left=0.385, right=0.985, top=0.82, bottom=0.10)
    save(fig, out, "FigureS8_pretraining_ablation")


# --------------------------------------------------------------------------------------
# Kaplan-Meier within sex and age strata
# --------------------------------------------------------------------------------------
def _load_subgroup_data() -> dict[str, dict]:
    """Return time, event, risk score, age and sex for both development cohorts.

    MIMIC carries age and sex inside the prediction frame. The HEEDB-MGH full frame does
    not, so age and sex come from the Tabular-16 test matrix, which is row-aligned with
    that frame (same n = 1,267,343; age available for 80.1 % and 52.9 % male, matching
    Table 1).
    """
    out: dict[str, dict] = {}
    d = pd.read_pickle(ROOT / "outputs/eval6full_mimic_rebuild/results_dfs.pkl")["MIMIC"]
    out["MIMIC-IV"] = dict(
        t=d["time_to_event"].to_numpy(float), e=d["event"].to_numpy(int),
        p=d["prob_fusion"].to_numpy(float),
        age=d["age"].to_numpy(float), male=d["sex_binary"].to_numpy(int))

    h = pd.read_pickle(ROOT / "outputs/heedb_full12_eval/results_df.pkl")["HEEDB_full"]
    T = np.load(ROOT / "heedb_v5/outputs/tab_full_splits/tabular_test.npy")
    assert len(T) == len(h), f"tabular/ frame length mismatch {len(T)} vs {len(h)}"
    out["HEEDB-MGH"] = dict(
        t=h["time_to_event"].to_numpy(float), e=h["event"].to_numpy(int),
        p=h["prob_fusion"].to_numpy(float),
        age=T[:, 0].astype(float), male=np.nan_to_num(T[:, 1]).astype(int))
    if PATIENT_CLUSTERED:
        for k in out:
            ids = _pids(k)
            assert len(ids) == len(out[k]["t"]), k
            out[k]["pid"] = ids
    return out


SUBGROUP_PANELS = [("Female", lambda D: D["male"] == 0), ("Male", lambda D: D["male"] == 1),
                   ("Age < 65 years", lambda D: D["age"] < 65), ("Age \u2265 65 years", lambda D: D["age"] >= 65)]
SUBGROUP_STEMS = {"MIMIC-IV": "FigureS4_km_subgroups_MIMIC", "HEEDB-MGH": "FigureS5_km_subgroups_HEEDB"}


def subgroup_values() -> dict:
    """Kaplan-Meier by global risk tertile within sex and age strata, patient-clustered bands and
    robust Cox test, for both development cohorts (the numbers behind Figures S5 and S6)."""
    data = _load_subgroup_data()
    res = {}
    for cohort, D in data.items():
        q1, q2 = np.quantile(D["p"], [1 / 3, 2 / 3])
        grp = np.where(D["p"] <= q1, 0, np.where(D["p"] <= q2, 1, 2))
        panels = []
        for label, fn in SUBGROUP_PANELS:
            m0 = fn(D)
            _cluster_test(D["t"][m0], D["e"][m0], grp[m0], D["pid"][m0])
            pan = {"label": label, "n": int(m0.sum()), "events": int(D["e"][m0].sum()),
                   "cox": _cluster_test.last, "tertiles": []}
            for g in range(3):
                m = m0 & (grp == g)
                if m.sum() < 20 or D["e"][m].sum() < 5:
                    pan["tertiles"].append(None)
                    continue
                ts, ss, _lo, _hi = _km(D["t"][m], D["e"][m])
                gx, blo, bhi = _cluster_km_band(D["t"][m], D["e"][m], D["pid"][m])
                pan["tertiles"].append({"label": TERT_LABELS[g], "n": int(m.sum()), "events": int(D["e"][m].sum()),
                                        "surv_365": float(ss[-1]), "ci_365": [float(blo[-1]), float(bhi[-1])],
                                        "km_t": ts.round(4).tolist(), "km_s": ss.round(6).tolist(),
                                        "band_day": gx.tolist(), "band_lo": blo.round(6).tolist(),
                                        "band_hi": bhi.round(6).tolist()})
            panels.append(pan)
            print(f"   {cohort} {label}: n {pan['n']:,}, Cox p {pan['cox']['p']:.2g}", flush=True)
        res[cohort] = {"cutpoints": [float(q1), float(q2)], "panels": panels,
                       "bands": f"patient-clustered bootstrap, {PC_NBOOT} replicates, seed 42"}
    return res


def figure_subgroups(out: Path, values_dir: Path | None = None) -> None:
    """Figures S5 (MIMIC-IV) and S6 (HEEDB-MGH): KM by risk tertile inside each sex and age stratum.

    Tertile cut-points are the *global* test-set tertiles from Figure 3, not re-estimated within each
    stratum. Revised 2026-12-04: 17.2 cm wide, no title inside the image, Low / Middle / High as in
    Figure 3, values saved to FigureS4_values.json / FigureS5_values.json (values_dir: redraw only).
    """
    if values_dir is not None:
        vals = {c: json.loads((Path(values_dir) / f"{st.split('_')[0]}_values.json").read_text())
                for c, st in SUBGROUP_STEMS.items()}
    else:
        vals = subgroup_values()
    for cohort, v in vals.items():
        fig, axes = plt.subplots(2, 2, figsize=(W_SUPP, 0.70 * W2))
        for ax, letter, pan in zip(axes.ravel(), "ABCD", v["panels"]):
            ax.text(-0.15, 1.10, letter, transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="top",
                    ha="left")
            for g, tt in enumerate(pan["tertiles"]):
                if tt is None:
                    continue
                c = TERT_COLORS[g]
                ax.fill_between(tt["band_day"], np.array(tt["band_lo"]) * 100, np.array(tt["band_hi"]) * 100,
                                step="post", color=c, alpha=0.30, linewidth=0, zorder=1)
                ax.step(tt["km_t"], np.array(tt["km_s"]) * 100, where="post", color=c, lw=1.0, zorder=3,
                        label=f"{tt['label']} (n = {tt['n']:,}): {tt['surv_365'] * 100:.1f}%")
            ax.set_xlim(0, 365)
            ax.set_ylim(KM_YMIN, 101)
            ax.set_xticks(list(TICK_TIMES))
            ax.set_yticks([40, 50, 60, 70, 80, 90, 100])
            ax.grid(lw=0.35, color="#E4E4E4")
            ax.set_axisbelow(True)
            ax.set_ylabel("MACE-free survival (%)")
            ax.set_xlabel("Time since ECG (days)", labelpad=3)
            ax.set_title(f"{pan['label']}  (n = {pan['n']:,}; MACE {pan['events']:,}, "
                         f"{100 * pan['events'] / max(pan['n'], 1):.1f}%)", fontsize=7.5, fontweight="bold", pad=5)
            p = pan["cox"]["p"]
            leg = ax.legend(loc="lower left", handlelength=1.4, handletextpad=0.5, borderaxespad=0.4,
                            labelspacing=0.28, framealpha=1.0, frameon=True, edgecolor="none", fontsize=6.5,
                            title=(r"Cox $\mathit{P}$ < 0.001" if p < 1e-3 else rf"Cox $\mathit{{P}}$ = {p:.3f}") + " (patient-clustered)",
                            title_fontsize=6.5)
            leg._legend_box.align = "left"
            leg.get_title().set_color(C_GREY)
        fig.subplots_adjust(left=0.09, right=0.985, top=0.93, bottom=0.08, hspace=0.45, wspace=0.27)
        stem = SUBGROUP_STEMS[cohort]
        save(fig, out, stem)
        if values_dir is None:
            (out / f"{stem.split('_')[0]}_values.json").write_text(json.dumps(v))
            print(f"   {out / (stem.split('_')[0] + '_values.json')}")


# --------------------------------------------------------------------------------------
# Figure 2 -- discriminative performance (dot-and-whisker)
# --------------------------------------------------------------------------------------
def _forest_panel(ax, blocks, metrics, sub, arms, label_x: float = -0.135):
    """Draw one dot-and-whisker panel.

    `blocks` is a list of (group label, metrics key). Each group contributes one row per
    model arm, so the three arms stay in the same order and colour in every cohort.
    """
    names = [b[0] for b in blocks]
    ys, spans, bottom = _layout(names, sub, gap=0.85)
    row_keys = [b[1] for b in blocks for _ in sub]

    for (y, _gname, sname), key in zip(ys, row_keys):
        a = arms[sub.index(sname)]
        st = ARM_STYLE[a]
        m = metrics[key]["arms"][a]
        lo, hi = m["auroc_ci"]
        ax.plot([lo, hi], [y, y], color=st["color"], lw=1.2,
                solid_capstyle="butt", zorder=2)
        ax.plot([m["auroc"]], [y], st["marker"], color=st["color"], ms=4.2,
                mec="white", mew=0.5, zorder=3)

    for _name, y_top, y_bot in spans[:-1]:
        ax.axhline(y_bot - 0.40, color="#CCCCCC", lw=0.4, zorder=1)

    ax.set_yticks([y for y, _, _ in ys])
    ax.set_yticklabels(list(sub) * len(blocks))
    ax.set_ylim(bottom + 0.5, 1.0)
    ax.set_xlim(0.40, 0.92)   # final_v3: DZHK/HEEDB-MGH EHR-only CI starts at 0.447
    ax.grid(axis="x", lw=0.35, color="#DDDDDD", zorder=0)
    ax.set_axisbelow(True)
    ax.axvline(0.5, color=C_GREY, lw=0.6, ls=":", zorder=1)
    _draw_group_labels(ax, spans, x=label_x)
    return bottom


def figure2(out: Path, metrics: dict) -> None:
    """Discrimination of ECG-only, EHR-only and ECG+EHR models.

    Panel A is internal validation; panel B is external validation, with the MIMIC-fine-tuned
    and HEEDB-fine-tuned backbones kept as separate blocks rather than merged. Both panels
    share one AUROC axis so the arms can be compared directly across cohorts.
    """
    sub = ["ECG-only", "EHR-only", "ECG+EHR"]
    arms = ("ecg", "tab", "fus")

    internal = [("MIMIC-IV", "MIMIC|MIMIC-IV-ECG"),
                ("HEEDB-MGH", "HEEDB-MGH|HEEDB-MGH")]
    external = [("DZHK\nMIMIC-IV backbone", "DZHK|MIMIC-IV-ECG"),
                ("UKHD\nMIMIC-IV backbone", "Heidelberg|MIMIC-IV-ECG"),
                ("HEEDB-EUH\nMIMIC-IV backbone", "Emory|MIMIC-IV-ECG"),
                ("DZHK\nHEEDB-MGH backbone", "DZHK|HEEDB-MGH"),
                ("UKHD\nHEEDB-MGH backbone", "Heidelberg|HEEDB-MGH"),
                ("HEEDB-EUH\nHEEDB-MGH backbone", "Emory|HEEDB-MGH")]

    fig = plt.figure(figsize=(W_SUPP, 0.66 * W2))
    gs = fig.add_gridspec(2, 1, height_ratios=[6.6, 19.4], hspace=0.13,
                          left=0.245, right=0.985, top=0.895, bottom=0.105)
    axA = fig.add_subplot(gs[0])
    axB = fig.add_subplot(gs[1])

    _forest_panel(axA, internal, metrics, sub, arms)
    _forest_panel(axB, external, metrics, sub, arms)

    axA.tick_params(labelbottom=False)
    axB.set_xlabel("AUROC (95% CI)", labelpad=4)
    axA.set_title("A    Internal validation", loc="left", fontsize=7.6,
                  fontweight="bold", pad=5)
    axB.set_title("B    External validation", loc="left", fontsize=7.6,
                  fontweight="bold", pad=5)

    handles = [plt.Line2D([], [], color=ARM_STYLE[a]["color"],
                          marker=ARM_STYLE[a]["marker"], ls="-", lw=1.2, ms=4.2,
                          label=ARM_STYLE[a]["label"]) for a in arms]
    axB.legend(handles=handles, loc="lower right", handletextpad=0.5,
               borderaxespad=0.3, labelspacing=0.35, ncol=1, framealpha=1.0,
               frameon=True, edgecolor="none")

    save(fig, out, "FigureS1_discriminative_performance")


# --------------------------------------------------------------------------------------
# Figure 3 -- calibration of predicted 365-day MACE risk
# --------------------------------------------------------------------------------------
#: One calibration figure per fine-tuned backbone. The two backbones are separate model
#: families and are never pooled, so each gets its own four-panel figure: the internal
#: panel uses that backbone's own development cohort, and the three external panels use
#: that backbone's canonical external scores.
#: The 150,530-ECG HEEDB-MGH subsample is never used; only the full 1,267,343-ECG cohort.
#: The superseded `*_heedb` columns in results_dfs.pkl are never read (DZHK fusion AUROC
#: 0.7342 there vs 0.7599 in the canonical full12 re-run), and neither are the calibrated
#: arrays under outputs/calibration_v2/, which were built from those columns.
CAL_EXT = {
    "MIMIC backbone": {
        "DZHK": "outputs/dzhk_external_fusion784",
        "Heidelberg": "outputs/heidelberg_external_fusion784_ecglevel",
        "Emory": "outputs/emory_external_fusion784",
    },
    "HEEDB backbone": {
        "DZHK": "outputs/dzhk_external_fusion784_heedb_full12",
        "Heidelberg": "outputs/heidelberg_external_fusion784_heedb_full12_ecglevel",
        "Emory": "outputs/emory_external_fusion784_heedb_full12",
    },
}
MAPS_DIR = ROOT / "outputs/calibration_v2/maps"

#: compact arm names for the small calibration legends
CAL_SHORT = {
    "ECG+EHR (Fusion-784)": "ECG+EHR",
    "ECG-only": "ECG-only",
    "EHR-only (Tabular-16)": "EHR-only",
}


def _reliability(y: np.ndarray, p: np.ndarray, n_bins: int = 10):
    """Equal-count reliability bins, with Wilson 95% intervals for the observed rate."""
    order = np.argsort(p, kind="mergesort")
    y, p = y[order], p[order]
    edges = np.linspace(0, len(p), n_bins + 1).astype(int)
    xs, obs, lo, hi, sizes = [], [], [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a:
            continue
        yy, pp = y[a:b], p[a:b]
        n = len(yy)
        k = int(yy.sum())
        rate = k / n
        z = 1.96
        den = 1 + z * z / n
        centre = (rate + z * z / (2 * n)) / den
        half = z * np.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / den
        xs.append(float(pp.mean()))
        obs.append(rate)
        lo.append(max(0.0, centre - half))
        hi.append(min(1.0, centre + half))
        sizes.append(n)
    return (np.array(xs), np.array(obs), np.array(lo), np.array(hi), np.array(sizes))


def _oe_brier(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Observed:expected ratio and Brier score."""
    oe = float(np.mean(y) / max(np.mean(p), 1e-12))
    brier = float(np.mean((p - y) ** 2))
    return oe, brier


def _cal_panel(ax, title, curves, n_bins, diag_max):
    """curves: list of (label, y, p, colour, linestyle)."""
    lim = max(diag_max, 0.02)
    ax.plot([0, lim], [0, lim], color=C_GREY, lw=0.8, ls=":", zorder=1)
    for label, yv, pv, col, ls in curves:
        xs, obs, lo, hi, _ = _reliability(yv, pv, n_bins)
        ax.errorbar(xs, obs, yerr=[obs - lo, hi - obs], color=col, lw=1.2, ls=ls,
                    marker="o", ms=3.2, capsize=1.6, elinewidth=0.7, zorder=3,
                    label=label)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.plot([0, lim], [0, lim], color=C_GREY, lw=0.8, ls=":", zorder=1)
    ax.set_xlabel("Predicted 365-day MACE risk")
    ax.set_ylabel("Observed proportion")
    ax.set_title(title, fontsize=7.4, fontweight="bold", pad=5, loc="left")
    ax.grid(lw=0.35, color="#E4E4E4")
    ax.set_axisbelow(True)


def _fit_platt(raw: np.ndarray, calibrated: np.ndarray) -> tuple[float, float]:
    """Recover the Platt map that development applied: logit(cal) = a + b*logit(raw).

    Recovering it from the paired development columns rather than refitting avoids any
    dependence on the contaminated `outputs/calibration_v2/` arrays, and is exact: the
    residual R^2 is 1.0000 to 3e-8.
    """
    r = np.clip(raw.astype(float), 1e-6, 1 - 1e-6)
    c = np.clip(calibrated.astype(float), 1e-6, 1 - 1e-6)
    b, a = np.polyfit(logit(r), logit(c), 1)
    return float(b), float(a)


def _apply_platt(p: np.ndarray, b: float, a: float) -> np.ndarray:
    r = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return expit(a + b * logit(r))


def _joblib_platt(name: str) -> tuple[float, float]:
    """Slope and intercept of the val-split Platt map saved by the calibration run."""
    lr = joblib.load(MAPS_DIR / f"{name}.joblib")["platt"]
    return float(lr.coef_.ravel()[0]), float(lr.intercept_.ravel()[0])


def _cal_arms(backbone: str):
    """Internal labels, scores, per-arm Platt maps and the fusion map for one backbone.

    MIMIC backbone: the maps are the val-split Platt fits stored in
    ``outputs/calibration_v2/maps/``; they reproduce the isotonic-chosen calibration to
    two decimals on every arm.

    HEEDB backbone: the maps are recovered exactly from the paired raw/calibrated columns
    of the full-cohort downstream artifact (R^2 = 1.0000, max |err| = 3e-8), so they are by
    construction the transform development applied to these very scores. The saved
    ``heedb_ecg`` map is deliberately not used: it was fitted on an earlier ECG-only score
    and would leave the current scores at O:E 0.61 instead of 1.00.
    """
    if backbone == "MIMIC backbone":
        dm = pd.read_pickle(ROOT / "outputs/eval6full_mimic_rebuild/results_dfs.pkl")["MIMIC"]
        y = dm["y_true"].to_numpy().astype(int)
        spec = [("ECG+EHR (Fusion-784)", "prob_fusion", "mimic_fusion784", C_FUS),
                ("ECG-only", "prob_ecg_only", "mimic_ecg", C_ECG),
                ("EHR-only (Tabular-16)", "prob_tabular16", "mimic_tab16", C_EHR)]
        arms = [(lbl, dm[col].to_numpy().astype(float), _joblib_platt(name), c)
                for lbl, col, name, c in spec]
        return y, arms, arms[0][2]

    raw = np.load(ROOT / "outputs/heedb_full12_eval/preds_test.npz")
    cal = np.load(ROOT / "outputs/heedb_full12_downstream/calibrated_test.npz")
    tab = np.load(ROOT / "outputs/heedb_full12_downstream/tabular_preds.npz")
    y = raw["y"].astype(int)
    spec = [("ECG+EHR (Fusion-784)", raw["prob_fusion_raw"], cal["prob_fusion"], C_FUS),
            ("ECG-only", raw["prob_ecg_only"], cal["prob_ecg_only"], C_ECG),
            ("EHR-only (Tabular-16)", tab["test16"], cal["prob_tabular16"], C_EHR)]
    arms = [(lbl, np.asarray(r, dtype=float),
             _fit_platt(np.asarray(r, dtype=float), np.asarray(c, dtype=float)), col)
            for lbl, r, c, col in spec]
    return y, arms, arms[0][2]


def _curves_lim(curves, n_bins: int, floor: float = 0.08, cap: float = 1.0) -> float:
    """Axis ceiling that just contains the plotted bins, so the small panels stay legible."""
    top = 0.0
    for _lbl, yv, pv, _c, _ls in curves:
        xs, _obs, _lo, up, _n = _reliability(yv, pv, n_bins)
        top = max(top, float(np.max(xs)), float(np.max(up)))
    return min(cap, max(floor, float(np.ceil(top * 1.06 * 20) / 20)))   # 6 % headroom: no clipped markers


def figure3(out: Path) -> None:
    """Calibration of predicted 365-day MACE risk: two internal and three external panels.

    A and B are internal (MIMIC-IV-ECG, full HEEDB-MGH) and carry the three arms after their
    backbone's own map. C-E are the external cohorts and place the two fine-tuned backbones in
    the same panel, so their transport can be compared in one population instead of in two
    separate figures. Each map is fitted on its backbone's development validation split and is
    never refitted on external data.
    """
    specs = {}
    for bb in ("MIMIC backbone", "HEEDB backbone"):
        y_b, arms_b, _m = _cal_arms(bb)
        post, maps = [], []
        for lbl, r, (slope, icept), col in arms_b:
            post.append((lbl, y_b, _apply_platt(r, slope, icept), col))
            maps.append((slope, icept))
        specs[bb] = {"y": y_b, "arms": arms_b, "post": post, "n": len(y_b)}
        print(f"   {bb}: internal n={len(y_b):,}  Platt map (fusion) "
              f"slope={maps[0][0]:.4f} intercept={maps[0][1]:.4f}")

    fig = plt.figure(figsize=(W2, 0.95 * W2))
    outer = fig.add_gridspec(2, 1, height_ratios=[1, 1], hspace=0.40,
                             left=0.075, right=0.985, top=0.918, bottom=0.10)
    top = outer[0].subgridspec(1, 2, wspace=0.34)
    bot = outer[1].subgridspec(1, 3, wspace=0.56)
    axA, axB = fig.add_subplot(top[0]), fig.add_subplot(top[1])
    axC, axD, axE = [fig.add_subplot(bot[i]) for i in range(3)]

    # ---- panels A and B: internal, three arms, after that backbone's own map ----
    for ax, letter, bb, name in [
        (axA, "A", "MIMIC backbone", "MIMIC-IV"),
        (axB, "B", "HEEDB backbone", "HEEDB-MGH"),
    ]:
        sp = specs[bb]
        curves = [(CAL_SHORT.get(lbl, lbl), yv, pv, col, "-")
                  for lbl, yv, pv, col in sp["post"]]
        lab = []
        for (lbl, r, _m, _c), (_l2, _y2, pv, _c2) in zip(sp["arms"], sp["post"]):
            oe_r = _oe_brier(sp["y"], r)[0]
            oe_c = _oe_brier(sp["y"], pv)[0]
            lab.append(f"{CAL_SHORT.get(lbl, lbl)} (O:E {oe_c:.2f})")
            if lbl.startswith("ECG+EHR"):
                fus = (oe_r, oe_c)
        _cal_panel(ax, f"{letter}    Internal — {name}", curves, 10,
                   _curves_lim(curves, 10, floor=0.30))
        handles, _ = ax.get_legend_handles_labels()
        ax.legend(handles, lab, loc="lower right", handlelength=1.4,
                  handletextpad=0.5, borderaxespad=0.4, labelspacing=0.3,
                  fontsize=MIN_PT, framealpha=1.0, frameon=True, edgecolor="none")
        ax.text(0.03, 0.97,
                f"ECG+EHR, raw → after map\nO:E {fus[0]:.2f} → {fus[1]:.2f}",
                transform=ax.transAxes, ha="left", va="top", fontsize=MIN_PT,
                color=C_GREY, linespacing=1.5,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#DDDDDD", lw=0.4))

    # ---- panels C-E: external, both backbones compared in the same population ---
    for ax, letter, cohort in [(axC, "C", "DZHK"), (axD, "D", "Heidelberg"),
                               (axE, "E", "Emory")]:
        curves, oes, briers = [], [], []
        for bb, col in [("MIMIC backbone", C_MIMIC), ("HEEDB backbone", C_HEEDB)]:
            d = ROOT / CAL_EXT[bb][cohort]
            y_ex = np.load(d / "targets.npy").astype(int)
            p_raw = np.load(d / "prob_fusion784.npy").astype(float)
            slope, icept = specs[bb]["arms"][0][2]
            p_cal = _apply_platt(p_raw, slope, icept)
            curves.append(({"MIMIC backbone": "MIMIC-IV backbone", "HEEDB backbone": "HEEDB-MGH backbone"}[bb], y_ex, p_cal, col, "-"))
            oes.append((_oe_brier(y_ex, p_raw)[0], _oe_brier(y_ex, p_cal)[0]))
            briers.append((_oe_brier(y_ex, p_raw)[1], _oe_brier(y_ex, p_cal)[1]))
        nb = 10 if len(curves[0][1]) >= 10000 else 5
        _cal_panel(ax, f"{letter}    External — {DISPLAY[cohort]}", curves, nb,
                   _curves_lim(curves, nb, floor=0.10))
        ax.text(0.03, 0.97,
                "O:E raw→cal (Brier)\n"
                f"MIMIC-IV   {oes[0][0]:.2f}→{oes[0][1]:.2f} ({briers[0][0]:.2f}→{briers[0][1]:.2f})\n"
                f"HEEDB-MGH  {oes[1][0]:.2f}→{oes[1][1]:.2f} ({briers[1][0]:.2f}→{briers[1][1]:.2f})",
                transform=ax.transAxes, ha="left", va="top", fontsize=MIN_PT,
                color=C_GREY, linespacing=1.5,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#DDDDDD", lw=0.4))
        if letter == "C":
            ax.legend(loc="center right", handlelength=1.4, handletextpad=0.5,
                      borderaxespad=0.4, labelspacing=0.3, fontsize=MIN_PT,
                      framealpha=1.0, frameon=True, edgecolor="none")

    save(fig, out, "FigureS3_calibration")


# --------------------------------------------------------------------------------------
def figure_zero_shot(out: Path, metrics: dict) -> None:
    """Zero-shot generalisation of each backbone: ECG-only vs fusion.

    One panel per fine-tuned backbone. The development cohort sits first, then the external
    cohorts in descending size, so the reader sees discrimination fall left to right. The two
    panels share one AUROC axis, which is the point of the figure: the HEEDB-MGH backbone is
    uniformly higher, and fusion is not uniformly above ECG-only.

    Bars carry 95 % percentile-bootstrap intervals from the same 1000-replicate resampling as
    Table 2. No explanatory text is drawn inside the image -- per the journal guidelines the
    description belongs in the figure legend.
    """
    panels = [
        ("A    MIMIC-IV backbone", "MIMIC-IV-ECG",
         [("MIMIC-IV", "MIMIC"), ("HEEDB-EUH", "Emory"),
          ("UKHD", "Heidelberg"), ("DZHK", "DZHK")]),
        ("B    HEEDB-MGH backbone", "HEEDB-MGH",
         [("HEEDB-MGH", "HEEDB-MGH"), ("HEEDB-EUH", "Emory"),
          ("UKHD", "Heidelberg"), ("DZHK", "DZHK")]),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(W_SUPP, 0.42 * W2), sharey=True)
    width = 0.36
    arms = [("ecg", C_ECG, "ECG-only"), ("fus", C_FUS, "ECG+EHR")]

    lo_all, hi_all = 1.0, 0.0
    for ax, (title, backbone, cohorts) in zip(axes, panels):
        x = np.arange(len(cohorts), dtype=float)
        for j, (arm, colour, _label) in enumerate(arms):
            vals, errs = [], []
            for k, (_disp, key) in enumerate(cohorts):
                m = metrics[f"{key}|{backbone}"]["arms"][arm]
                vals.append(m["auroc"])
                errs.append([m["auroc"] - m["auroc_ci"][0], m["auroc_ci"][1] - m["auroc"]])
            errs = np.asarray(errs).T
            xpos = x + (j - 0.5) * width
            ax.bar(xpos, vals, width, color=colour, edgecolor="white", linewidth=0.5,
                   zorder=2, label=_label)
            ax.errorbar(xpos, vals, yerr=errs, fmt="none", ecolor="#333333",
                        elinewidth=0.7, capsize=1.8, capthick=0.7, zorder=3)
            for xp, v, e in zip(xpos, vals, errs.T):
                ax.text(xp, v + e[1] + 0.004, f"{v:.3f}", ha="center", va="bottom",
                        fontsize=6.0, color="#222222")
            lo_all = min(lo_all, min(v - e[0] for v, e in zip(vals, errs.T)))
            hi_all = max(hi_all, max(v + e[1] for v, e in zip(vals, errs.T)))

        ax.set_xticks(x)
        ax.set_xticklabels(
            [f"{d}\n(n={metrics[f'{k}|{backbone}']['n']:,})" for d, k in cohorts],
            fontsize=6.4, linespacing=1.35)
        ax.set_title(title, loc="left", fontsize=7.6, fontweight="bold", pad=5)
        ax.grid(axis="y", lw=0.35, color="#E4E4E4", zorder=0)
        ax.set_axisbelow(True)
        ax.set_xlim(-0.62, len(cohorts) - 0.38)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    axes[0].set_ylabel("AUROC", fontsize=7.5)
    axes[0].set_ylim(max(0.0, np.floor((lo_all - 0.02) * 100) / 100),
                     np.ceil((hi_all + 0.02) * 100) / 100)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.55, 0.995), fontsize=6.8, handlelength=1.3,
               handletextpad=0.5, columnspacing=2.2)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.855, bottom=0.145, wspace=0.10)
    save(fig, out, "FigureS2_zero_shot_generalization")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", type=Path,
                    default=ROOT / "report/tables/paper_metrics.json")
    ap.add_argument("--out", type=Path, default=ROOT / "report/figures")
    # "3" (old FigureS3_calibration) is superseded by make_calibration_explainability_figures.py
    ap.add_argument("--only", default="1,2,4,5,S,S3,S4")
    ap.add_argument("--subgroup-values", type=Path, default=None,
                    help="redraw Figures S4/S5 from FigureS4_values.json / FigureS5_values.json in this folder")
    ap.add_argument("--km-values", type=Path, default=None,
                    help="redraw Figure 3 from this Figure3_values.json instead of recomputing")
    ap.add_argument("--patient-clustered", action="store_true",
                    help="kept for old run scripts; patient-clustered is now the default")
    args = ap.parse_args()

    apply_style()
    want = set(args.only.split(","))
    if args.patient_clustered:
        global PATIENT_CLUSTERED
        PATIENT_CLUSTERED = True

    metrics = None
    if {"2", "S3", "S4"} & want:
        if not args.metrics.exists():
            print(f"  ! {args.metrics} missing -- run build_paper_assets.py first")
        else:
            metrics = load_metrics(args.metrics)

    if "1" in want:
        print("Figure 1 ..."); figure1(args.out)

    if "2" in want and metrics is not None:
        print("Figure 2 ..."); figure2(args.out, metrics)

    if "3" in want:
        print("Figure 3 ..."); figure3(args.out)

    if "4" in want:
        print("Figure 3 (Kaplan-Meier) ...")
        with plt.rc_context(MATH_SANS):
            figure4(args.out, args.km_values)

    if "5" in want:
        print("Figure 5 ...")
        _p3 = ROOT / "outputs/runs/ablation_stats_v3/ablation_stats.json"   # final_v3: MIMIC-IV pair on cohort v3
        _ap = _p3 if (ROOT / "cohort_sizes.json").exists() and _p3.exists() else ROOT / "outputs/runs/ablation_stats/ablation_stats.json"
        print(f"   ablation: {_ap}")
        abl = json.load(open(_ap))
        figure5(args.out, abl)

    if "S" in want:
        print("Subgroup KM figures ...")
        with plt.rc_context(MATH_SANS):
            figure_subgroups(args.out, args.subgroup_values)

    if "S3" in want and metrics is not None:
        print("Figure S3 (incremental contrasts) ...")
        figure_incremental(args.out, metrics, "A")

    if "S4" in want and metrics is not None:
        print("Figure S4 (zero-shot generalisation) ...")
        figure_zero_shot(args.out, metrics)

    print("done.")


if __name__ == "__main__":
    main()
