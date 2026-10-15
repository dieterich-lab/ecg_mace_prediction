"""fig_layout.py — shared paper-figure geometry.

Why this module exists
----------------------
Journal figures are scaled to a fixed **page width** (~7 in single column,
~7.2 in double). What determines whether a panel is legible is therefore not the
figure's nominal inches but **how many panels share a row**: a 28-inch figure with
4 panels in one row is reduced ~4x when placed on the page, so each panel lands at
~1.75 in — illegible. The same 4 panels in a 2x2 grid at 14 in are reduced only
~2x, landing at ~3.5 in per panel.

So the rule enforced here is: **at most `ncols=2` panels per row** for multi-panel
figures. Callers pass the panel count and get back a figure whose geometry keeps
each panel large after downscaling.

Not a plotting library — just geometry, so every figure in the pipeline agrees.
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
from matplotlib.axes import Axes

# Panel footprint used to size the figure. Chosen so that after the ~2x reduction
# from a 2-column layout onto a 7.2 in page, each panel is roughly a 3.5 x 3.0 in
# quadrant — the size at which 8 pt axis labels and line weights stay readable.
PANEL_W = 5.0
PANEL_H = 4.2

MAX_COLS = 2


def grid_shape(n_panels: int, ncols: int = MAX_COLS) -> tuple[int, int]:
    """Rows/cols needed for `n_panels` panels at at most `ncols` per row."""
    n = max(1, int(n_panels))
    ncols = max(1, int(ncols))
    return math.ceil(n / ncols), ncols


def paper_grid(n_panels: int, ncols: int = MAX_COLS,
               panel_w: float = PANEL_W, panel_h: float = PANEL_H,
               squeeze: bool = False, **kw) -> tuple[plt.Figure, object]:
    """Figure + axes array laid out with at most `ncols` panels per row.

    Always returns an indexable axes array (2-D unless `squeeze=True`), matching
    the `plt.subplots(..., squeeze=False)` convention used across the pipeline.
    Trailing cells in the last row are created but should be hidden by the caller
    via `hide_unused(axes, k)`.
    """
    nrows, ncols = grid_shape(n_panels, ncols)
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(panel_w * ncols, panel_h * nrows),
                             squeeze=squeeze, **kw)
    return fig, axes


def flat_axes(axes) -> list[Axes]:
    """Flatten whatever `plt.subplots` returned into a plain list of Axes."""
    if isinstance(axes, Axes):
        return [axes]
    try:
        return list(axes.ravel())
    except AttributeError:
        return list(axes)


def hide_unused(axes, n_used: int) -> None:
    """Turn off the axes beyond the `n_used` real panels (grid padding cells)."""
    for ax in flat_axes(axes)[n_used:]:
        ax.axis("off")


def suptitle(fig, text: str, **kw) -> None:
    """Consistent figure-level title spacing for the multi-row layouts."""
    kw.setdefault("fontsize", 12)
    fig.suptitle(text, **kw)


def save(fig, path, dpi: int = 300, tight: bool = True) -> None:
    """Save + close with the pipeline's standard settings."""
    if tight:
        fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
