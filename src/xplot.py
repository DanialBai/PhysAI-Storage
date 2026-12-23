"""Figure conventions for this article.

Journal form: no in-figure titles, bold lower-case panel labels, the caption
carries the reading. Colour does one job per figure and follows the entity.

The three real quantities keep the same colour everywhere:
    pv_yield                blue
    controlled_load         orange
    household_consumption   aqua
These are the first three slots of the validated categorical palette; they
pass colour-vision separation on all pairs on a white surface. Aqua sits just
under 3:1 contrast against white, so every series is also labelled directly.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#ffffff"
NEUTRAL = "#b5b3ab"          # a mark that belongs to no entity

BLUE, ORANGE = "#2a78d6", "#eb6834"
COLOUR = {"pv_yield": BLUE, "controlled_load": ORANGE,
          "household_consumption": "#1baf7a"}
LIGHT_BLUE = "#86b6ef"       # second step of the blue ramp, for an ordered pair
LABEL = {"pv_yield": "PV yield", "controlled_load": "water heater",
         "household_consumption": "household use"}


def typography(scale=1.0):
    """Font settings for a figure printed at the article's standard width."""
    return {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.5 * scale, "axes.labelsize": 7.5 * scale,
        "xtick.labelsize": 7 * scale, "ytick.labelsize": 7 * scale,
        "legend.fontsize": 7 * scale,
    }


def style():
    plt.rcParams.update({
        **typography(),
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True,
        "xtick.major.size": 0, "ytick.major.size": 0,
        "lines.linewidth": 1.6, "lines.markersize": 4.5,
        "lines.markeredgecolor": SURFACE, "lines.markeredgewidth": 0.9,
        "legend.frameon": False, "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def panel(ax, letter, x=-0.16, y=1.06, size=10):
    """Bold lower-case panel label outside the top-left corner of the axes."""
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=size,
            fontweight="bold", ha="left", va="bottom", color=INK)


def rbar(ax, x, v, w, colour, radius_px=3.0):
    """A thin bar from zero to v: square at the baseline, rounded at the data end.

    Call after the axis limits are final, because the corner radius is set in
    pixels and converted through the current data transform.
    """
    if v == 0:
        return
    fig = ax.figure
    fig.canvas.draw()
    p0 = ax.transData.transform((0, 0))
    p1 = ax.transData.transform((1, 1))
    sx, sy = abs(p1[0] - p0[0]), abs(p1[1] - p0[1])        # pixels per data unit
    rx = min(radius_px / sx, w / 2)
    ry = rx * sx / sy
    if abs(v) <= 2 * ry:                                    # too short to round
        ax.add_patch(Rectangle((x - w / 2, min(0, v)), w, abs(v), color=colour, lw=0))
        return
    ax.add_patch(FancyBboxPatch((x - w / 2, min(0, v)), w, abs(v),
                                boxstyle=f"round,pad=0,rounding_size={rx}",
                                mutation_aspect=sx / sy, fc=colour, ec="none", lw=0))
    half = abs(v) / 2
    ax.add_patch(Rectangle((x - w / 2, 0 if v > 0 else -half), w, half, color=colour, lw=0))


def save(fig, out_dir, name):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.pdf")
    fig.savefig(out_dir / f"{name}.png", dpi=300)
    plt.close(fig)
