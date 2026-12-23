#!/usr/bin/env python3
"""X04 figure --- hidden condition in three real quantities, and whose weight to borrow.

Reads data/runs/x04_anatomy/summary.json only; draws outputs/x04_anatomy.{pdf,png}.

    a  how far a site typically moves from where it was, by years elapsed
    b  events: a spike goes and comes back, a step moves and stays
    c  photovoltaic yield by installation cohort: weather, not ageing
    d  how much weight a short record deserves, by weeks of record
    e  two weeks of record: skill by whose fleet supplied the weight
    f  the cost of a borrowed weight, predicted before against realised after

Run:  conda run --no-capture-output -n fleet python src/x04_plots.py [out_dir]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from xcommon import OUTPUTS, RUNS
from xplot import (AXIS, COLOUR, GRID, INK, INK2, LABEL, LIGHT_BLUE, MUTED, NEUTRAL,
                   SURFACE, panel, plt, rbar, save, style)

NAMES = ["pv_yield", "controlled_load", "household_consumption"]


def main(out_dir: Path):
    S = json.loads((RUNS / "x04_anatomy" / "summary.json").read_text())
    A = S["anatomy"]
    style()
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.9))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.94, bottom=0.10, wspace=0.42, hspace=0.50)

    # ---- a: typical movement after h years (robust sd of the h-year change)
    ax = axs[0, 0]
    ends = {}
    for k in NAMES:
        v = np.array(A[k]["variogram_robust"])
        h = np.arange(1, len(v) + 1)
        m = 100 * np.sqrt(2 * v)
        ax.plot(h, m, "-o", color=COLOUR[k], clip_on=False, zorder=3)
        ends[k] = (h[-1], m[-1])
    ax.set_xlim(0.6, 7.4)
    ax.set_ylim(0, 45)
    ax.set_xticks(range(1, 8))
    ax.set_xlabel("years elapsed")
    ax.set_ylabel("typical change of a site (%)")
    mid = {k: 100 * np.sqrt(2 * np.array(A[k]["variogram_robust"])) for k in NAMES}
    ax.annotate(LABEL["controlled_load"], (4, mid["controlled_load"][3]), xytext=(-5, 7),
                textcoords="offset points", ha="right", va="bottom", color=INK2, fontsize=7)
    ax.annotate(LABEL["household_consumption"], (5, mid["household_consumption"][4]), xytext=(5, -8),
                textcoords="offset points", ha="left", va="top", color=INK2, fontsize=7)
    ax.annotate(LABEL["pv_yield"], ends["pv_yield"], xytext=(6, 2),
                textcoords="offset points", ha="left", va="center", color=INK2, fontsize=7)
    panel(ax, "a")

    # ---- b: events per 100 site-years, spike against step
    ax = axs[0, 1]
    for i, k in enumerate(NAMES):
        ev = A[k]["events"]
        y = 2 - i
        sp, st = 100 * ev["spike_rate"], 100 * ev["step_rate"]
        ax.plot([sp, st], [y, y], color=COLOUR[k], lw=1.2, zorder=2, solid_capstyle="round")
        ax.plot(sp, y, "o", ms=6.5, mfc=SURFACE, mec=COLOUR[k], mew=1.6, zorder=3)
        ax.plot(st, y, "o", ms=6.5, mfc=COLOUR[k], mec=SURFACE, mew=0.9, zorder=4)
    ax.set_yticks([2, 1, 0])
    ax.set_yticklabels([LABEL[k] for k in NAMES])
    ax.set_ylim(-0.6, 3.75)
    ax.set_xlim(0, 3.6)
    ax.set_xlabel("events per 100 site-years")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.grid(axis="y", visible=False)
    ax.plot([], [], "o", ms=6, mfc=SURFACE, mec=INK2, mew=1.4, label="spike: goes and comes back")
    ax.plot([], [], "o", ms=6, mfc=INK2, mec=SURFACE, mew=0.9, label="step: moves and stays")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.02), ncol=1, handletextpad=0.3,
              borderaxespad=0.0, labelspacing=0.25)
    panel(ax, "b")

    # ---- c: PV yield by installation cohort
    ax = axs[0, 2]
    co = S["pv_ageing"]["cohort_medians"]
    yrs = A["pv_yield"]["years"]
    y10 = np.array([np.nan if v is None else v for v in co["2010"]["median_yield"]], dtype=float)
    y11 = np.array([np.nan if v is None else v for v in co["2011"]["median_yield"]], dtype=float)
    ref = y10[0] * (1 - 0.005) ** (np.array(yrs) - yrs[0])
    ax.plot(yrs, ref, "-", color=MUTED, lw=1.0, zorder=2)
    ax.plot(yrs, y10, "-o", color=COLOUR["pv_yield"], zorder=4, clip_on=False, label="installed 2010")
    ax.plot(yrs, y11, "-o", color=LIGHT_BLUE, zorder=3, clip_on=False, label="installed 2011")
    ax.set_xticks(yrs)
    ax.set_xlim(yrs[0] - 0.3, yrs[-1] + 0.3)
    ax.set_ylim(1200, 1400)
    ax.set_ylabel("median yield (kWh per kW)")
    ax.annotate("ageing at 0.5% a year", (yrs[-1], ref[-1]), xytext=(0, -6), textcoords="offset points",
                ha="right", va="top", color=INK2, fontsize=7)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.02), handlelength=1.6, borderaxespad=0.0,
              labelspacing=0.25)
    panel(ax, "c")

    # ---- d: the weight a short record deserves
    ax = axs[1, 0]
    W = S["weight_weekly"]
    weeks = [int(n) for n in W]
    wend = {}
    for k in NAMES:
        w = [W[str(n)][k]["weight"] for n in weeks]
        ax.plot(weeks, w, "-o", color=COLOUR[k], clip_on=False, zorder=3)
        wend[k] = w
    ax.set_xscale("log")
    ax.set_xticks(weeks)
    ax.set_xticklabels([str(n) for n in weeks])
    ax.minorticks_off()
    ax.set_xlim(0.8, 65)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("weeks of record")
    ax.set_ylabel("weight on the site's own record")
    # the three curves run too close for labels on the marks; the lower right is empty
    hs = [plt.Line2D([], [], marker="o", ls="-", color=COLOUR[k], label=LABEL[k])
          for k in ("controlled_load", "household_consumption", "pv_yield")]
    ax.legend(handles=hs, loc="lower right", bbox_to_anchor=(1.0, 0.02), handlelength=1.6,
              labelspacing=0.25, borderaxespad=0.0)
    panel(ax, "d")

    # ---- e: two weeks of record, skill by whose fleet supplied the weight
    ax = axs[1, 1]
    r2 = W["2"]
    bw = 0.17
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(-60, 80)
    ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
    bars = []
    for gi, k in enumerate(NAMES):
        others = [o for o in NAMES if o != k]
        seq = [("self", NEUTRAL)] + [("own", COLOUR[k])] + [(f"from_{o}", COLOUR[o]) for o in others]
        for bi, (key, col) in enumerate(seq):
            bars.append((gi + (bi - 1.5) * (bw + 0.035), 100 * r2[k][key], col))
    ax.set_xticks(range(3))
    ax.set_xticklabels([LABEL[k].replace(" ", "\n") for k in NAMES])
    ax.set_ylabel("skill at unseen sites (%)")
    for x, v, col in bars:
        rbar(ax, x, v, bw, col)
    for x, v, col in bars:
        if v < 0:
            ax.text(x, v - 3, f"{v:.0f}", ha="center", va="top", fontsize=6.3, color=INK2)
    from matplotlib.patches import Patch
    hs = [Patch(fc=NEUTRAL, ec="none", label="no fleet")] + \
         [Patch(fc=COLOUR[k], ec="none", label=LABEL[k]) for k in NAMES]
    ax.legend(handles=hs, title="weight learned from", title_fontsize=7, loc="lower right",
              bbox_to_anchor=(1.02, 0.0), handlelength=0.9, handleheight=0.8, labelspacing=0.2,
              borderaxespad=0.1, alignment="left")
    panel(ax, "e")

    # ---- f: predicted against realised cost of borrowing
    ax = axs[1, 2]
    T = S["transfer_cost_check"]
    lim = 46
    ax.plot([0, lim], [0, lim], color=AXIS, lw=0.8, zorder=1)
    for p in T["cell_points"]:
        ax.plot(100 * p["predicted"], 100 * p["realised"], "o", color=COLOUR[p["target"]],
                ms=4.6, zorder=3, clip_on=False)
    ax.set_xlim(0, lim)
    ax.set_ylim(-2, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("cost predicted beforehand (points)")
    ax.set_ylabel("cost realised (points of skill)")
    ax.grid(axis="x", color=GRID, lw=0.6)
    hs = [plt.Line2D([], [], marker="o", ls="", color=COLOUR[k], ms=4.6, label=LABEL[k]) for k in NAMES]
    ax.legend(handles=hs, title="borrowed for", title_fontsize=7, loc="upper left",
              bbox_to_anchor=(0.0, 1.02), handletextpad=0.2, labelspacing=0.2, borderaxespad=0.0,
              alignment="left")
    panel(ax, "f")

    save(fig, out_dir, "x04_anatomy")
    print(f"[x04] wrote {out_dir / 'x04_anatomy.pdf'} and .png")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else OUTPUTS)
