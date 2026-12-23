#!/usr/bin/env python3
"""X24 --- the article's figures, drawn from the run summaries.

Every number drawn is read from data/runs/*/summary.json; nothing is typed in.
Cross-fitted (three folds); battery and hydrogen unit in the monthly view, the
tank from its heater's interval record. The hydrogen embodiment is constructed.

    fig1_concept     a  the operator's annual decision and its information sources
                     b  what the operator's own model says each channel is
                        worth, for the two electricity-in, electricity-out
                        embodiments
    (Fig. 2 is outputs/x04_anatomy.pdf, the real record; drawn by x04_plots.py.)
    fig3_ladders     a  the ladder in four worlds: share of the cost of not
                        knowing that each kind of rule removes
                     b  what a settlement shows of the asset, by its age
                     c  the same rule seeing less: hourly meter against monthly
                        totals
    fig4_transfer    a  the matrix: a borrowed slope, borrowed channel rates,
                        and a slope the target fleet checks, for six directed
                        pairs and the tank
                     b  where the level comes from, for the pair whose slopes agree
    fig5_cold_start  a  the first three years of a new technology, against the
                        size of its fleet
                     b  the whole life, with a prior that is too steep
                     c  what a decision loses, by how long the fleet's record is
    fig6_ratio       a  the probe: a slope at a multiple of the target's own;
                        the real transfers at the multiple each carries
                     b  foreseen against measured, for the six pairs
                     c  the same in the changed worlds (E7): five, and a sixth added afterwards
    fig5_cold_start_e8, fig6_ratio_e8   (functions fig5e, fig6e) the two above redrawn
                     with the first batch on the cluster (E8, WORLD_SPEC.md section
                     12): two hundred fleets of each size with the spread across
                     them, a hundred worlds drawn afresh, and real transfers at
                     the ratios of the rate family. Written under new names; they
                     do not replace the reviewed figures. They need the runs
                     x21_cold200 and x27_batch.
    figS1_views      (Supplementary Fig. 1) what the record must contain
                     a  the battery's rules under four records of the site
                     b  what a settlement shows of the asset by its age, with
                        monthly totals and with the bill only

Colour follows what is borrowed or told: blue for what is learned from
outcomes or a borrowed slope, orange for what is told or for channel rates;
the target's own rules are ink and grey. Worlds are told apart by position,
line style and label, never by colour. The pair blue/orange and the two-step
blue ramp pass the palette validator on a white surface.

Run:  conda run --no-capture-output -n fleet python src/x24_figures.py [fig1 fig3 ...] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from xcommon import BASE_RUNS, OUTPUTS, VARIANTS
from xplot import AXIS, BLUE, GRID, INK, INK2, LIGHT_BLUE, MUTED, NEUTRAL, ORANGE, SURFACE, panel, plt, save, style
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

NAME = {"battery": "battery", "h2": "hydrogen", "h2fast": "fast hydrogen"}
LONG = {"battery": "battery", "h2": "hydrogen unit", "h2fast": "hydrogen unit,\nageing faster", "tank": "hot-water tank"}
LOOK = {"battery": dict(color=MUTED, lw=1.4, ls="-"), "h2": dict(color=INK, lw=1.8, ls="-"), "h2fast": dict(color=INK, lw=1.4, ls=(0, (4, 2)))}
LADDER = {"battery": "x08_views_folds3", "h2": "x18_h2_folds3", "h2fast": "x19_h2_folds3"}
VIEW = "monthly"
MIN_N = 30


def load(run, root=BASE_RUNS):
    return json.loads((root / run / "summary.json").read_text())


def arrow_off(ax, x, y, value, colour, floor, horizontal=True):
    """A mark off the scale: an arrow at the edge with the number beside it."""
    if horizontal:
        span = ax.get_xlim()[1] - ax.get_xlim()[0]
        ax.annotate("", xy=(floor + 0.012 * span, y), xytext=(floor + 0.15 * span, y),
                    arrowprops=dict(arrowstyle="-|>", color=colour, lw=1.2, mutation_scale=7))
        ax.text(floor + 0.165 * span, y, f"−{abs(value):.0f}", ha="left", va="center", fontsize=6.4, color=INK2)
    else:
        span = ax.get_ylim()[1] - ax.get_ylim()[0]
        ax.annotate("", xy=(x, floor + 0.012 * span), xytext=(x, floor + 0.17 * span),
                    arrowprops=dict(arrowstyle="-|>", color=colour, lw=1.2, mutation_scale=7))
        ax.text(x - 0.1, floor + 0.09 * span, f"−{abs(value):.0f}", ha="right", va="center", fontsize=6.4, color=INK2)


def hbar(ax, y, v, h, colour, radius_px=3.0):
    """A thin horizontal bar from zero to v: square at the baseline, rounded at the data end."""
    if v <= 0:
        return
    fig = ax.figure
    fig.canvas.draw()
    p0, p1 = ax.transData.transform((0, 0)), ax.transData.transform((1, 1))
    sx, sy = abs(p1[0] - p0[0]), abs(p1[1] - p0[1])
    ry = min(radius_px / sy, h / 2)
    rx = ry * sy / sx
    if v <= 2 * rx:
        ax.add_patch(Rectangle((0, y - h / 2), v, h, color=colour, lw=0))
        return
    ax.add_patch(FancyBboxPatch((0, y - h / 2), v, h, boxstyle=f"round,pad=0,rounding_size={ry}", mutation_aspect=sx / sy,
                                fc=colour, ec="none", lw=0))
    ax.add_patch(Rectangle((0, y - h / 2), v / 2, h, color=colour, lw=0))


# ------------------------------------------------ Storage decision diagram
def fig1(out):
    S = load("x21_transfer")
    fig = plt.figure(figsize=(7.2, 3.1))
    ax = fig.add_axes([0.035, 0.05, 0.56, 0.86])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    box = dict(boxstyle="round,pad=0.012,rounding_size=0.02", fc=SURFACE, ec=AXIS, lw=0.9)
    blocks = [
        (0.00, "dispatch model", "quotes savings\nfor an as-new unit"),
        (0.355, "annual decision", "keep, replace\nor retire the unit"),
        (0.71, "settlement", "bill for the unit\nin service"),
    ]
    for x0, head, body in blocks:
        ax.add_patch(FancyBboxPatch((x0 + 0.012, 0.69), 0.265, 0.25, **box))
        ax.text(x0 + 0.145, 0.885, head, ha="center", va="center", fontsize=7.4, fontweight="bold", color=INK)
        ax.text(x0 + 0.145, 0.775, body, ha="center", va="center", fontsize=6.6, color=INK2, linespacing=1.25)
    for x0 in (0.292, 0.647):
        ax.add_patch(FancyArrowPatch((x0, 0.815), (x0 + 0.06, 0.815), arrowstyle="-|>", mutation_scale=8, lw=1.0, color=INK2))
    ax.add_patch(FancyArrowPatch((0.855, 0.675), (0.145, 0.675), connectionstyle="arc3,rad=-0.16", arrowstyle="-|>", mutation_scale=8,
                                 lw=1.0, color=BLUE))
    ax.text(0.5, 0.555, "Use the savings shortfall to revise the next valuation", ha="center", va="center",
            fontsize=6.6, color=INK)
    ax.text(0.5, 0.395, "Information available to the operator", ha="center", va="center",
            fontsize=7.1, fontweight="bold", color=INK)
    sources = [
        ("L0", "initial site\nreadings"),
        ("L1", "updated site\nreadings"),
        ("L2", "this site's\nrecords"),
        ("L3", "fleet records\n(same technology)"),
        ("L4", "fleet records\n(other technology)"),
    ]
    for k, (name, body) in enumerate(sources):
        x0 = 0.012 + 0.198 * k
        ax.text(x0 + 0.09, 0.26, name, ha="center", va="center", fontsize=7.0, fontweight="bold", color=INK)
        ax.plot([x0, x0 + 0.18], [0.21, 0.21], lw=0.75, color=AXIS)
        ax.text(x0 + 0.09, 0.105, body, ha="center", va="center", fontsize=6.2, color=INK2, linespacing=1.2)
    panel(ax, "a", x=-0.035, y=0.985)

    share = {w: S["targets"][w]["knowledge"][VIEW]["fleets"][w]["share"] for w in ("battery", "h2")}
    ages = {"battery": (True, False, True), "h2": (False, False, True)}       # the channels in which the asset's condition is hidden
    chan = ("capacity", "power", "efficiency")
    xmax = 3.25
    for k, w in enumerate(("battery", "h2")):
        a2 = fig.add_axes([0.725, 0.585 - 0.44 * k, 0.26, 0.29])
        a2.set_xlim(0, xmax)
        a2.set_ylim(-0.6, 2.6)
        a2.set_yticks([2, 1, 0])
        a2.set_yticklabels(chan, fontsize=6.8)
        a2.grid(axis="x", color=GRID, lw=0.6)
        a2.grid(axis="y", visible=False)
        a2.set_xticks([0, 1, 2])
        if k == 0:
            a2.set_xticklabels([])
            panel(a2, "b", x=-0.42, y=1.16)
        else:
            a2.set_xlabel("worth of the whole channel\n(multiple of the as-new saving)")
        for j, v in enumerate(share[w]):
            y = 2 - j
            hbar(a2, y, v, 0.42, BLUE)
            a2.text(max(v, 0.0) + 0.07, y, f"{v:.2f}", va="center", ha="left", fontsize=6.3, color=INK2)
            if ages[w][j]:                                           # the asset's condition is hidden in this channel
                a2.plot(max(v, 0.0) + 0.52, y, marker="D", ms=4.2, color=INK, lw=0, clip_on=False)
        a2.text(0.0, 2.75, LONG[w].replace("\n", " "), ha="left", va="bottom", fontsize=7.0, color=INK)
        if k == 0:
            a2.plot(1.32, 3.02, marker="D", ms=4.2, color=INK, lw=0, clip_on=False)
            a2.text(1.42, 3.02, "condition hidden here", ha="left", va="center", fontsize=6.3, color=INK)
    save(fig, out, "fig1_concept")


# ------------------------------------------------------------------ Fig. 3
def fig3(out):
    S = load("x21_transfer")
    L = {w: load(run) for w, run in LADDER.items()}
    T = load("x15_tank_same_folds3")
    nominal = ("nom90", "nom80", "nom70", "nom60")
    rows = ["own record", "fleet record", "fleet, straight line", "fleet + own", "supplied curve\n(best tried)", "state sensor", "sensor + law"]
    told = (False, False, False, False, True, True, True)
    val, cost = {}, {}
    for w in LADDER:
        c = L[w]["closed_loop"][f"{VIEW}_all"]
        sh = lambda r: 100 * (1 - c[r]["lost_to_truth"] / c["base"]["lost_to_truth"])
        val[w] = [sh("own"), sh("fleet"), 100 * S["targets"][w]["views"][VIEW]["closed_loop"]["line"]["removed"], sh("fleet_own"),
                  max(sh(r) for r in nominal), sh("sensor"), sh("sensor_law")]
        cost[w] = c["base"]["lost_to_truth"]
    c = T["closed_loop"]["all"]
    sh = lambda r: 100 * (1 - c[r]["above_truth"] / c["base"]["above_truth"])
    val["tank"] = [sh("own"), sh("fleet"), None, sh("fleet_own"), max(sh("nom1"), sh("nom3")), sh("sensor"), sh("sensor_law")]
    cost["tank"] = c["base"]["above_truth"]

    fig = plt.figure(figsize=(7.2, 5.7))
    top = fig.add_gridspec(1, 4, left=0.17, right=0.985, top=0.885, bottom=0.565, wspace=0.12)
    bot = fig.add_gridspec(1, 2, left=0.085, right=0.985, top=0.44, bottom=0.085, wspace=0.52, width_ratios=[1.0, 0.95])
    ys = np.arange(len(rows))[::-1]
    floor = -62.0
    for k, w in enumerate(("battery", "h2", "h2fast", "tank")):
        ax = fig.add_subplot(top[0, k])
        ax.set_xlim(floor, 108)
        ax.set_ylim(-0.7, len(rows) - 0.3)
        ax.axvline(0, color=AXIS, lw=0.8, zorder=1)
        for y, v, t in zip(ys, val[w], told):
            if v is None:
                continue
            col = ORANGE if t else BLUE
            if v < floor:
                arrow_off(ax, None, y, v, col, floor)
            else:
                ax.plot(v, y, "o", ms=5.6, color=col, zorder=3)
        ax.set_yticks(ys)
        ax.set_yticklabels(rows if k == 0 else [], fontsize=6.8)
        ax.set_xticks([-50, 0, 50, 100])
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.grid(axis="y", visible=False)
        ax.text(0.5, 1.115, LONG[w], transform=ax.transAxes, ha="center", va="bottom", fontsize=7.2, color=INK, linespacing=1.1)
        ax.text(0.5, 1.03, f"not knowing costs A${cost[w]:.2f}", transform=ax.transAxes, ha="center", va="bottom", fontsize=6.2, color=INK2)
        if k == 0:
            panel(ax, "a", x=-0.78, y=1.17)
    fig.text(0.578, 0.497, "cost of not knowing removed (%)", ha="center", va="center", fontsize=7.5, color=INK2)
    for x0, col, text in ((0.17, BLUE, "learned from outcomes"), (0.37, ORANGE, "told")):
        fig.add_artist(plt.Line2D([x0], [0.975], marker="o", ms=5.6, color=col, lw=0))
        fig.text(x0 + 0.012, 0.975, text, ha="left", va="center", fontsize=6.8, color=INK)

    # ---- b: what a settlement shows of the asset
    ax = fig.add_subplot(bot[0, 0])
    ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
    for w in ("battery", "h2", "h2fast"):
        by = L[w]["learning"][VIEW]["shortfall_share_by_age"]
        ages = [a for a in range(16) if str(a) in by and by[str(a)]["n"] >= MIN_N]
        med = [100 * by[str(a)]["median"] for a in ages]
        if w == "h2":
            ax.fill_between(ages, [100 * by[str(a)]["p10"] for a in ages], [100 * by[str(a)]["p90"] for a in ages], color=NEUTRAL,
                            alpha=0.35, lw=0, zorder=1)
        ax.plot(ages, med, zorder=3, **LOOK[w])
        beta = 100 * S["targets"][w]["knowledge"][VIEW]["fleets"][w]["beta"]
        va = {"battery": "top", "h2": "bottom", "h2fast": "center"}[w]     # two lines end close together: one label above, one below
        ax.text(ages[-1] + 0.35, med[-1], f"{NAME[w]}\n{beta:.1f} points a year", fontsize=6.4, color=INK if w != "battery" else INK2, va=va,
                ha="left", linespacing=1.15)
    ax.set_xlim(-0.4, 20.5)
    ax.set_xticks([0, 4, 8, 12])
    ax.set_xlabel("age of the asset (years)", x=0.36)
    ax.set_ylabel("shortfall a settlement shows\n(% of the quote)")
    panel(ax, "b", x=-0.2)

    # ---- c: the same rule seeing less
    ax = fig.add_subplot(bot[0, 1])
    items = [(w, r) for w in ("battery", "h2", "h2fast") for r in ("own", "fleet")]
    yy = np.arange(len(items))[::-1] + np.array([0.55 * (2 - k // 2) for k in range(len(items))])
    ax.axvline(0, color=AXIS, lw=0.8, zorder=1)
    for y, (w, r) in zip(yy, items):
        got = {}
        for view in ("metered", VIEW):
            c = L[w]["closed_loop"][f"{view}_all"]
            got[view] = 100 * (1 - c[r]["lost_to_truth"] / c["base"]["lost_to_truth"])
        ax.plot([got["metered"], got[VIEW]], [y, y], color=AXIS, lw=1.4, zorder=2)
        ax.plot(got["metered"], y, "o", ms=5.6, color=BLUE, zorder=4, label="hourly meter" if y == yy[0] else None)
        ax.plot(got[VIEW], y, "o", ms=5.6, color=LIGHT_BLUE, zorder=3, label="monthly totals" if y == yy[0] else None)
    ax.set_yticks(yy)
    ax.set_yticklabels([f"{NAME[w]}: {'own record' if r == 'own' else 'fleet record'}" for w, r in items], fontsize=6.6)
    ax.set_xlim(-30, 104)
    ax.set_ylim(yy.min() - 0.7, yy.max() + 1.5)
    ax.set_xticks([0, 50, 100])
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("cost of not knowing removed (%)")
    ax.legend(loc="upper left", ncol=2, handlelength=0.8, handletextpad=0.3, columnspacing=1.2, borderaxespad=0.1, fontsize=6.6)
    panel(ax, "c", x=-0.62)
    save(fig, out, "fig3_ladders")


# ------------------------------------------------------------------ Fig. 4
def fig4(out):
    S = load("x21_transfer")
    K = load("x22_tank_transfer")
    fig = plt.figure(figsize=(7.2, 3.5))
    gs = fig.add_gridspec(1, 2, left=0.2, right=0.985, top=0.93, bottom=0.14, wspace=0.62, width_ratios=[1.35, 1.0])
    floor = -175.0

    ax = fig.add_subplot(gs[0, 0])
    M = S["across"][VIEW]["matrix"]
    rows = [(f"{NAME[r['source']]} → {NAME[r['target']]}", 100 * r["line"],
             [(100 * r["xs"], BLUE, True), (100 * r["xe"], ORANGE, True), (100 * r["xq"], BLUE, False)]) for r in M]
    tank = K["closed_loop"]["all"]
    own = 100 * (1 - tank["own"]["above_truth"] / tank["base"]["above_truth"])
    rows += [(f"{NAME[s]} → hot-water tank", own, [(100 * K["transfer"][f"xs@{s}"]["removed"], BLUE, True)]) for s in ("battery", "h2", "h2fast")]
    ys = [len(rows) - 1 - k + (0.0 if k < len(M) else -0.6) for k in range(len(rows))]
    ax.set_xlim(floor, 108)
    ax.axvline(0, color=AXIS, lw=0.8, zorder=1)
    for y, (_, ref, marks) in zip(ys, rows):
        ax.plot([ref, ref], [y - 0.28, y + 0.28], color=INK, lw=1.6, zorder=2, solid_capstyle="butt")
        for k, (v, col, filled) in enumerate(marks):
            if v < floor:
                arrow_off(ax, None, y, v, col, floor)
            else:
                ax.plot(v, y, "o", ms=5.4 if filled else 5.0, mfc=col if filled else SURFACE, mec=col, mew=1.3, zorder=5 - k)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=6.6)
    ax.set_ylim(min(ys) - 0.7, max(ys) + 2.3)
    ax.set_xticks([-150, -100, -50, 0, 50, 100])
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("cost of not knowing removed (%)")
    ytop = max(ys) + 1.8
    for x0, col, filled, text in ((floor + 8, BLUE, True, "borrowed slope"), (floor + 100, ORANGE, True, "channel rates"),
                                  (floor + 184, BLUE, False, "slope, checked")):
        ax.plot(x0, ytop, "o", ms=5.0, mfc=col if filled else SURFACE, mec=col, mew=1.3, clip_on=False)
        ax.text(x0 + 7, ytop, text, fontsize=6.4, va="center", ha="left", color=INK)
    ax.plot([floor + 8, floor + 8], [ytop - 0.98, ytop - 0.46], color=INK, lw=1.6, solid_capstyle="butt")
    ax.text(floor + 15, ytop - 0.72, "the target's own record", fontsize=6.4, va="center", ha="left", color=INK)
    panel(ax, "a", x=-0.52, y=1.0)

    # ---- b: where the level comes from
    ax = fig.add_subplot(gs[0, 1])
    kinds = [("xs", "none"), ("xsl", "the source's"), ("xso", "the home's\nown record"), ("xsf", "the target\nfleet's")]
    pair = {(r["source"], r["target"]): r for r in M}
    ys = np.arange(len(kinds))[::-1]
    for (s, t), filled, label in ((("battery", "h2"), True, "battery → hydrogen"), (("h2", "battery"), False, "hydrogen → battery")):
        v = [100 * pair[(s, t)][k] for k, _ in kinds]
        ax.plot(v, ys, "o", ms=5.6, mfc=BLUE if filled else SURFACE, mec=BLUE, mew=1.3, lw=0, zorder=3, label=label)
    ax.set_yticks(ys)
    ax.set_yticklabels([name for _, name in kinds], fontsize=6.8)
    ax.set_ylim(-0.6, len(kinds) + 0.5)
    ax.set_xlim(40, 90)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("cost of not knowing removed (%)")
    ax.set_ylabel("level taken from", labelpad=4)
    ax.legend(loc="upper left", ncol=1, handletextpad=0.2, borderaxespad=0.2, fontsize=6.6, labelspacing=0.3)
    panel(ax, "b", x=-0.6, y=1.0)
    save(fig, out, "fig4_transfer")


# ------------------------------------------------------------------ Fig. 5
def fig5(out):
    S = load("x21_transfer")
    T = S["targets"]["h2"]
    C = T["cold"]
    sizes = ("10", "30", "100", "pool")
    n_pool = int(round(S["homes"] * (S["folds"] - 1) / S["folds"]))
    xs = np.arange(len(sizes))
    fig = plt.figure(figsize=(7.2, 3.25))
    gs = fig.add_gridspec(1, 3, left=0.075, right=0.985, top=0.9, bottom=0.155, wspace=0.42, width_ratios=[1.0, 1.0, 0.95])
    key = dict(handlelength=1.9, handletextpad=0.4, borderaxespad=0.2, fontsize=6.3, labelspacing=0.3)

    def series(rule, where):
        return [100 * (C[n]["closed_loop"] if where == "life" else C[n]["windows"][where])[rule]["removed"] for n in sizes]

    def cold(ax, where, lines, letter, ymin, legend):
        ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
        ax.set_ylim(ymin, 108)
        for rule, label, col, ls, filled in lines:
            v = series(rule, where)
            off = min(v) < ymin
            ax.plot(xs, [max(x, ymin - 60) for x in v], marker="o", color=col, lw=1.4, ls=ls, ms=4.8, mfc=col if filled else SURFACE, mec=col,
                    mew=1.2, zorder=3, clip_on=off, label=label)
            if off:
                arrow_off(ax, xs[-1] + 0.1, None, v[-1], col, ymin, horizontal=False)
        ax.set_xticks(xs)
        ax.set_xticklabels(["10", "30", "100", f"{n_pool}"])
        ax.set_xlim(-0.3, len(sizes) - 0.5)
        ax.set_xlabel("homes in the new fleet")
        ax.legend(loc=legend, **key)
        panel(ax, letter, x=-0.24)

    ax = fig.add_subplot(gs[0, 0])
    cold(ax, "3", [("xsf@battery", "borrowed slope", BLUE, "-", True), ("line", "own line", INK, "-", True),
                   ("fleet", "own fleet, ladder rule", MUTED, "-", True)], "a", -22, (0.3, 0.2))
    ax.set_ylabel("first three years:\ncost of not knowing removed (%)")
    ax = fig.add_subplot(gs[0, 1])
    cold(ax, "life", [("xsf@battery", "borrowed slope", BLUE, "-", True), ("line", "own line", INK, "-", True),
                      ("fleet", "own fleet, ladder rule", MUTED, "-", True), ("xsf@h2fast", "slope too steep", LIGHT_BLUE, "-", True),
                      ("xq@h2fast", "too steep, checked", LIGHT_BLUE, (0, (3, 1.6)), False)], "b", -72, "lower left")
    ax.set_ylabel("whole life:\ncost of not knowing removed (%)")

    # ---- c: what a decision loses, by how long the fleet's record is
    ax = fig.add_subplot(gs[0, 2])
    B = T["views"][VIEW]["one_step"]["bins"]
    names = list(B)
    x = np.arange(len(names))
    for rule, label, col in (("base", "quote only", MUTED), ("line", "own line", INK), ("xs@battery", "borrowed slope", BLUE),
                             ("xs@h2fast", "slope too steep", LIGHT_BLUE)):
        ax.plot(x, [B[n][rule]["regret"] for n in names], marker="o", color=col, lw=1.4, ms=4.8, mec=col, mew=1.2, zorder=3, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_xlim(-0.3, len(names) - 0.7)
    ax.set_ylim(0, None)
    ax.set_xlabel("years of fleet record")
    ax.set_ylabel("value lost by one decision (A$)")
    ax.legend(loc="upper left", **key)
    panel(ax, "c", x=-0.26)
    save(fig, out, "fig5_cold_start")


# ------------------------------------------------------------------ Fig. 6
def fig6(out):
    S = load("x21_transfer")
    A = S["across"][VIEW]
    V = {v: load("x21_transfer", BASE_RUNS / "variants" / v) for v in VARIANTS if (BASE_RUNS / "variants" / v / "x21_transfer" / "summary.json").exists()}
    fig = plt.figure(figsize=(7.2, 3.2))
    gs = fig.add_gridspec(1, 3, left=0.075, right=0.985, top=0.9, bottom=0.175, wspace=0.42, width_ratios=[1.05, 0.9, 1.05])

    def probe(ax, across, draw_lines=True, **kw):
        P = across["scan"]["by_target"]
        rho = [0.0] + [float(k) for k in next(iter(P.values()))["measured"]]
        for t, d in P.items():
            if draw_lines:
                ax.plot(rho, [0.0] + [100 * v for v in d["measured"].values()], zorder=3, **{**LOOK[t], **kw})

    def frame(ax):
        ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
        ax.axvline(1, color=AXIS, lw=0.8, zorder=1)
        ax.set_xlim(0, 4)
        ax.set_ylim(-200, 108)
        ax.set_yticks([-200, -150, -100, -50, 0, 50, 100])
        ax.set_xticks([0, 1, 2, 3, 4])
        ax.set_xlabel("borrowed slope, as a multiple\nof the target's own")

    # ---- a: the probe and the real transfers
    ax = fig.add_subplot(gs[0, 0])
    frame(ax)
    probe(ax, A)
    for c in A["collapse"]["points"]:
        if c["rule"] == "xc" or c["probe_at_ratio"] is None:
            continue
        ax.plot(c["ratio"], max(100 * c["removed"], -197), "o", ms=4.8, mfc=BLUE if c["rule"] == "xs" else ORANGE, mec=SURFACE, mew=0.8, zorder=5,
                label={"xs": "borrowed slope", "xe": "channel rates"}[c["rule"]] if (c["source"], c["target"]) == ("h2", "battery") else None)
    ax.text(2.0, -172, "battery", fontsize=6.4, color=INK2, ha="right", va="center")
    ax.text(2.44, -172, "hydrogen", fontsize=6.4, color=INK, ha="left", va="center")
    ax.text(2.62, 28, "fast\nhydrogen", fontsize=6.4, color=INK, ha="left", va="center")
    ax.set_ylabel("cost of not knowing removed (%)")
    ax.legend(loc="upper right", handletextpad=0.2, borderaxespad=0.1, fontsize=6.4, labelspacing=0.25)
    panel(ax, "a", x=-0.27)

    # ---- b: foreseen against measured
    ax = fig.add_subplot(gs[0, 1])
    F = A["foreseen"]["pairs"]
    lo, hi = -175, 105
    ax.plot([lo, hi], [lo, hi], color=AXIS, lw=0.8, zorder=1)
    ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
    ax.axvline(0, color=AXIS, lw=0.8, zorder=1)
    short = {"battery": "B", "h2": "H", "h2fast": "Hf"}
    pts = sorted(((100 * p["removed_foreseen"], 100 * p["removed_measured"], f"{short[p['source']]}→{short[p['target']]}") for p in F),
                 key=lambda q: -q[1])
    helped = [q for q in pts if q[1] > 0]                        # these crowd together: label them in a column, with leaders
    for k, (x, y, name) in enumerate(helped):
        ty = 92 - 19 * k
        ax.plot([-52, x], [ty, y], color=AXIS, lw=0.6, zorder=2)
        ax.text(-56, ty, name, fontsize=6.2, color=INK2, ha="right", va="center")
    for x, y, name in pts:
        ax.plot(x, y, "o", ms=5.6, color=BLUE, mec=SURFACE, mew=0.9, zorder=3)
        if y <= 0:
            ax.text(x + 8, y, name, fontsize=6.2, color=INK2, ha="left", va="center")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xticks([-150, -100, -50, 0, 50, 100])
    ax.set_yticks([-150, -100, -50, 0, 50, 100])
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_xlabel("foreseen from the datasheets (%)")
    ax.set_ylabel("measured (%)")
    panel(ax, "b", x=-0.33)

    # ---- c: the changed worlds (as many as have been scored; the legend counts them)
    ax = fig.add_subplot(gs[0, 2])
    frame(ax)
    probe(ax, A, lw=1.0, alpha=0.45)
    first = True
    count = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}.get(len(V), str(len(V)))
    for v, s in V.items():
        for row in s["across"][VIEW]["matrix"]:
            if 0 <= row["scalar_ratio"] <= 4:
                ax.plot(row["scalar_ratio"], max(100 * row["xs"], -197), "o", ms=4.4, mfc=SURFACE, mec=BLUE, mew=1.1, zorder=4,
                        label=f"{count} changed worlds" if first else None)
                first = False
    for row in A["matrix"]:
        ax.plot(row["scalar_ratio"], max(100 * row["xs"], -197), "o", ms=4.8, mfc=BLUE, mec=SURFACE, mew=0.8, zorder=5,
                label="the base world" if row is A["matrix"][0] else None)
    ax.set_ylabel("cost of not knowing removed (%)")
    ax.legend(loc="upper right", handletextpad=0.2, borderaxespad=0.1, fontsize=6.4, labelspacing=0.25)
    panel(ax, "c", x=-0.27)
    save(fig, out, "fig6_ratio")


# ------------------------------------------------------------------ Supplementary Fig. 1
def figS1(out):
    """What the record must contain: the battery's rules under four records of the site, and what a
    settlement shows of the asset under two of them. Three folds; the same run as Supplementary Table 8."""
    L = load(LADDER["battery"])
    views = (("metered", "hourly\nmeter"), ("monthly", "monthly\ntotals"), ("annual", "annual\ntotals"), ("billed", "bill\nonly"))
    rules = (("fleet_own", "fleet and own", BLUE, "D"), ("own", "own record", BLUE, "o"), ("fleet", "fleet record", BLUE, "s"),
             ("sensor_law", "sensor and the law (told)", ORANGE, "o"))
    fig = plt.figure(figsize=(7.2, 3.1))
    gs = fig.add_gridspec(1, 2, left=0.085, right=0.985, top=0.9, bottom=0.2, wspace=0.36)

    # ---- a: the same rules under four records of the site
    ax = fig.add_subplot(gs[0, 0])
    floor = -45.0
    ax.set_xlim(-0.4, 3.75)
    ax.set_ylim(floor, 108)
    ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
    times = []                                                   # learners off the scale: their loss as a multiple of the quote-only loss
    for rule, label, col, mk in rules:
        got = []
        for view, _ in views:
            c = L["closed_loop"][f"{view}_all"]
            got.append(100 * (1 - c[rule]["lost_to_truth"] / c["base"]["lost_to_truth"]))
        on = [(k, v) for k, v in enumerate(got) if v >= floor]
        ax.plot([k for k, _ in on], [v for _, v in on], marker=mk, ms=5.6, color=col, lw=1.2, zorder=3 if col == BLUE else 4, label=label)
        times += [1 - v / 100 for v in got if v < floor]
    if times:                                                    # one mark for the learners that leave the scale, with what they lose
        x = len(views) - 1
        span = ax.get_ylim()[1] - floor
        ax.annotate("", xy=(x, floor + 0.012 * span), xytext=(x, floor + 0.2 * span), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.2, mutation_scale=7))
        ax.text(x - 0.12, floor + 0.105 * span, f"learning from outcomes\nloses {min(times):.0f} to {max(times):.0f} times what\nthe quote alone loses",
                ha="right", va="center", fontsize=6.4, color=INK2, linespacing=1.2)
    ax.set_xticks(range(len(views)))
    ax.set_xticklabels([label for _, label in views])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("what the operator's record holds of the site, each year")
    ax.set_ylabel("cost of not knowing removed (%)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.34), handlelength=1.6, handletextpad=0.5, borderaxespad=0.2, fontsize=6.4, labelspacing=0.3)
    panel(ax, "a", x=-0.19)

    # ---- b: what a settlement shows of the asset, with totals and without
    ax = fig.add_subplot(gs[0, 1])
    ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
    look = (("billed", "bill only", INK2, NEUTRAL, (0, (4, 2)), 0.35), ("monthly", "monthly totals", BLUE, LIGHT_BLUE, "-", 0.55))
    ends = {}
    for view, label, line, band, ls, alpha in look:
        by = L["learning"][view]["shortfall_share_by_age"]
        ages = [a for a in range(16) if str(a) in by and by[str(a)]["n"] >= MIN_N]
        lo, med, hi = ([100 * by[str(a)][k] for a in ages] for k in ("p10", "median", "p90"))
        ax.fill_between(ages, lo, hi, color=band, alpha=alpha, lw=0, zorder=2 if view == "billed" else 3)
        ax.plot(ages, med, color=line, ls=ls, lw=1.6, zorder=4)
        ends[view] = (ages[-1], lo[-1], med[-1], hi[-1])
    a_, lo, med, hi = ends["billed"]
    ax.text(a_ + 0.4, 0.5 * (med + hi), "bill only", fontsize=6.6, color=INK, ha="left", va="center")
    a_, lo, med, hi = ends["monthly"]
    ax.text(a_ + 0.4, med, "monthly\ntotals", fontsize=6.6, color=INK, ha="left", va="center", linespacing=1.15)
    ax.set_xlim(-0.4, 17.6)
    ax.set_xticks([0, 4, 8, 12])
    ax.set_xlabel("age of the asset (years)", x=0.4)
    ax.set_ylabel("shortfall a settlement shows\n(% of the quote)")
    panel(ax, "b", x=-0.2)
    save(fig, out, "figS1_views")


# ------------------------------------------------------------------ the first batch on the cluster (E8)
# Two figures redrawn with what analysis/WORLD_SPEC.md section 12 added. They are written under new
# names and do not replace fig5_cold_start and fig6_ratio, which were reviewed as they are.
def fig5e(out):
    """Cold start with two hundred fleets of each size, and in a hundred worlds."""
    S = load("x21_cold200")
    T = S["targets"]["h2"]
    C = T["cold"]
    sizes = sorted((k for k in C if k != "pool"), key=int)
    n_pool = int(round(S["homes"] * (S["folds"] - 1) / S["folds"]))
    xs = [int(k) for k in sizes] + [n_pool]
    keys = sizes + ["pool"]
    E = load("x27_batch")["D"]
    fig = plt.figure(figsize=(7.2, 5.5))
    gs = fig.add_gridspec(2, 2, left=0.085, right=0.985, top=0.95, bottom=0.085, wspace=0.27, hspace=0.36)
    key = dict(handlelength=1.9, handletextpad=0.4, borderaxespad=0.2, fontsize=6.3, labelspacing=0.3)

    def series(rule, where):
        return [100 * (C[n]["closed_loop"] if where == "life" else C[n]["windows"][where])[rule]["removed"] for n in keys]

    def band(rule, where):
        R = [C[n]["replicates"][where][rule]["removed"] for n in sizes]
        return [100 * r["p5"] for r in R], [100 * r["p95"] for r in R]

    def cold(ax, where, lines, letter, ymin, legend):
        ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
        ax.set_xscale("log")
        ax.set_ylim(ymin, 108)
        for rule, label, col, ls, filled, shade in lines:
            v = series(rule, where)
            if shade:
                lo, hi = band(rule, where)
                ax.fill_between(xs[:-1], [max(x, ymin) for x in lo], hi, color=col, alpha=0.16, lw=0, zorder=2)
            ax.plot(xs, [max(x, ymin - 60) for x in v], marker="o", color=col, lw=1.4, ls=ls, ms=4.2, mfc=col if filled else SURFACE, mec=col,
                    mew=1.1, zorder=3, clip_on=min(v) < ymin, label=label)
        ax.set_xticks([5, 10, 20, 50, 100, n_pool])
        ax.set_xticklabels(["5", "10", "20", "50", "100", f"{n_pool}"])
        ax.minorticks_off()
        ax.set_xlim(4.2, n_pool * 1.18)
        ax.set_xlabel("homes in the new fleet")
        ax.legend(loc=legend, **key)
        panel(ax, letter, x=-0.17)

    ax = fig.add_subplot(gs[0, 0])
    cold(ax, "3", [("xsf@battery", "borrowed slope", BLUE, "-", True, True), ("line", "own line", INK, "-", True, True),
                   ("fleet", "own fleet, ladder rule", MUTED, "-", True, False)], "a", -22, (0.42, 0.2))
    ax.set_ylabel("first three years:\ncost of not knowing removed (%)")

    # ---- b: the same in a hundred worlds
    ax = fig.add_subplot(gs[0, 1])
    ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
    order = ("10", "30", "100", "pool")
    for j, (name, label, col) in enumerate((("line", "own line", INK), ("borrowed", "borrowed slope", BLUE))):
        for i, k in enumerate(order):
            p5, p25, p50, p75, p95 = (100 * v for v in E["by_size"][k][name])
            x = i + (-0.16 if j == 0 else 0.16)
            ax.plot([x, x], [p5, p95], color=col, lw=1.0, zorder=2, solid_capstyle="butt")
            ax.plot([x, x], [p25, p75], color=col, lw=4.2, zorder=3, solid_capstyle="butt", alpha=0.55)
            ax.plot(x, p50, "o", ms=4.6, mfc=col, mec=SURFACE, mew=0.8, zorder=4, label=label if i == 0 else None)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(["10", "30", "100", f"{n_pool}"])
    ax.set_xlim(-0.55, len(order) - 0.45)
    ax.set_ylim(-22, 108)
    ax.set_xlabel("homes in the new fleet")
    ax.set_ylabel(f"first three years, {E['n']} worlds:\ncost of not knowing removed (%)")
    ax.legend(loc=(0.42, 0.2), **key)
    panel(ax, "b", x=-0.17)

    ax = fig.add_subplot(gs[1, 0])
    # the slope that is too steep, unchecked, loses about one and a half times the cost at every size: off this scale
    cold(ax, "life", [("xsf@battery", "borrowed slope", BLUE, "-", True, True), ("line", "own line", INK, "-", True, True),
                      ("xq@h2fast", "slope too steep, checked", LIGHT_BLUE, (0, (3, 1.6)), False, False)], "c", -72, "lower right")
    ax.set_ylabel("whole life:\ncost of not knowing removed (%)")

    # ---- d: what a decision loses, by how long the fleet's record is (the standing run, as before)
    ax = fig.add_subplot(gs[1, 1])
    B = load("x21_transfer")["targets"]["h2"]["views"][VIEW]["one_step"]["bins"]
    names = list(B)
    x = np.arange(len(names))
    for rule, label, col in (("base", "quote only", MUTED), ("line", "own line", INK), ("xs@battery", "borrowed slope", BLUE),
                             ("xs@h2fast", "slope too steep", LIGHT_BLUE)):
        ax.plot(x, [B[n][rule]["regret"] for n in names], marker="o", color=col, lw=1.4, ms=4.6, mec=col, mew=1.1, zorder=3, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_xlim(-0.3, len(names) - 0.7)
    ax.set_ylim(0, None)
    ax.set_xlabel("years of fleet record")
    ax.set_ylabel("value lost by one decision (A$)")
    ax.legend(loc="upper left", **key)
    panel(ax, "d", x=-0.17)
    save(fig, out, "fig5_cold_start_e8")


def fig6e(out):
    """What a borrowed slope is worth, with real transfers at many ratios and in a hundred worlds."""
    S = load("x21_transfer")
    A = S["across"][VIEW]
    X = load("x27_batch")
    fam = X["A"]["pairs"]
    fig = plt.figure(figsize=(7.2, 3.2))
    gs = fig.add_gridspec(1, 3, left=0.075, right=0.985, top=0.9, bottom=0.175, wspace=0.42, width_ratios=[1.05, 0.9, 1.05])

    def probe(ax, **kw):
        P = A["scan"]["by_target"]
        rho = [0.0] + [float(k) for k in next(iter(P.values()))["measured"]]
        for t, d in P.items():
            ax.plot(rho, [0.0] + [100 * v for v in d["measured"].values()], zorder=3, **{**LOOK[t], **kw})

    def frame(ax):
        ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
        ax.axvline(1, color=AXIS, lw=0.8, zorder=1)
        ax.set_xlim(0, 4)
        ax.set_ylim(-200, 108)
        ax.set_yticks([-200, -150, -100, -50, 0, 50, 100])
        ax.set_xticks([0, 1, 2, 3, 4])
        ax.set_xlabel("borrowed slope, as a multiple\nof the target's own")

    # ---- a: the probe of the base world, and real transfers at the multiple each carries
    ax = fig.add_subplot(gs[0, 0])
    frame(ax)
    probe(ax, lw=1.0, alpha=0.55)
    slow = [r for r in fam if r["target"] in ("battery", "h2") and 0 <= r["ratio"] <= 4]
    fast = [r for r in fam if r["target"] == "h2fast" and 0 <= r["ratio"] <= 4]
    ax.plot([r["ratio"] for r in fast], [max(100 * r["removed"], -197) for r in fast], "o", ms=4.2, mfc=SURFACE, mec=BLUE, mew=1.1, zorder=4,
            label="to a unit of the rate family")
    ax.plot([r["ratio"] for r in slow], [max(100 * r["removed"], -197) for r in slow], "o", ms=4.8, mfc=BLUE, mec=SURFACE, mew=0.8, zorder=5,
            label="to the battery or the\nslower hydrogen unit")
    ax.text(1.5, -150, "battery", fontsize=6.4, color=INK2, ha="right", va="center")
    ax.text(2.36, -128, "hydrogen", fontsize=6.4, color=INK, ha="left", va="center")
    ax.text(3.05, -18, "fast\nhydrogen", fontsize=6.4, color=INK, ha="left", va="center")
    ax.set_ylabel("cost of not knowing removed (%)")
    ax.legend(loc="upper right", handletextpad=0.2, borderaxespad=0.1, fontsize=6.2, labelspacing=0.3)
    panel(ax, "a", x=-0.27)

    # ---- b: foreseen from the datasheets against measured, every real transfer
    ax = fig.add_subplot(gs[0, 1])
    lo, hi = -205, 105
    ax.plot([lo, hi], [lo, hi], color=AXIS, lw=0.8, zorder=1)
    ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
    ax.axvline(0, color=AXIS, lw=0.8, zorder=1)
    clip = lambda v: max(min(100 * v, hi - 3), lo + 3)
    for r in fam:
        new = r["new"]
        ax.plot(clip(r["removed_foreseen"]), clip(r["removed"]), "o", ms=4.4 if new else 5.2, mfc=SURFACE if new else BLUE,
                mec=BLUE if new else SURFACE, mew=1.1 if new else 0.8, zorder=3 if new else 4)
    ax.plot([], [], "o", ms=5.2, mfc=BLUE, mec=SURFACE, mew=0.8, label="the base world")
    ax.plot([], [], "o", ms=4.4, mfc=SURFACE, mec=BLUE, mew=1.1, label="the rate family")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xticks([-200, -100, 0, 100])
    ax.set_yticks([-200, -100, 0, 100])
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_xlabel("foreseen from the datasheets (%)")
    ax.set_ylabel("measured (%)")
    ax.legend(loc="lower right", handletextpad=0.2, borderaxespad=0.3, fontsize=6.2, labelspacing=0.3)
    panel(ax, "b", x=-0.33)

    # ---- c: the six transfers in a hundred worlds drawn afresh, and in the six changed worlds of E7
    ax = fig.add_subplot(gs[0, 2])
    frame(ax)
    probe(ax, lw=1.0, alpha=0.45)
    W = X["D"]["worlds"]
    pts = [(p["ratio"], max(100 * p["removed"], -197)) for w in W.values() for p in w["pairs"] if 0 <= p["ratio"] <= 4]
    ax.plot([p[0] for p in pts], [p[1] for p in pts], "o", ms=2.3, mfc=BLUE, mec="none", alpha=0.35, zorder=4, label=f"{len(W)} worlds drawn afresh")
    V = {v: load("x21_transfer", BASE_RUNS / "variants" / v) for v in VARIANTS if (BASE_RUNS / "variants" / v / "x21_transfer" / "summary.json").exists()}
    first = True
    for s in V.values():
        for row in s["across"][VIEW]["matrix"]:
            if 0 <= row["scalar_ratio"] <= 4:
                ax.plot(row["scalar_ratio"], max(100 * row["xs"], -197), "o", ms=4.2, mfc=SURFACE, mec=BLUE, mew=1.0, zorder=5,
                        label=f"{len(V)} changed worlds" if first else None)
                first = False
    for row in A["matrix"]:
        ax.plot(row["scalar_ratio"], max(100 * row["xs"], -197), "o", ms=4.8, mfc=BLUE, mec=SURFACE, mew=0.8, zorder=6,
                label="the base world" if row is A["matrix"][0] else None)
    ax.set_ylabel("cost of not knowing removed (%)")
    ax.legend(loc="upper right", handletextpad=0.2, borderaxespad=0.1, fontsize=6.2, labelspacing=0.3)
    panel(ax, "c", x=-0.27)
    save(fig, out, "fig6_ratio_e8")


FIGS = dict(fig1=fig1, fig3=fig3, fig4=fig4, fig5=fig5, fig6=fig6, figS1=figS1, fig5e=fig5e, fig6e=fig6e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("figs", nargs="*", help="which figures (default: all of " + ", ".join(FIGS) + ")")
    ap.add_argument("--out", default=str(OUTPUTS))
    a = ap.parse_args()
    unknown = [f for f in a.figs if f not in FIGS]
    if unknown:
        ap.error(f"unknown figure {unknown}; choose from {list(FIGS)}")
    style()
    for name in a.figs or list(FIGS):
        FIGS[name](Path(a.out))
        print(f"[x24] wrote {Path(a.out) / name}*.pdf and .png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
