"""The six figures of the main text, Supplementary Fig. 1, and the numbers and text of E25 (WORLD_SPEC section 31).

Run from model_and_analysis with
    conda run --no-capture-output -n fleet python -B src/x56_figures.py [name ...]
Names: overview individual source length capacity dispatch history text. Without a name everything is written.
Reads frozen CREATE summaries and tables only. Fits nothing beyond two display lines in Fig. 2a.
"""
import csv
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import xplot
from matplotlib.collections import PatchCollection
from matplotlib.patches import Arc, Circle, FancyBboxPatch, Polygon, Rectangle
from xplot import INK, INK2, MUTED, NEUTRAL, plt

PKG = Path(__file__).resolve().parents[1]
OUT = PKG / "outputs"
HERE = OUT / "e25"
HASH = {
    21: "986621b048217636e313e7c42183d8bc664fdf7eaa5a826f97028d05befd43d0",
    22: "ff166427eab2a4d98b48e5bffeadbeaa5e4b2cf3b4ef6e04762f13ed92c97914",
    24: "0e79b2ef561359c3df8f66031b6fd7722825fb6b050b0d1d0c145e25a131fa71",
    25: "07ae1e5c983e25132f16d6f15be723b8da977fc1ebaa94ab5307936f85477027",
}
SCHEDULE = "3e85573ddd6c3382a40733f1366efe9befe1678b8b7479820067263a0d8fa4f0"
PAIRS = "91f56cf8a58f670b1ad43c3c39cb5a0633be1cb5dd4975c0a26300263ce3b3c7"
# Colour follows the source of a record throughout: own, matched peers, another technology, a combination.
LOCAL, PEERS, OTHER, MIX, JOINT = xplot.BLUE, "#098361", "#a1660a", "#d95d21", "#81579c"
PALE, FLEET, LAND, HELD = "#b9d3f3", "#3f5566", "#eeece5", "#b5b3ab"
MARK = {"own": ("Own record", LOCAL, "o"), "kin": ("Matched peers", PEERS, "^"),
        "other": ("Another technology", OTHER, "X"), "shrink": ("Both, weighted", MIX, "D")}
FAMILIES = {"li": "Lithium-ion plants", "act": "Home batteries", "ps": "Pumped storage"}
LO, HI = 40, 110
nums = {}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(n):
    path = OUT / f"e{n}" / "results.json"
    if sha(path) != HASH[n]:
        raise ValueError(f"Unexpected CREATE export {n}")
    return json.loads(path.read_text(encoding="utf-8"))


E21, E22, E24, E25 = fetch(21)["runs"]["main"], fetch(22)["paired"], fetch(24), fetch(25)
if sha(HERE / "schedule.json") != SCHEDULE:
    raise ValueError("Unexpected schedule")
PLANS = json.loads((HERE / "schedule.json").read_text(encoding="utf-8"))      # section 31.11
FILES = {**E25["files"], **PLANS["files"]}


def table(name):
    """A plotted table, checked against the checksum in the E25 summaries. Numbers become floats."""
    path = HERE / f"{name}.csv"
    if sha(path) != FILES[path.name]:
        raise ValueError(f"Unexpected table {name}")

    def value(v):
        try:
            return float(v)
        except ValueError:
            return {"True": True, "False": False, "": None}.get(v, v)

    with path.open(encoding="utf-8", newline="") as src:
        return [{k: v if k in ("key", "asset") else value(v) for k, v in r.items()} for r in csv.DictReader(src)]


def pairs():
    path = OUT / "e22/pairs.csv"
    if sha(path) != PAIRS:
        raise ValueError("Unexpected paired export")
    with path.open(encoding="utf-8", newline="") as src:
        rows = list(csv.DictReader(src))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0] if k not in ("act", "status")}


def title(ax, text):
    ax.set_title(text, loc="left", fontsize=7.8, fontweight="bold", color=INK, pad=5)


def note(ax, x, y, text, ha="left", va="center", size=6.8, **kw):
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=size, color=INK2, **kw)


def handles(*names):
    return [plt.Line2D([], [], marker=MARK[k][2], color="none", mfc=MARK[k][1], mec="white", mew=.4, ms=5.5, label=MARK[k][0])
            for k in names]


# ----------------------------------------------------------------------------------------- Fig. 1
def albers(lon, lat, lon0=-96., lat0=37.5, p1=29.5, p2=45.5):
    lon, lat, lon0, lat0, p1, p2 = (np.radians(np.asarray(v, float)) for v in (lon, lat, lon0, lat0, p1, p2))
    n = (np.sin(p1) + np.sin(p2)) / 2
    c = np.cos(p1) ** 2 + 2 * n * np.sin(p1)
    rho, rho0 = np.sqrt(c - 2 * n * np.sin(lat)) / n, np.sqrt(c - 2 * n * np.sin(lat0)) / n
    return rho * np.sin(n * (lon - lon0)), rho0 - rho * np.cos(n * (lon - lon0))


def schematic(ax):
    """Illustrate the three sources of operating records."""
    def text(x, y, s, size=7.4, bold=False, colour=INK, align="center"):
        ax.text(x, y, s, ha=align, va="center", fontsize=size, weight="bold" if bold else "normal", color=colour)

    def line(*pts, colour=INK2, width=.9):
        x, y = zip(*pts)
        ax.plot(x, y, lw=width, color=colour, solid_joinstyle="round", solid_capstyle="round")

    def arrow(*pts):
        x, y = pts[-1]
        dx, dy = x - pts[-2][0], y - pts[-2][1]
        d = (dx * dx + dy * dy) ** .5
        u, v = dx / d, dy / d
        p, q = x - 5 * u, y - 5 * v
        line(*pts[:-1], (p, q))
        ax.add_patch(Polygon([(x, y), (p - v * 2.4, q + u * 2.4), (p + v * 2.4, q - u * 2.4)], fc=INK2, ec="none"))

    def shell(x, y, w, h, r=1.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", ec=INK, fc="white", lw=.95))

    def battery(x, y, colour, n=3):
        shell(x - 6, y - 10, 12, 20)
        line((x - 2.5, y - 12), (x + 2.5, y - 12), colour=INK, width=1.5)
        for i in range(n):
            ax.add_patch(Rectangle((x - 4, y + 3.3 - i * 5.65), 8, 4.6, ec="none", fc=colour))

    def reservoirs(x, y, colour):
        ax.add_patch(Polygon([(x - 17, y - 9), (x - 2, y - 9), (x - 4.5, y - 3), (x - 14.5, y - 3)], fc=colour, ec="none"))
        ax.add_patch(Polygon([(x + 1, y + 4), (x + 17, y + 4), (x + 14.5, y + 10), (x + 3.5, y + 10)], fc=colour, ec="none"))
        line((x - 3.5, y - 5), (x + 2.5, y + 6), colour=INK, width=1.3)

    def meter(x, y):
        shell(x - 13, y - 10, 26, 20, 3)
        ax.add_patch(Arc((x, y + 3), 17, 17, theta1=180, theta2=360, ec=INK2, lw=1))
        line((x, y + 3), (x + 4.5, y - 2.4), colour=INK, width=1.2)
        ax.add_patch(Circle((x, y + 3), 1.45, fc=INK, ec="none", zorder=3))

    def tank(x, y):
        shell(x - 7, y - 11, 14, 22, 4)
        line((x - 3, y - 11), (x - 3, y - 14), (x - 6, y - 14), colour=INK)
        line((x + 3, y - 11), (x + 3, y - 14), (x + 6, y - 14), colour=INK)
        for d in (-5, 0, 5):
            line((x - 4, y + d), (x - 2, y + d - 1), (x + 2, y + d + 1), (x + 4, y + d), colour=INK2, width=1.2)

    def bill(x, y):
        line((x - 9, y + 10), (x - 9, y - 12), (x + 9, y - 12), (x + 9, y + 10), (x + 6, y + 8), (x + 3, y + 10), (x, y + 8),
             (x - 3, y + 10), (x - 6, y + 8), (x - 9, y + 10), colour=INK)
        for d, w in ((-7, 3), (-3, 5), (3, 5)):
            line((x - 5, y + d), (x + w, y + d), colour=INK2 if d < 0 else INK, width=.9 if d < 0 else 1.5)

    def clock(x, y):
        ax.add_patch(Circle((x, y), 10.4, fc="white", ec=INK, lw=1))
        line((x, y - 6), (x, y), (x + 5, y + 2.8), colour=INK2, width=1.25)

    text(2, 9, "a", 10, True, align="left")
    text(16, 9, "Whose record?", 8.4, True, align="left")
    for y, name in ((36, "The asset's own"), (76, "The same technology"), (116, "Another technology")):
        text(60, y, name, align="left")
        line((141, y), (150, y))
    battery(30, 36, LOCAL)
    for x, n in ((14, 2), (30, 3), (46, 1)):
        battery(x, 76, PEERS, n)
    reservoirs(30, 116, OTHER)
    line((150, 36), (150, 116))
    arrow((150, 76), (168, 76))
    shell(170, 54, 74, 44, 4)
    text(207, 67, "Loss model", 8, True)
    text(207, 84, r"$\alpha,\ \beta$", 10.5)
    line((244, 76), (256, 76))
    ax.add_patch(Circle((256, 76), 1.65, fc=INK2, ec="none"))
    arrow((256, 76), (256, 36), (272, 36))
    arrow((256, 76), (256, 116), (272, 116))
    text(272, 9, "Predict the meter", 8.4, True, align="left")
    text(322, 36, r"$\alpha\times$ delivery $+\ \beta\times$ time")
    text(322, 54, "predicted intake", colour=INK2)
    text(381, 36, "against", colour=INK2)
    meter(417, 35)
    text(417, 54, "metered intake", colour=INK2)
    arrow((438, 36), (460, 36))
    text(488, 36, "error, % of\nintake")
    line((272, 74), (512, 74), colour=xplot.GRID)
    text(272, 88, "Act on the estimate (simulated)", 8.4, True, align="left")
    clock(290, 116)
    text(290, 137, "plan 24 hours", colour=INK2)
    arrow((308, 116), (376, 116))
    text(342, 107, "apply first hour", colour=INK2)
    battery(394, 116, LOCAL, 2)
    tank(414, 116)
    text(404, 137, "battery and tank", colour=INK2)
    arrow((430, 116), (458, 116))
    bill(481, 116)
    text(481, 137, "bill", colour=INK2)
    line((404, 144), (404, 151), (290, 151))
    arrow((292, 151), (290, 151), (290, 144))


def states(ax):
    path = HERE / "states.json"
    if sha(path) != E25["files"][path.name]:
        raise ValueError("Unexpected outline of the states")
    rings = [np.array(r) for r in json.loads(path.read_text(encoding="utf-8"))]
    ax.add_collection(PatchCollection([Polygon(np.column_stack(albers(*r.T)), closed=True) for r in rings],
                                      facecolor=LAND, edgecolor="white", lw=.5, zorder=1))
    rows = table("plants")
    for f, shape, face, edge, lw, alpha, z in (("li", "o", FLEET, "none", 0, .55, 3), ("ps", "^", "white", INK, .9, 1, 5)):
        g = [r for r in rows if r["family"] == f and r["drawn"]]
        if len(g) != E25["map"][f]["drawn"]:
            raise ValueError("The map no longer matches its counts")
        x, y = albers([r["lon"] for r in g], [r["lat"] for r in g])
        root = np.sqrt([r["mw"] for r in g])
        size = 2.2 + 1.9 * root if f == "li" else 9 + .9 * root
        order = np.argsort(-size)
        ax.scatter(x[order], y[order], s=size[order], marker=shape, facecolor=face, edgecolor=edge, lw=lw, alpha=alpha, zorder=z)
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.set_axis_off()
    ax.legend(handles=[plt.Line2D([], [], marker="o", color="none", mfc=FLEET, mec="none", alpha=.6, ms=5, label="Lithium-ion"),
                       plt.Line2D([], [], marker="^", color="none", mfc="white", mec=INK, mew=.9, ms=5.5, label="Pumped storage")],
              loc="lower left", bbox_to_anchor=(0, -.02), handletextpad=.1, borderaxespad=0)


def coverage(ax):
    """Periods and counts as the stored records give them."""
    def year(iso, end=False):
        return int(iso[:4]) + (int(iso[5:7]) - 1 + end) / 12

    ausgrid = json.loads((PKG / "data/derived/ausgrid_summary.json").read_text(encoding="utf-8"))["source"].split(", ")[1]
    tanks = json.loads((PKG / "data/runs/x11_tank_record/summary.json").read_text(encoding="utf-8"))["steady"]["homes"]
    m, tests = E25["map"], E25["capacity"]["german_tests"]
    van = [r for r in table("capacity") if r["group"] == "van"]
    days = sorted(k for k in van[0] if k[:2] == "20")
    rows = [("US lithium-ion plants", m["li"]["first"] / 12, (m["li"]["last"] + 1) / 12, f"{m['li']['series']} series, monthly energy"),
            ("US pumped storage", m["ps"]["first"] / 12, (m["ps"]["last"] + 1) / 12, f"{m['ps']['series']} series, monthly energy"),
            ("Home batteries, Canberra", m["act"]["first"] / 12, (m["act"]["last"] + 1) / 12, f"{m['act']['series']} homes, every 5 minutes"),
            ("Hot-water tanks, NSW", year(ausgrid[:10]), year(ausgrid[-10:], True), f"{tanks} homes, every 30 minutes"),
            ("Home batteries, Germany", year(tests["first"]), year(tests["last"], True), f"{tests['systems']} systems, capacity tests"),
            ("Electric vans, Denmark", year(days[0]), year(days[-1], True), f"{len(van)} vans, capacity tests")]
    for i, (name, a, b, what) in enumerate(rows):
        ax.barh(i, b - a, left=a, height=.34, color=FLEET, lw=0, zorder=3)
        ax.text(2009.6, i - .02, name, ha="right", va="center", fontsize=7.2, color=INK)
        ax.text(2010, i - .36, what, ha="left", va="center", fontsize=6.4, color=INK2)
    ax.set(xlim=(2010, 2026), ylim=(5.5, -.75), yticks=[])
    ax.set_xticks([2010, 2015, 2020, 2025])
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.spines["left"].set_visible(False)


def overview():
    width, height, top = 518, 350, 158      # typographic points, at full text width
    with plt.rc_context({"mathtext.fontset": "dejavusans", "mathtext.default": "it"}):
        fig = plt.figure(figsize=(width / 72, height / 72))
        ax = fig.add_axes([0, 1 - top / height, 1, top / height], xlim=(0, width), ylim=(top, 0))
        ax.set_axis_off()
        schematic(ax)
        states(fig.add_axes([0, .005, .555, .50]))
        coverage(fig.add_axes([.765, .062, .22, .415]))
        for x, letter, head in ((2 / width, "b", "The US plants"), (.585, "c", "What each record covers")):
            fig.text(x, .515, letter, fontsize=10, fontweight="bold", color=INK, va="center")
            fig.text(x + 14 / width, .515, head, fontsize=8.4, fontweight="bold", color=INK, va="center")
        xplot.save(fig, HERE, "fig_overview")


# ----------------------------------------------------------------------------------------- Fig. 2
def ranked(ax, rows, width, size, summary):
    rows = sorted(rows, key=lambda r: r["median"])
    q1, m, q3 = (np.array([r[k] for r in rows]) for k in ("q1", "median", "q3"))
    rank = np.arange(len(m)) + 1
    ax.vlines(rank, np.clip(q1, LO, HI), np.clip(q3, LO, HI), color=PALE, lw=width, zorder=2)
    inside = (m >= LO) & (m <= HI)
    same = np.array([r["same_rating"] for r in rows])
    full = same if same.any() else np.ones(len(m), bool)
    ax.scatter(rank[inside & full], m[inside & full], s=size, color=LOCAL, lw=0, zorder=4)
    ax.scatter(rank[inside & ~full], m[inside & ~full], s=.9 * size, facecolor="white", edgecolor=LOCAL, lw=.8, zorder=3)
    ax.set(xlim=(-.02 * len(m), 1.02 * len(m) + 1), ylim=(LO, HI), yticks=range(LO, HI + 1, 20), ylabel="Delivered / taken in (%)")
    ax.set_xticks([1, len(m)], ["lowest", "highest"])
    for label, ha in zip(ax.get_xticklabels(), ("left", "right")):
        label.set_ha(ha)
    if ((m < LO).sum(), (m > HI).sum()) != (summary["below"], summary["above"]):
        raise ValueError("Sites beyond the axis no longer match")
    box = dict(fc="white", ec="none", pad=.6)
    if summary["below"]:
        note(ax, .02, .02, f"{summary['below']} below {LO}%", va="bottom", size=6.4, bbox=box, zorder=5)
    if summary["above"]:
        note(ax, .98, .98, f"{summary['above']} above {HI}%", ha="right", va="top", size=6.4, bbox=box, zorder=5)


def bracket(ax, x, lo, hi, text):
    """A spread on the panel's own scale, beside the data."""
    kw = dict(transform=ax.get_yaxis_transform(), clip_on=False, color=INK, lw=1)
    ax.plot([x, x], [lo, hi], **kw)
    for y in (lo, hi):
        ax.plot([x - .012, x + .012], [y, y], **kw)
    ax.text(x + .022, (lo + hi) / 2, text, transform=ax.get_yaxis_transform(), fontsize=6.6, va="center", color=INK2, linespacing=1.15)


def individual():
    sites, ratio, rating, spread = table("sites"), E25["ratios"], E25["one_rating"], E24["spread"]["li"]
    fig = plt.figure(figsize=(7.2, 4.72))
    ax = fig.add_axes([.070, .575, .225, .335])
    homes = table("homes")
    for key, face, height in zip(rating["examples"], ("white", LOCAL), (.60, .20)):
        c, x, h = (np.array([r[k] for r in homes if r["key"] == key]) for k in ("c", "x", "h"))
        delivered, lost = 24 * x / h, 24 * (c - x) / h
        ax.scatter(delivered, lost, s=17, facecolor=face, edgecolor=LOCAL, lw=1, zorder=4)
        slope, level = np.polyfit(delivered, lost, 1)
        ends = np.array([delivered.min() - .3, delivered.max() + .3])
        ax.plot(ends, level + slope * ends, color=LOCAL, lw=1, zorder=3)
        note(ax, .97, height, f"returns {next(r['median'] for r in sites if r['family'] == 'act' and r['key'] == key):.0f}%", ha="right", size=7)
    ax.set(xlim=(0, 7.9), ylim=(0, 1.75), xlabel="Energy delivered (kWh per day)", ylabel="Energy lost (kWh per day)")
    title(ax, "Two batteries, same rating")
    xplot.panel(ax, "a", x=-.29, y=1.035)
    for box, f, letter, width, size in (([.4125, .575, .225, .335], "act", "b", 1.7, 9), ([.755, .575, .225, .335], "ps", "c", 4., 15),
                                        ([.070, .095, .445, .345], "li", "d", .55, 2.4)):
        bx = fig.add_axes(box)
        ranked(bx, [r for r in sites if r["family"] == f], width, size, ratio[f])
        title(bx, f"{ratio[f]['sites']} " + {"act": "home batteries", "ps": "pumped-storage plants", "li": "lithium-ion plants"}[f])
        xplot.panel(bx, letter, x=-.146 if f == "li" else -.27, y=1.03)
        if f == "act":
            note(bx, .97, .06, f"filled: the {rating['homes']} rated\n{rating['capacity_kwh']:g} kWh and {rating['peak_kw']:g} kW", ha="right", va="bottom", size=6.6)
        if f == "li":
            half = 50 * spread["within"]
            bracket(bx, 1.03, ratio[f]["q25"], ratio[f]["q75"], f"middle half\nof plants\n{100 * spread['between']:.1f} points")
            bracket(bx, 1.215, ratio[f]["median"] - half, ratio[f]["median"] + half, f"of one plant's\nmonths\n{2 * half:.1f} points")
    ex = fig.add_axes([.755, .095, .225, .345])
    a, b = (np.array([r[k] for r in sites if r["family"] == "li"]) for k in ("first", "second"))
    inside = (np.minimum(a, b) >= LO) & (np.maximum(a, b) <= HI)
    if (~inside).sum() != ratio["li"]["halves_off"]:
        raise ValueError("Plants beyond the axes no longer match")
    ex.plot([LO, HI], [LO, HI], color=NEUTRAL, lw=1, zorder=1)
    ex.scatter(a[inside], b[inside], s=5.5, color=LOCAL, alpha=.45, lw=0, zorder=3)
    ex.set(xlim=(LO, HI), ylim=(LO, HI), xticks=range(LO, HI + 1, 20), yticks=range(LO, HI + 1, 20),
           xlabel="First half of record (%)", ylabel="Second half (%)")
    ex.grid(axis="x", visible=True)
    title(ex, "The same plants, later")
    note(ex, .04, .96, f"rank correlation {spread['halves']:.2f}", va="top")
    note(ex, .97, .04, f"{(~inside).sum()} off the axes", ha="right", va="bottom", size=6.4)
    xplot.panel(ex, "e", x=-.27, y=1.03)
    xplot.save(fig, HERE, "fig_individual")


# ----------------------------------------------------------------------------------------- Fig. 3
def source():
    fig = plt.figure(figsize=(7.2, 5.62))
    one = table("plant")
    t, c, x = (np.array([r[k] for r in one]) for k in ("t", "c", "x"))
    ticks = [v for v in range(int(t[0]), int(t[-1]) + 1) if v % 12 == 0]
    span = (t[0] - .8, t[-1] + .8)
    ax = fig.add_axes([.082, .812, .60, .125])
    ax.bar(t - .19, c / 1000, .36, color="#8b8982", lw=0, zorder=3, label="Taken in")
    ax.bar(t + .19, x / 1000, .36, color="#d3d1c8", lw=0, zorder=3, label="Delivered")
    ax.set(xlim=span, ylim=(0, None), ylabel="GWh a month")
    ax.set_xticks(ticks, [])
    ax.legend(loc="lower left", bbox_to_anchor=(-.01, 1.), ncol=2, columnspacing=1.2, handlelength=.8, handletextpad=.4, borderaxespad=0)
    xplot.panel(ax, "a", x=-.125, y=1.04)
    rx = fig.add_axes([.082, .597, .60, .17])
    rx.axhline(0, color=INK, lw=1, zorder=2)
    for k in ("other", "kin", "own"):
        miss = np.array([r[k] for r in one]) - c
        rx.plot(t, miss, color=MARK[k][1], lw=.9, alpha=.5, zorder=3)
        rx.scatter(t, miss, color=MARK[k][1], marker=MARK[k][2], s=14, edgecolor="white", lw=.4, zorder=4)
    rx.set(xlim=span, ylabel="Predicted less\nmetered (MWh)")
    rx.set_xticks(ticks, [f"Jan {v // 12}" for v in ticks])
    note(rx, 1., .03, "0: the meter", ha="right", va="bottom", size=6.6)

    bx = fig.add_axes([.815, .597, .165, .34])
    y, middle = 0., []
    for f in FAMILIES:
        names = [k for k in ("own", "kin", "other") if k != "other" or E21[f]["late_cross"]["months"]]
        middle.append(y + .5 * (len(names) - 1))
        for k in names:
            v = E21[f]["late_cross" if k == "other" else "late"]["rules"][k]["pooled"]
            bx.barh(y, v, .74, color=MARK[k][1], lw=0, zorder=3)
            bx.text(v + .5, y, f"{v:.2f}", va="center", fontsize=6.8, color=INK)
            y += 1
        y += .75
    bx.set(xlim=(0, 29), ylim=(y - 1.15, -.6), xticks=[0, 10, 20], xlabel="Error (% of intake)")
    bx.set_yticks(middle, [v.replace(" ", "\n") for v in FAMILIES.values()])
    bx.grid(axis="y", visible=False)
    bx.grid(axis="x", visible=True)
    xplot.panel(bx, "b", x=-.50, y=1.01)

    lo, hi, edge = .1, 1000, 0
    errors = table("errors")
    for i, f in enumerate(FAMILIES):
        cx = fig.add_axes([.082 + i * .318, .09, .262, .322])
        own, kin = (np.array([r[k] for r in errors if r["family"] == f]) for k in ("own", "kin"))
        better = own < kin
        edge += int(((np.minimum(own, kin) < lo) | (np.maximum(own, kin) > hi)).sum())
        cx.fill_between([lo, hi], [lo, lo], [lo, hi], color=LOCAL, alpha=.055, lw=0, zorder=1)
        cx.plot([lo, hi], [lo, hi], color=INK2, lw=.9, zorder=2)
        cx.scatter(np.clip(kin, lo, hi), np.clip(own, lo, hi), s={"li": 6.5, "act": 11, "ps": 16}[f],
                   color=np.where(better, LOCAL, PEERS), alpha=.6, lw=0, zorder=3, clip_on=False)
        cx.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi), xlabel="Error with matched peers' records (%)")
        for a in (cx.xaxis, cx.yaxis):
            a.set_ticks([.1, 1, 10, 100, 1000], ["0.1", "1", "10", "100", "1,000"])
        cx.minorticks_off()
        cx.grid(axis="x", visible=True)
        if i == 0:
            cx.set_ylabel("Error with the site's own record (%)")
        note(cx, .96, .05, f"own record better\n{better.sum()} of {len(better)}", ha="right", va="bottom", size=7)
        note(cx, .05, .95, f"peers better\n{(~better).sum()}", va="top", size=7)
        title(cx, FAMILIES[f])
        xplot.panel(cx, "cde"[i], x=-.27 if i == 0 else -.17, y=1.03)
    nums["Edge"] = str(edge)
    fig.legend(handles=handles("own", "kin", "other"), loc="lower left", bbox_to_anchor=(.075, .488), ncol=3, columnspacing=1.6,
               handletextpad=.1, borderaxespad=0)
    xplot.save(fig, HERE, "fig_source")


# ----------------------------------------------------------------------------------------- Fig. 4
BANDS = ("1", "2", "3-5", "6-11", "12+")


def length():
    fig = plt.figure(figsize=(7.2, 4.5))
    curves, fixed = table("curves"), E25["curves"]["fixed_sites"]
    for i, (group, head) in enumerate((("all", "All lithium-ion plants"), ("fixed", f"The same {fixed} plants throughout"))):
        ax = fig.add_axes([.072 + i * .485, .585, .425, .315])
        g = [r for r in curves if r["group"] == group]
        for k, z, size in (("kin", 3, 4.2), ("own", 4, 4.4), ("shrink", 5, 2.6)):
            ax.plot([r["n"] for r in g], [r[k] for r in g], color=MARK[k][1], lw=1.1, marker=MARK[k][2], ms=size, mec="white",
                    mew=.35, label=MARK[k][0], zorder=z)
        ax.set(xlim=(.2, 35.8), ylim=(0, 16.5), xticks=[1, 6, 12, 18, 24, 30, 35], yticks=range(0, 16, 5),
               xlabel="Monthly records before the forecast")
        if i == 0:
            ax.set_ylabel("Error (% of intake)")
            ax.legend(loc="upper right", handlelength=1.5, borderaxespad=.2)
        title(ax, head)
        xplot.panel(ax, "ab"[i], x=-.13 if i == 0 else -.09, y=1.03)
    own, x = E24["own_better"], np.arange(len(BANDS))
    cx = fig.add_axes([.072, .105, .425, .315])
    cx.axhline(50, color=INK2, lw=1, ls=(0, (6, 4)), zorder=1)
    for shift, key, face, label in ((-.11, "all", LOCAL, "All plants"), (.11, "fixed", "white", f"Same {fixed} plants")):
        g = [own[key]["12-35" if key == "fixed" and k == "12+" else k] for k in BANDS]
        mid = 100 * np.array([v["share"] for v in g])
        lo, hi = 100 * np.array([v["ci"] for v in g]).T
        cx.errorbar(x + shift, mid, yerr=[mid - lo, hi - mid], fmt="o", color=LOCAL, mfc=face, mec=LOCAL, markersize=5,
                    markeredgewidth=1.1, elinewidth=1.05, capsize=2.4, zorder=4, label=label)
    cx.set(xlim=(-.5, 4.5), ylim=(44, 92), yticks=range(50, 91, 10), xlabel="Monthly records before the forecast",
           ylabel="Plants better predicted\nby their own record (%)")
    cx.set_xticks(x, [k.replace("-", "–") for k in BANDS])
    cx.legend(loc="upper left", handletextpad=.3, borderaxespad=.2)
    xplot.panel(cx, "c", x=-.13, y=1.03)
    dx = fig.add_axes([.65, .105, .335, .315])
    li = E21["li"]
    dx.axvline(0, color=INK2, lw=1, ls=(0, (6, 4)))
    for i, g in enumerate((li["early"], li["by_n"]["3-5"], li["by_n"]["6-11"], li["late"])):
        v = g["rules"]["shrink"]
        m, (lo, hi) = v["delta"], v["delta_ci"]
        dx.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="D", color=MIX, markersize=4.8, elinewidth=1.05, capsize=2.6, markeredgewidth=.8)
    dx.set(xlim=(-3.65, .6), ylim=(3.5, -.5), xticks=[-3, -2, -1, 0], xlabel="Change in error from adding peers (points)")
    dx.set_yticks(range(4), ["1–2 records", "3–5", "6–11", "12 or more"])
    dx.grid(axis="y", visible=False)
    dx.grid(axis="x", visible=True)
    xplot.panel(dx, "d", x=-.285, y=1.03)
    xplot.save(fig, HERE, "fig_length")


# ----------------------------------------------------------------------------------------- Fig. 5
RULES = (("hold", "Last value held", HELD, "s"), ("own", "Its own trend", LOCAL, "o"), ("peer", "Other batteries' rate", PEERS, "^"))


def paired_errors(ax, e, top, digits, head, letter):
    for row in e:
        ax.plot(range(3), row, color="#d6d4cb", lw=.7, alpha=1 if len(e) < 20 else .55, zorder=2)
    for j, (_, _, colour, _) in enumerate(RULES):
        ax.scatter(np.full(len(e), j), e[:, j], s=9, color=colour, alpha=.6, lw=0, zorder=3)
        ax.plot([j - .27, j + .27], [e[:, j].mean()] * 2, color=colour, lw=2.4, solid_capstyle="butt", zorder=4)
        ax.text(j + .31, e[:, j].mean(), f"{e[:, j].mean():.{digits}f}", fontsize=6.8, va="center", color=INK, zorder=5,
                bbox=dict(fc="white", ec="none", pad=.4, alpha=.75))
    ax.set(xlim=(-.45, 2.8), ylim=(0, top))
    ax.set_xticks(range(3), ["Last value\nheld", "Its own\ntrend", "Others'\nrate"])
    ax.set_title(head, loc="left", fontsize=7.5, color=INK, pad=5)
    if (e > top).any():
        note(ax, .99, .985, f"{(e > top).sum()} errors above", ha="right", va="top", size=6.4, zorder=6,
             bbox=dict(fc="white", ec="none", pad=.6))
        nums["Beyond"] = str(int((e > top).sum()))
    xplot.panel(ax, letter, x=-.22, y=1.05)


def capacity():
    rows = table("capacity")
    van, german = ([r for r in rows if r["group"] == g] for g in ("van", "german"))
    days = sorted(k for k in van[0] if k[:2] == "20")
    first, second, last = (date.fromisoformat(d).toordinal() for d in (days[0], days[1], days[-1]))
    fig = plt.figure(figsize=(7.2, 5.15))
    w, h, x0, y0 = .168, .178, .075, .735
    for i, r in enumerate(van):
        ax = fig.add_axes([x0 + (i % 5) * (w + .0165), y0 - (i // 5) * (h + .045), w, h])
        seen = [(date.fromisoformat(d).toordinal(), r[d]) for d in days if r[d] is not None]
        ax.plot(*zip(*seen), color=INK, lw=.7, zorder=4)
        ax.scatter(*zip(*[p for p in seen if p[0] not in (first, second, last)]), s=6, color=INK, lw=0, zorder=4)
        for k, _, colour, shape in RULES:
            ax.plot([second, last], [r["start"], r[k]], color=colour, lw=1.15, ls=(0, (4, 2)), zorder=3)
            ax.scatter(last, r[k], s=17, marker=shape, color=colour, edgecolor="white", lw=.5, zorder=5)
        ax.scatter(*zip(*[p for p in seen if p[0] in (first, second)]), s=15, color=INK, lw=0, zorder=5)
        ax.scatter(last, r["outcome"], s=24, facecolor="white", edgecolor=INK, lw=1.15, zorder=6)
        ax.set(xlim=(first - 60, last + 70), ylim=(16.8, 22.2), yticks=[18, 20, 22])
        ax.set_xticks([date(y, 1, 1).toordinal() for y in (2019, 2020, 2021)], ["2019", "2020", "2021"] if i >= 5 else [])
        if i % 5:
            ax.set_yticklabels([])
        note(ax, .04, .06, f"Van {int(r['asset'][2:])}", va="bottom")
        if i == 0:
            xplot.panel(ax, "a", x=-.38, y=1.10)
        if i == 5:
            ax.set_ylabel("Measured capacity (kWh)", y=1.13)
    key = [plt.Line2D([], [], marker="o", color="none", mfc=INK, mec=INK, ms=4, label="Tests used"),
           plt.Line2D([], [], marker="o", color="none", mfc="white", mec=INK, mew=1.1, ms=5, label="Final test")]
    key += [plt.Line2D([], [], marker=s, color=c, mec="white", mew=.5, ms=5, lw=1.15, ls=(0, (4, 2)), label=n) for _, n, c, s in RULES]
    fig.legend(handles=key, loc="lower left", bbox_to_anchor=(x0 - .01, .935), ncol=5, columnspacing=1.5, handletextpad=.4, borderaxespad=0)

    def miss(group):
        return np.array([[abs(r[k] - r["outcome"]) for k, *_ in RULES] for r in group])

    with (OUT / "e13/forecast_targets.csv").open(encoding="utf-8", newline="") as src:
        us = np.array([[float(r[k]) for k in ("err_hold", "err_own", "err_source")] for r in csv.DictReader(src)])
    kept = json.loads((OUT / "e12/vehicles.json").read_text(encoding="utf-8"))["errors_kwh"]
    np.testing.assert_allclose(miss(van).mean(axis=0), [kept[k]["mean"] for k in ("hold", "own", "german")])
    for x, e, top, digits, head, letter in ((.075, miss(van), 3.2, 2, f"{len(van)} vans, error (kWh)", "b"),
                                            (.415, miss(german), 13.5, 2, f"{len(german)} home systems, error (points)", "c"),
                                            (.755, us, 62, 1, f"{len(us)} US plants, annual ratio (points)", "d")):
        paired_errors(fig.add_axes([x, .085, .235, .30]), e, top, digits, head, letter)
    xplot.save(fig, HERE, "fig_capacity")


# ----------------------------------------------------------------------------------------- Fig. 6
def dispatch():
    rows, v = table("schedule_all"), pairs()
    fig = plt.figure(figsize=(7.2, 4.6))
    peak = max(r["price"] for r in rows)
    for i, (period, head) in enumerate((("January", "January, with a peak price (shaded)"), ("October", "October, one price all day"))):
        ax = fig.add_axes([.075 + i * .307, .615, .288, .265])
        part = [r for r in rows if r["period"] == period and 72 <= r["hour"] < 120]          # its fourth and fifth days
        if (peak not in [r["price"] for r in part]) != PLANS["one_price"][period]:
            raise ValueError("The prices no longer match the panel titles")
        for r in part:
            if r["price"] == peak:
                ax.axvspan(r["hour"] - 72, r["hour"] - 71, color="#e6e2d5", lw=0, zorder=0)
        hours = np.array([r["hour"] for r in part]) - 71
        for k, label, colour, width, dash, z in (("kin", "Peers' losses", PEERS, 1.9, "-", 3), ("own", "The battery's own estimate", LOCAL, 1.4, "-", 4),
                                                 ("known", "Its actual losses", INK, 1.1, (0, (3, 1.6)), 5)):
            ax.plot(hours, [r[k] for r in part], color=colour, lw=width, ls=dash, zorder=z, label=label)
        ax.set(xlim=(0, 48), ylim=(0, 7.4), yticks=range(0, 8, 2))
        ax.set_xticks(range(0, 48, 12), ["day 1", "noon", "day 2", "noon"])
        ax.set_title(head, loc="left", fontsize=7.2, color=INK, pad=4)
        if i == 0:
            ax.set_ylabel("Energy in the battery (kWh)")
            fig.legend(*ax.get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(.066, .935), ncol=3, columnspacing=1.3,
                       handlelength=1.6, handletextpad=.5, borderaxespad=0)
            xplot.panel(ax, "a", x=-.24, y=1.14)
        else:
            ax.set_yticklabels([])

    bill = v["kin_bill_aud"].mean()
    saved = {k: bill - v[k + "_bill_aud"].mean() for k in ("known", "own")}
    np.testing.assert_allclose([bill, saved["known"], saved["own"]],
                               [E22["arms"]["kin"]["bill_aud"]["value"], E24["parameters"]["known_saving"]["aud"], E24["parameters"]["own_saving"]["aud"]])
    bx = fig.add_axes([.80, .615, .18, .265])
    for y, value, colour, text in ((0, bill, "#c9c7bd", f"A${bill:.0f}"), (1, saved["known"], INK, f"A${saved['known']:.2f}, or {100 * saved['known'] / bill:.2f}%"),
                                   (2, saved["own"], LOCAL, f"A${saved['own']:.2f}, or {100 * saved['own'] / bill:.2f}%")):
        bx.barh(y, value, .5, color=colour, lw=0, zorder=3)
        bx.text(5 if y == 0 else value + 5, y, text, va="center", fontsize=6.9, color=INK, zorder=5)
    bx.set(xlim=(0, 250), ylim=(2.55, -.55), xlabel="A$ per 56 days")
    bx.set_yticks([0, 1, 2], ["Bill with\npeers' losses", "Saved with\nactual losses", "Saved with\nown estimate"])
    bx.grid(axis="y", visible=False)
    bx.grid(axis="x", visible=True)
    xplot.panel(bx, "b", x=-.47, y=1.14)

    miss, paid = v["own_mae_kwh"] - v["kin_mae_kwh"], v["own_bill_aud"] - v["kin_bill_aud"]
    lower, higher = (miss < 0) & (paid < 0), (miss < 0) & (paid > 0)
    own = E22["contrasts"]["own_minus_kin"]
    if (lower.sum(), higher.sum()) != (own["both_lower"], own["error_lower_bill_higher"]):
        raise ValueError("The pairs no longer match their counts")
    rest = ~(lower | higher)
    alpha, beta = 100 * (v["own_alpha"] - v["known_alpha"]), 1000 * (v["own_beta"] - v["known_beta"])
    np.testing.assert_allclose(np.corrcoef(alpha, beta)[0, 1], E24["parameters"]["error_correlation"])
    cx, dx = fig.add_axes([.075, .10, .375, .365]), fig.add_axes([.605, .10, .375, .365])
    for px, a, b in ((cx, miss, paid), (dx, alpha, beta)):
        px.axhline(0, color=INK2, lw=.9, zorder=2)
        px.axvline(0, color=INK2, lw=.9, zorder=2)
        px.scatter(a[lower], b[lower], s=16, color=LOCAL, alpha=.8, lw=0, zorder=4)
        px.scatter(a[higher], b[higher], s=16, color=MIX, marker="^", alpha=.85, lw=0, zorder=4)
        px.scatter(a[rest], b[rest], s=14, facecolor="white", edgecolor=MUTED, lw=.9, zorder=4)
    cx.set(xlim=(-44, 32), ylim=(-4.8, 5.2), xlabel="Change in prediction error (kWh a month)", ylabel="Change in bill (A$ per 56 days)")
    note(cx, .015, .97, f"smaller error, higher bill: {higher.sum()}", va="top")
    note(cx, .015, .03, f"smaller error, lower bill: {lower.sum()}", va="bottom")
    dx.set(xlabel="Error in conversion loss (points)", ylabel="Error in standing loss (W)")
    dx.grid(axis="x", visible=True)
    note(dx, .97, .96, f"correlation {np.corrcoef(alpha, beta)[0, 1]:.2f}".replace("-", "−"), ha="right", va="top")
    xplot.panel(cx, "c", x=-.185, y=1.03)
    xplot.panel(dx, "d", x=-.185, y=1.03)
    xplot.save(fig, HERE, "fig_dispatch")


# ------------------------------------------------------------------------------ Supplementary Fig. 1
def history():
    """The four predictors by length of record, and the same target months with a shortened history."""
    li, x = E21["li"], np.arange(len(BANDS))
    fig = plt.figure(figsize=(7.2, 2.62))
    ax, bx = fig.add_axes([.074, .175, .392, .64]), fig.add_axes([.583, .175, .392, .64])
    for i, (k, label, colour, shape) in enumerate((("kin", *MARK["kin"]), ("global", "Joint regression", JOINT, "s"), ("own", *MARK["own"]),
                                                   ("shrink", *MARK["shrink"]))):
        ax.scatter(x + (i - 1.5) * .132, [li["by_n"][a]["rules"][k]["pooled"] for a in BANDS], color=colour, label=label, marker=shape,
                   edgecolor="white", linewidth=.55, s=23, zorder=4)
    ax.set(xlim=(-.5, 4.5), ylim=(0, 12.8), yticks=range(0, 13, 2), ylabel="Error (% of intake)", xlabel="Monthly records before the forecast")
    ax.set_xticks(x, [k.replace("-", "–") for k in BANDS])
    ax.legend(loc="lower left", bbox_to_anchor=(-.02, 1.02), ncol=2, columnspacing=1, handletextpad=.15, borderaxespad=0)
    xplot.panel(ax, "a", x=-.15, y=1.09)
    bx.axhline(0, color=PEERS, lw=1.2, ls="--")
    for i, k in enumerate(("r1", "r2", "r3", "r6", "r12")):
        v = li["fixed"]["rules"][k]
        m, (lo, hi) = v["delta"], v["delta_ci"]
        bx.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="o", color=LOCAL, markersize=5.8, elinewidth=1.1, capsize=2.8, markeredgewidth=.8)
    bx.set(xlim=(-.5, 4.5), ylim=(-2.1, .25), xlabel="Latest records supplied to the own ratio", ylabel="Own ratio less matched peers (points)")
    bx.set_xticks(x, [1, 2, 3, 6, 12])
    xplot.panel(bx, "b", x=-.18, y=1.09)
    xplot.save(fig, HERE, "fig_history")


# ------------------------------------------------------------------------------------ numbers and text
WORDS = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")


def show(v, places=2):
    return f"{round(v, places) + 0.:,.{places}f}".replace("-", "$-$")


def numbers():
    r, e, c, k, m, p = (E25[n] for n in ("one_rating", "errors", "curves", "capacity", "map", "plant"))
    curves = [v for v in table("curves") if v["group"] == "all"]
    best = [int(v["n"]) for v in curves if v["shrink"] < min(v["own"], v["kin"])]
    one = table("plant")
    miss = np.array([[v[s] - v["c"] for s in ("own", "kin", "other")] for v in one])
    # The fixed group's own record leads from this record onwards without exception.
    settled = max(c["fixed"]["not_lower"]) + 1
    if c["all"]["not_lower"] != [1] or min(best) != 2 or settled != 10:
        raise ValueError("The text on the length of the record no longer holds")
    if (miss.max(axis=1) < -200).sum() != 2 or k["vans"]["below_forecast"] != k["vans"]["assets"]:
        raise ValueError("The text on Fig. 3a or on the vans no longer holds")
    first_gap = next(n for n in range(2, 36) if n not in best)
    nums.update(
        SameHomes=str(r["homes"]), SameSize=f"{r['capacity_kwh']:g}", SamePower=f"{r['peak_kw']:g}", SameLow=show(r["q25"], 0),
        SameHigh=show(r["q75"], 0), SameLeast=show(r["lowest"], 0), SameMost=show(r["highest"], 0), SameWithin=show(r["within"], 1),
        PlantMonths=str(p["months"]), PlantPower=f"{p['mw']:g}", PlantOwn=str(int((np.abs(miss).argmin(axis=1) == 0).sum())),
        PsPoor=str(e["ps"]["own_above"]["50"]["sites"]), PsAll=str(e["ps"]["sites"]), LiPoor=str(e["li"]["own_above"]["50"]["sites"]),
        Settled=WORDS[settled] if settled < len(WORDS) else str(settled), MixUntil=WORDS[first_gap - 1],
        VanFell=show(k["vans"]["fell"]), VanSaid=show(k["vans"]["forecast_fall"]), VanBelow=str(k["vans"]["below_forecast"]),
        DeFell=show(k["german"]["fell"], 1), DeSaid=show(k["german"]["forecast_fall"], 1), DeBelow=WORDS[k["german"]["below_forecast"]],
        PeakRecord=str(c["peak"]["n"]), PeakIntake=show(c["peak"]["intake"], 0), PeakShare=show(100 * c["peak"]["share"], 0),
        MapAway=str(m["li"]["away"] + m["ps"]["away"]), MapNowhere=WORDS[m["li"]["nowhere"] + m["ps"]["nowhere"]],
        PsImplausible=str(E21["ps"]["description"]["fit24"]["invalid"]), PsLong=str(E21["ps"]["description"]["fit24"]["n"]),
        GapMean=show(PLANS["gap_kwh"]["own_less_kin"]["mean"], 1), GapMost=show(max(PLANS["gap_kwh"]["own_less_kin"]["largest"].values()), 1),
        ShortFallback=show(E21["li"]["by_n"]["3-5"]["fallback"], 0), ShortMonths=show(E21["li"]["by_n"]["3-5"]["months"], 0))
    if set(nums) - {"Edge", "Beyond"} and not all(n.isalpha() for n in nums):
        raise ValueError("A macro name must hold letters only")
    (HERE / "figure_numbers.tex").write_text("".join(rf"\newcommand{{\fg{n}}}{{{v}}}" + "\n" for n, v in nums.items()), encoding="utf-8")


def supplement():
    e, r, c = E25["errors"], E25["one_rating"], E25["curves"]
    def share(v):
        return "0" if v == 0 else "$<$0.1" if v < 5e-4 else show(100 * v, 1)

    body = []
    for f, name in FAMILIES.items():
        g = e[f]
        body.append(" & ".join([name, str(g["sites"]), show(g["own_median"]), show(g["kin_median"]),
                                *(f"{g['own_above'][k]['sites']} ({share(g['own_above'][k]['intake_share'])})" for k in ("20", "50", "100"))]) + r"\\")
    far = {f: E24["against_peers"]["cross"][f] for f in ("li", "ps")}
    early, short, pumped = E21["li"]["early"], E21["li"]["by_n"]["3-5"], E21["ps"]["description"]["fit24"]
    text = rf"""\subsection*{{Descriptions for the figures (E25)}}

The figures of the main text show stored results. We fixed the following additional descriptions on 22 December 2026,
after seeing their values in drafts, and recalculated them on the cluster. We fitted no model and scored no new
forecast. The programme first reproduced the stored spreads, errors and counts. A first run stopped at that check and wrote
nothing. Converting ratios to percent before taking medians had broken ties between sites, and we changed the order.

\paragraph{{Methods side by side.}} Supplementary Table~\ref{{tab:portfolio}} sets the predictors beside one another for the
three groups. Matched peers were more accurate than the other technology in {far['li']['rules']['other']['losses']} of the
{far['li']['positive']} lithium-ion and {far['ps']['rules']['other']['losses']} of the {far['ps']['positive']} pumped-storage
series with positive intake.

\begin{{table}}[htbp]\centering\small
\caption{{\textbf{{Estimating intake for a given delivery.}} All methods in a row were scored on the same months, after at least
twelve earlier monthly records at plants and six at homes. Errors are percentages of total intake. The ratio uses recent totals.
Local is the own forecast, with two terms when estimable and the ratio otherwise. Peers uses median coefficients from matched
installations, and Other the median coefficients of another technology, which could not be formed for the dates of the home
records. Weighted combines local and peer predictions. Joint learns a correction to the local prediction across installations.
The last column counts local wins over peers among series with positive intake in the scored months.}}
\label{{tab:portfolio}}
\setlength{{\tabcolsep}}{{4.4pt}}
\input{{../model_and_analysis/outputs/e21/portfolio.tex}}
\end{{table}}

\paragraph{{Errors at single sites.}} The own record can be the best of the sources and still predict poorly. Supplementary
Table~\ref{{tab:e25sites}} counts the sites whose own forecast missed by more than a fifth, a half or the whole of their intake over
the scored months. At pumped-storage plants, natural inflow and unmeasured changes in
the reservoir enter the monthly balance. There, {pumped['invalid']} of {pumped['n']} series with at least 24 eligible months
gave a proportional coefficient outside zero to one or a negative time term in the regression of $C-D$ on $C$ and $h$ described above.

\begin{{table}}[htbp]\centering\small
\caption{{\textbf{{How often the own record failed badly.}} Sites with positive intake in the months of the main comparison. Medians are
over sites, in percent of a site's intake. The last three columns count sites whose own forecast had an error above 20, 50 and 100\% of
their intake, with those sites' share of the group's intake in parentheses (\%).}}
\label{{tab:e25sites}}
\setlength{{\tabcolsep}}{{4pt}}
\fit{{\begin{{tabular}}{{@{{}}lrrrrrr@{{}}}}
\toprule
Group & Sites & Own median & Matched median & Above 20\% & Above 50\% & Above 100\%\\
\midrule
{chr(10).join(body)}
\bottomrule
\end{{tabular}}}}
\end{{table}}

\paragraph{{One rating.}} The ACT records give each battery's rated capacity and peak power. The commonest pair, {r['capacity_kwh']:g}~kWh
and {r['peak_kw']:g}~kW, was shared by {r['homes']} homes. Their median monthly ratios had quartiles of {show(r['q25'], 1)} and
{show(r['q75'], 1)}\% and ranged from {show(r['lowest'], 1)} to {show(r['highest'], 1)}\%. The interquartile range of one home's own
months had a median of {show(r['within'], 1)} points. A shared rating does not establish a shared model, and the
records do not say why the homes differ. The two homes in Fig.~2a of the main text are those with twelve months of positive intake whose
medians lie nearest these quartiles.

\paragraph{{Record by record.}} Fig.~4a,b of the main text gives the pooled error at each number of earlier records. The first two
records together cover {show(early['months'], 0)} site-months. Across all plants the own forecast had the lower error at every length from
the second record. Among the {c['fixed_sites']} plants scored throughout, it did so at the eighth record and at every length from the
tenth. With three to five records, {show(short['fallback'], 0)} of {show(short['months'], 0)} own forecasts still used the ratio.
The peak at the {c['peak']['n']}th record is one filing: {c['peak']['plant']} reported {show(c['peak']['intake'], 0)}~MWh taken in and none delivered
for April 2025, which makes up {show(100 * c['peak']['share'], 0)}\% of the absolute error at that point. We kept it.
Supplementary Fig.~\ref{{fig:history}} adds the joint regression and the comparison in which only the history changes.

\begin{{figure}}[htbp]\centering
\includegraphics[width=\linewidth]{{e25/fig_history}}
\caption{{\textbf{{The history available to a plant and the history used to make a prediction.}} \textbf{{a}}, Error at US lithium-ion plants
by the number of earlier eligible records. The sites and calendar months change between groups. Symbols are offset horizontally for
clarity. \textbf{{b}}, The same {show(E21['li']['fixed']['months'], 0)} target months at plants with at least twelve prior records, with the
history available to a single ratio estimator shortened. Negative values favour the own ratio over matched peers. Bars show paired 95\%
percentile intervals from 2,000 resamples of plant series.}}
\label{{fig:history}}
\end{{figure}}

\paragraph{{Examples.}} The plant in Fig.~3a of the main text is the one nearest the median errors of all three sources at once, in
log distance, among lithium-ion plants with at least 36 scored months. The household in Fig.~6a is the pair nearest the
means of three paired differences, each divided by its standard deviation. They are the changes in monthly error and in bill from the
fleet to the individual estimate and the saving from knowing the assigned parameters. Replaying its four plans returned the stored bills
to within $10^{{-6}}$ dollars. We first drew three January days. The plans lay closer together there than in the other periods, so we
replayed all four and show the fourth and fifth days of January beside those of October, when the import price stays the same all day. Over the
56 days the energy stored under the individual and fleet estimates differed by {show(PLANS['gap_kwh']['own_less_kin']['mean'])}~kWh on
average. The largest differences were {', '.join(show(PLANS['gap_kwh']['own_less_kin']['largest'][m], 1) for m in ('July', 'October', 'January'))}
and {show(PLANS['gap_kwh']['own_less_kin']['largest']['April'], 1)}~kWh in the July, October, January and April periods. State outlines in
Fig.~1b are from Natural Earth.
"""
    (HERE / "figures.tex").write_text(text, encoding="utf-8")


def text():
    if not {"Edge", "Beyond"} <= nums.keys():
        source()
        capacity()
    numbers()
    supplement()
    print(len(nums), "numbers written")


if __name__ == "__main__":
    xplot.style()
    jobs = dict(overview=overview, individual=individual, source=source, length=length, capacity=capacity, dispatch=dispatch,
                history=history, text=text)
    for name in sys.argv[1:] or jobs:
        jobs[name]()
