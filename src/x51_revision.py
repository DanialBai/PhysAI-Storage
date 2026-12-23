"""Typeset the revised main comparisons and the linked simulation from frozen CREATE summaries.

Run from model_and_analysis with conda run --no-capture-output -n fleet python src/x51_revision.py
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import xplot
from xplot import plt

OUT = Path(__file__).resolve().parents[1] / "outputs"
HERE = OUT / "e21"
HASH = {
    21: "986621b048217636e313e7c42183d8bc664fdf7eaa5a826f97028d05befd43d0",
    22: "ff166427eab2a4d98b48e5bffeadbeaa5e4b2cf3b4ef6e04762f13ed92c97914",
    23: "a9edfa855bc219a7c5681bdfccd2fb0493a0c8178ac687cf2354d5a35bd15736",
}
nums = {}


def fetch(n):
    f = OUT / f"e{n}" / "results.json"
    if hashlib.sha256(f.read_bytes()).hexdigest() != HASH[n]:
        raise ValueError(f"Unexpected CREATE export {n}")
    return json.loads(f.read_text(encoding="utf-8"))


def add(key, x, p=2):
    if key in nums or not key.isalpha():
        raise ValueError(key)
    nums[key] = f"{x:,.{p}f}".replace("-", "$-$")


def write(name, rows):
    (HERE / (name + ".tex")).write_text("\n".join(rows) + "\n", encoding="utf-8")


def records(data):
    names = {"li": "Lithium-ion plants", "act": "Home batteries", "ps": "Pumped storage"}
    rows = [r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
            r"System & Months & Ratio & Local & Peers & Other & Weighted & Joint & Local wins\\", r"\midrule"]
    for f, name in names.items():
        group = data[f]["late"]
        r = group["rules"]
        cross = data[f]["late_cross"]
        if cross["months"] not in (0, group["months"]):
            raise ValueError("The other technology was scored on different months")
        other = f"{cross['rules']['other']['pooled']:.2f}" if cross["months"] else "--"
        vals = [f"{r[k]['pooled']:.2f}" for k in ["ratio", "own", "kin", "shrink", "global"]]
        vals.insert(3, other)
        rows.append(" & ".join([name, f"{group['months']:,}", *vals,
                                 f"{r['kin']['losses']}/{group['positive']}"]) + r"\\")
    write("portfolio", [*rows, r"\bottomrule", r"\end{tabular}"])
    li = data["li"]
    late = li["late"]
    for k, v in dict(LiMonths=late["months"], LiN=late["series"], LiPos=late["positive"],
                     LiWin=late["rules"]["kin"]["losses"], EarlyN=li["early"]["months"]).items():
        add(k, v, 0)
    for g, series in [("Li", late), ("Start", li["early"]), ("Short", li["by_n"]["3-5"])]:
        for key in ("own", "kin", "shrink", "global", "ratio"):
            add(g + key.title(), series["rules"][key]["pooled"])
    add("Improvement", -late["rules"]["shrink"]["delta"], 3)
    add("ImproveLo", -late["rules"]["shrink"]["delta_ci"][1], 3)
    add("ImproveHi", -late["rules"]["shrink"]["delta_ci"][0], 3)


def learning(li):
    fig = plt.figure(figsize=(7.2, 4.47))
    ax = fig.add_axes([.074, .49, .392, .39])
    bx = fig.add_axes([.583, .49, .392, .39])
    cx = fig.add_axes([.236, .106, .417, .197])
    keys = ["1", "2", "3-5", "6-11", "12+"]
    x = np.arange(len(keys))
    teal, blue, orange, purple = "#098361", xplot.BLUE, "#d95d21", "#81579c"
    for i, (k, label, color, shape) in enumerate([
            ("kin", "Matched peers", teal, "^"), ("global", "Joint regression", purple, "s"),
            ("own", "Local", blue, "o"), ("shrink", "Weighted average", orange, "D")]):
        vals = [li["by_n"][a]["rules"][k]["pooled"] for a in keys]
        ax.scatter(x + (i - 1.5)*.132, vals, color=color, label=label, marker=shape,
                   edgecolor="white", linewidth=.55, s=23, zorder=4)
    ax.set(xlim=(-.5, 4.5), ylim=(0, 12.8), ylabel="Absolute error / total intake (%)",
           xlabel="Earlier monthly records available")
    ax.set_xticks(x, [t.replace("-", "–") for t in keys])
    ax.set_yticks(range(0, 13, 2))
    ax.legend(loc="lower left", bbox_to_anchor=(-.06, 1.005), ncol=2,
              columnspacing=1, handletextpad=.15, borderaxespad=0)
    xplot.panel(ax, "a", x=-.15, y=1.09)
    base = li["fixed"]["rules"]
    for i, k in enumerate(["r1", "r2", "r3", "r6", "r12"]):
        m, ci = base[k]["delta"], np.array(base[k]["delta_ci"])
        bx.errorbar(i, m, yerr=np.abs(ci[:, None] - m), fmt="o", color=blue, markersize=5.8,
                    elinewidth=1.1, capsize=2.8, markeredgewidth=.8)
    bx.axhline(0, color=teal, lw=1.2, ls="--")
    bx.set(xlim=(-.5, 4.5), ylim=(-2.1, .25), xlabel="Earlier records supplied to local ratio",
           ylabel="Error difference (percentage points)")
    bx.set_xticks(x, [1, 2, 3, 6, 12])
    bx.text(.5, 1.06, "Local ratio minus matched peers\nSame target months at every point",
            ha="center", va="bottom", transform=bx.transAxes, fontsize=7.3)
    xplot.panel(bx, "b", x=-.18, y=1.09)
    groups = [li["early"], *(li["by_n"][k] for k in keys[2:4]), li["late"]]
    cx.axvline(0, color=blue, lw=1.1, ls="--")
    cx.set(xlim=(-3.65, .60), ylim=(3.5, -.5), xticks=[-3, -2, -1, 0],
           xlabel="Weighted minus local error (percentage points)")
    cx.set_yticks(range(4), ["1–2 earlier records", "3–5", "6–11", "12+"])
    cx.text(1.1, 1.06, "Difference [95% interval]", ha="left", va="bottom",
            transform=cx.transAxes)
    for i, group in enumerate(groups):
        v = group["rules"]["shrink"]
        m, (lo, hi) = v["delta"], v["delta_ci"]
        cx.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="D", color=orange,
                    markersize=4.8, elinewidth=1.05, capsize=2.6, markeredgewidth=.85)
        p = 3 if i == 3 else 2
        value = f"{m:.{p}f}  [{lo:.{p}f}, {hi:.{p}f}]".replace("-", "−")
        cx.text(1.1, i, value, ha="left", va="center", transform=cx.get_yaxis_transform())
    xplot.panel(cx, "c", x=-.543, y=1.02)
    xplot.save(fig, HERE, "fig_learning")



def paired(data):
    path = OUT / "e22" / "pairs.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != "91f56cf8a58f670b1ad43c3c39cb5a0633be1cb5dd4975c0a26300263ce3b3c7":
        raise ValueError("Unexpected paired export")
    with path.open(encoding="utf-8", newline="") as src:
        rows = list(csv.DictReader(src))

    def change(key):
        return np.array([float(r["own_"+key]) - float(r["kin_"+key]) for r in rows])

    x, y = change("mae_kwh"), change("bill_aud")
    diff = data["contrasts"]
    own = diff["own_minus_kin"]
    assert len(x) == data["homes"]
    assert np.sum((x < 0) & (y < 0)) == own["both_lower"]
    assert np.sum((x < 0) & (y > 0)) == own["error_lower_bill_higher"]
    np.testing.assert_allclose([x.mean(), y.mean()],
                               [own["mae_kwh_month"]["value"], own["bill_aud"]["value"]])
    for k in ("kin", "own", "blend", "known"):
        arm = data["arms"][k]
        add("Bill"+k.title(), arm["bill_aud"]["value"])
        if "wape_pct" in arm:
            add("Test"+k.title(), arm["wape_pct"]["value"])
    add("Pairs", data["homes"], 0)
    add("TestMonths", data["late_months"], 0)
    add("Both", own["both_lower"], 0)
    add("Opposite", own["error_lower_bill_higher"], 0)
    add("Better", own["mae_kwh_month"]["lower"], 0)
    for k, v in [("BillDelta", "bill_aud"), ("ErrorDelta", "wape_pp")]:
        for a, b in [("", "value"), ("Lo", "lo"), ("Hi", "hi")]:
            add(k+a, own[v][b])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.68),
                                 gridspec_kw={"width_ratios": [1.6, 1]})
    fig.subplots_adjust(left=.078, bottom=.20, top=.865, right=.963, wspace=.61)
    blue, orange, dark = xplot.BLUE, "#cf5518", "#34393b"
    ax.axhline(0, color=dark, lw=.8)
    ax.axvline(0, color=dark, lw=.8)
    for select, c, m in [(y < 0, blue, "o"), (y > 0, orange, "^")]:
        ax.scatter(x[select], y[select], color=c, marker=m, edgecolor="white",
                   alpha=.86, linewidth=.45, s=18, zorder=4)
    ax.set(xlim=(-44, 32), ylim=(-4.6, 5), xticks=np.arange(-40, 31, 10),
           xlabel="Change in mean absolute error (kWh per month)",
           ylabel="Change in bill (A$ per 56 days)")
    ax.text(.5, 1.055, "Local minus peers, by household", transform=ax.transAxes,
            ha="center", va="bottom")
    xplot.panel(ax, "a", x=-.135, y=1.04)
    bx.axvline(0, linestyle="--", lw=.9, color=dark)
    labels = ["Local − peers", "Mean − peers", "Mean − local",
              "Peers − known", "Local − known", "Mean − known"]
    for i, key in enumerate(["own_minus_kin", "blend_minus_kin", "blend_minus_own",
                             "kin_minus_known", "own_minus_known", "blend_minus_known"]):
        v = diff[key]["bill_aud"]
        bx.errorbar(v["value"], i, xerr=[[v["value"]-v["lo"]], [v["hi"]-v["value"]]],
                    fmt="o", capsize=2.5, lw=1.2, markersize=5,
                    color=blue if i == 0 else dark, markeredgewidth=.8)
    bx.set(xlim=(-.65, 1.65), ylim=(5.5, -.5), xticks=[-.5, 0, .5, 1, 1.5],
           xlabel="Mean bill difference (A$ per 56 days)")
    bx.set_yticks(np.arange(6), labels)
    bx.text(.5, 1.055, "Paired comparisons", ha="center", va="bottom", transform=bx.transAxes)
    xplot.panel(bx, "b", x=-.40, y=1.04)
    xplot.save(fig, OUT / "e22", "fig_bills")


if __name__ == "__main__":
    xplot.style()
    main = fetch(21)["runs"]["main"]
    records(main)
    learning(main["li"])
    paired(fetch(22)["paired"])
    fetch(23)
    write("revision_numbers", [rf"\newcommand{{\rv{k}}}{{{v}}}" for k, v in nums.items()])
