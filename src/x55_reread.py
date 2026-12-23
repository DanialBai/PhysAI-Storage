"""Fig. 2, the numbers quoted from the E24 descriptions and their supplementary tables.

Run from model_and_analysis with conda run --no-capture-output -n fleet python -B src/x55_reread.py
Reads the frozen CREATE summaries of E21 and E24 (WORLD_SPEC sections 26 and 30). Fits nothing.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import xplot
from xplot import plt

OUT = Path(__file__).resolve().parents[1] / "outputs"
HERE = OUT / "e24"
HASH = {
    21: "986621b048217636e313e7c42183d8bc664fdf7eaa5a826f97028d05befd43d0",
    24: "0e79b2ef561359c3df8f66031b6fd7722825fb6b050b0d1d0c145e25a131fa71",
}
LOCAL, PEERS, OTHER = xplot.BLUE, "#098361", "#a1660a"  # the first two as in x51; validated together
FAMILIES = {"li": "Lithium-ion plants", "act": "Home batteries", "ps": "Pumped storage"}
BANDS = {"1": "One", "2": "Two", "3-5": "Few", "6-11": "Some", "12+": "Many"}
LAST = {"12+": "12-35"}  # the fixed group is followed to its thirty-sixth record
WORDS = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
nums = {}


def fetch(n):
    f = OUT / f"e{n}" / "results.json"
    if hashlib.sha256(f.read_bytes()).hexdigest() != HASH[n]:
        raise ValueError(f"Unexpected CREATE export {n}")
    return json.loads(f.read_text(encoding="utf-8"))


def show(x, p=2):
    return f"{round(x, p) + 0.:,.{p}f}".replace("-", "$-$")


def add(key, x, p=2, ci=None):
    if key in nums or not key.isalpha():
        raise ValueError(key)
    nums[key] = show(x, p)
    if ci is not None:
        nums[key + "Lo"], nums[key + "Hi"] = (show(v, p) for v in ci)


def span(x, ci, p=2):
    return f"{show(x, p)} [{show(ci[0], p)}, {show(ci[1], p)}]"


def write(name, text):
    (HERE / name).write_text(text.rstrip() + "\n", encoding="utf-8")


def sources(main):
    """Local, matched and other-technology errors, scored on the same months in each row."""
    rows = {}
    for f in FAMILIES:
        late, cross = main[f]["late"], main[f]["late_cross"]
        row = {k: late["rules"][k]["pooled"] for k in ("own", "kin")}
        if cross["months"]:
            if cross["months"] != late["months"]:
                raise ValueError(f"{f}: the other technology was scored on different months")
            row["other"] = cross["rules"]["other"]["pooled"]
        if list(row.values()) != sorted(row.values()):
            raise ValueError(f"{f}: the order quoted in the text no longer holds")
        rows[f] = row
    return rows


def numbers(main, res, rows):
    for f in FAMILIES:
        name, late = f.title(), main[f]["late"]
        kin = late["rules"]["kin"]
        add(name + "Months", late["months"], 0)
        add(name + "Win", kin["losses"], 0)
        add(name + "Pos", late["positive"], 0)
        add(name + "Gap", kin["delta"], 2, kin["delta_ci"])
        for key, value in rows[f].items():
            add(name + key.title(), value)
        if f in res["against_peers"]["cross"]:
            far = res["against_peers"]["cross"][f]["rules"]["other"]
            add(name + "Far", far["delta"], 2, far["delta_ci"])
            add(name + "FarWin", far["losses"], 0)
        s = res["spread"][f]
        add(name + "Sites", s["sites"], 0)
        add(name + "Between", 100 * s["between"], 1)
        add(name + "Within", 100 * s["within"], 1)
        add(name + "Halves", s["halves"])
    add("RawWithin", 100 * res["variance"]["us"]["none"]["shares"][2], 0)
    own = res["own_better"]
    for label, word in BANDS.items():
        g = own["all"][label]
        add("Share" + word, 100 * g["share"], 0)
        add("Win" + word, g["own_better"], 0)
        add("Of" + word, g["sites"], 0)
        add("Fixed" + word, 100 * own["fixed"][LAST.get(label, label)]["share"], 0)
    shares = [own["all"][k]["share"] for k in BANDS]
    if shares != sorted(shares):
        raise ValueError("The share no longer rises with the record")
    add("FixedSites", own["fixed_sites"], 0)
    start = res["against_peers"]["bands"]["1-2"]["rules"]["shrink"]
    add("Rest", -start["delta"], 2, [-v for v in reversed(start["delta_ci"])])
    if not start["delta_ci"][0] < 0 < start["delta_ci"][1]:
        raise ValueError("Weighting can now be told from peers alone with one or two records")
    nums["HalfSites"] = WORDS[res["early_gain"]["sites_for_half"]]
    p = res["parameters"]
    add("Reversals", p["reversals"], 0)
    add("Farther", p["reversals_some_farther"], 0)
    for key, word in (("both", "Both"), ("neither", "Neither")):
        g = p["groups"][key]
        add(word + "Pairs", g["pairs"], 0)
        add(word + "Lower", g["bill_lower"], 0)
        add(word + "Higher", g["bill_higher"], 0)
    add("Offset", p["error_correlation"])
    add("KnownSaving", p["known_saving"]["aud"])
    add("KnownPercent", p["known_saving"]["percent"], 2, p["known_saving"]["percent_ci"])
    add("OwnSaving", p["own_saving"]["aud"])
    add("OwnPercent", p["own_saving"]["percent"], 2, p["own_saving"]["percent_ci"])
    add("AlphaNearer", p["alpha_nearer"], 0)
    add("BetaNearer", p["beta_nearer"], 0)
    write("reread_numbers.tex", "\n".join(rf"\newcommand{{\rr{k}}}{{{v}}}" for k, v in nums.items()))


def figure(rows, own):
    fig = plt.figure(figsize=(7.2, 2.62))
    ax = fig.add_axes([.142, .178, .404, .64])
    bx = fig.add_axes([.652, .178, .334, .64])
    ax.set(xscale="log", xlim=(1.9, 27), ylim=(2.5, -.62), xlabel="Absolute error / total intake (%)")
    ax.set_xticks([2, 5, 10, 20], ["2", "5", "10", "20"])
    ax.xaxis.minorticks_off()
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.spines["left"].set_visible(False)
    ax.set_yticks(range(3), list(FAMILIES.values()))
    marks = {"own": ("Local", LOCAL, "o", 33), "kin": ("Matched peers", PEERS, "^", 36),
             "other": ("Another technology", OTHER, "X", 38)}
    for y, row in enumerate(rows.values()):
        ax.plot([min(row.values()), max(row.values())], [y, y], color=xplot.NEUTRAL, lw=1.1, zorder=2)
        for key, value in row.items():
            _, colour, shape, size = marks[key]
            ax.scatter(value, y, color=colour, marker=shape, s=size, edgecolor="white", linewidth=.7, zorder=4)
            ax.text(value, y - .19, f"{value:.2f}", ha="center", va="bottom", fontsize=6.9, color=xplot.INK2,
                    bbox=dict(fc="white", ec="none", pad=.7), zorder=3)
    for label, colour, shape, size in marks.values():
        ax.scatter([], [], color=colour, marker=shape, s=size, edgecolor="white", linewidth=.7, label=label)
    ax.legend(loc="lower left", bbox_to_anchor=(-.03, 1.02), ncol=3, columnspacing=1.1, handletextpad=.2,
              borderaxespad=0)
    xplot.panel(ax, "a", x=-.345, y=1.05)

    x = np.arange(len(BANDS))
    bx.axhline(50, color=xplot.INK2, lw=1, ls=(0, (6, 4)), zorder=1)
    for shift, key, face, label in ((-.11, "all", LOCAL, "All plants"),
                                    (.11, "fixed", "white", f"Same {own['fixed_sites']} plants")):
        group = [own[key][LAST.get(k, k) if key == "fixed" else k] for k in BANDS]
        mid = 100 * np.array([g["share"] for g in group])
        lo, hi = 100 * np.array([g["ci"] for g in group]).T
        bx.errorbar(x + shift, mid, yerr=[mid - lo, hi - mid], fmt="o", color=LOCAL, mfc=face, mec=LOCAL,
                    markersize=5, markeredgewidth=1.1, elinewidth=1.05, capsize=2.4, zorder=4, label=label)
    bx.set(xlim=(-.5, 4.5), ylim=(44, 92), xlabel="Earlier monthly records available",
           ylabel="Plants better predicted locally (%)", yticks=range(50, 91, 10))
    bx.set_xticks(x, [k.replace("-", "–") for k in BANDS])
    bx.legend(loc="lower left", bbox_to_anchor=(-.02, 1.02), ncol=2, columnspacing=1.2, handletextpad=.3,
              borderaxespad=0)
    xplot.panel(bx, "b", x=-.19, y=1.05)
    xplot.save(fig, HERE, "fig_sources")


def table(label, caption, head, rows):
    lines = [r"\begin{table}[htbp]\centering\small", r"\caption{" + caption + "}", r"\label{tab:" + label + "}",
             r"\setlength{\tabcolsep}{4pt}", r"\fit{\begin{tabular}{@{}l" + "r" * (head[-1].count("&")) + "@{}}",
             r"\toprule", *head, r"\midrule", *(" & ".join(r) + r"\\" for r in rows),
             r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    return "\n".join(lines)


def supplement(main, res):
    s, v = res["spread"], res["variance"]
    spread = table(
        "e24spread", r"""\textbf{How far monthly ratios differ between sites and within a site.}
Ratios are $(D+\Delta S)/C$ in months with positive intake, in percent. Between sites gives the
interquartile range of the sites' median ratios. Within a site gives the interquartile range of a
site's own months, as the median across sites. Halves gives the rank correlation across sites
between a site's median in the first and in the second half of its record. Brackets are 95\%
percentile intervals from 2,000 resamples of sites. The last three columns give the share of the
variance of monthly ratios that lies between sites, with the ratios as they stand and with
ratios limited to 0--1.2 or to 0.2--1.05.""",
        [r" & & & & & & \multicolumn{3}{c}{Variance between sites (\%)}\\", r"\cmidrule(l){7-9}",
         r"Group & Sites & Months & Between sites & Within a site & Halves & No limit & 0--1.2 & 0.2--1.05\\"],
        [[FAMILIES[f], show(s[f]["sites"], 0), show(s[f]["months"], 0),
          span(100 * s[f]["between"], [100 * c for c in s[f]["between_ci"]], 1),
          span(100 * s[f]["within"], [100 * c for c in s[f]["within_ci"]], 1),
          span(s[f]["halves"], s[f]["halves_ci"]),
          *(show(100 * v[f][k]["shares"][1], 1) for k in ("none", "0-1.2", "0.2-1.05"))] for f in FAMILIES])
    own, bands = res["own_better"], res["against_peers"]["bands"]
    rows = []
    for k in BANDS:
        g, h, w = own["all"][k], own["fixed"][LAST.get(k, k)], bands[k]["rules"]["shrink"]
        rows.append([k.replace("-", "--"), f"{g['own_better']}/{g['sites']}", span(100 * g["share"], [100 * c for c in g["ci"]], 0),
                     f"{h['own_better']}/{h['sites']}", span(100 * h["share"], [100 * c for c in h["ci"]], 0),
                     span(w["delta"], w["delta_ci"]), f"{w['wins']}/{w['losses']}"])
    grown = table(
        "e24bands", rf"""\textbf{{US lithium-ion plants: where the own record was the better guide.}}
Counts and shares of series with positive intake in which the own forecast had a smaller error than
the matched forecast, for all plants and for the {own['fixed_sites']} followed from the second to the
thirty-sixth record (12--35 earlier records in the last row). The last two columns give the pooled
error of the weighted average less that of the matched forecast, in percentage points, and the series
in which the weighted average had the smaller or the larger error. Brackets are 95\% intervals.""",
        [r" & \multicolumn{2}{c}{All plants} & \multicolumn{2}{c}{Same plants} & \multicolumn{2}{c}{Weighted less matched}\\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}",
         r"Earlier records & Own better & Share (\%) & Own better & Share (\%) & Difference & Smaller/larger\\"], rows)
    us, early = v["us"], res["early_gain"]
    rest = bands["1-2"]["rules"]["shrink"]
    far = {f: res["against_peers"]["cross"][f]["rules"]["other"] for f in ("li", "ps")}
    text = rf"""\subsection*{{Describing the stored forecasts (E24)}}

We defined the following descriptions on 22 December 2026, after E21 and E22 had been scored and
after looking at the values, and recalculated them on the cluster. They carry no expectations.
We fitted no model and scored no new forecast. The programme first reproduced the stored errors,
counts and variance shares of E21.

\paragraph{{Sites and months.}} The variance shares above weight each month's squared deviation. A
month with very little intake can have a ratio far above one and dominate them. We therefore
compared quartile ranges (Supplementary Table~\ref{{tab:e24spread}}). Among lithium-ion plants with at
least twelve months of positive intake, the plants' medians had an interquartile range of
{show(100 * s['li']['between'], 1)} points and a typical plant's own months one of
{show(100 * s['li']['within'], 1)} points. The same held for home batteries with at least six
such months. Pumped-storage plants differed about as much from month to month as from each other.
Limiting ratios to 0--1.2 raised the share of variance between lithium-ion plants from
{show(100 * v['li']['none']['shares'][1], 0)}\% to {show(100 * v['li']['0-1.2']['shares'][1], 0)}\%, and
limiting them to 0.2--1.05, the bounds of the ratio forecast, gave
{show(100 * v['li']['0.2-1.05']['shares'][1], 0)}\%. Across both US technologies together the shares
between technologies, between sites and within sites were
{', '.join(show(100 * x, 1) for x in us['0-1.2']['shares'][:2])} and {show(100 * us['0-1.2']['shares'][2], 1)}\%
with the first limit. We removed no month. These measures describe flows at the meter and do not
say why sites differ.

{spread}

\paragraph{{Sources and records.}} On the months of the main comparison, coefficients from the other
technology gave a pooled error {span(far['li']['delta'], far['li']['delta_ci'])} points above that of
matched peers at lithium-ion plants and {span(far['ps']['delta'], far['ps']['delta_ci'])} points at
pumped storage. The own forecast beat the matched forecast in a growing share of lithium-ion plants as
records accumulated (Supplementary Table~\ref{{tab:e24bands}}). With one or two earlier records the
weighted average improved on matched peers by {show(-rest['delta'])} points (95\% interval
{show(-rest['delta_ci'][1])} to {show(-rest['delta_ci'][0])}). Its net gain over the own ratio in that
group was concentrated: {early['sites_for_half']} of {early['sites']} plants, taken in order of
their gain, account for half of it.

{grown}"""
    write("reread.tex", text)
    p = res["parameters"]["groups"]
    names = {"both": "Both", "alpha_only": r"Only $\alpha$", "beta_only": r"Only $\beta$", "neither": "Neither"}
    body = [" & ".join([names[k], str(g["pairs"]), str(g["bill_lower"]), str(g["bill_higher"]), span(g["mean"], g["ci"])]) + r"\\"
            for k, g in p.items()]
    write("table_nearness.tex", "\n".join(
        [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
         r"Individual estimate nearer in & Pairs & Lower bill & Higher bill & Mean change in bill (\aud)\\",
         r"\midrule", *body, r"\bottomrule", r"\end{tabular}"]))


if __name__ == "__main__":
    xplot.style()
    field, reread = fetch(21)["runs"]["main"], fetch(24)
    order = sources(field)
    numbers(field, reread, order)
    figure(order, reread["own_better"])
    supplement(field, reread)
    print(len(nums), "numbers written")
