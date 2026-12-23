"""Numbers, text, tables and Fig. 5 for the starting estimates of E26 (WORLD_SPEC section 32).

Run from model_and_analysis with
    conda run --no-capture-output -n fleet python -B src/x57_kernel.py [figure] [text] [spec]
Without a name all three are written: the figure, the macros with the supplementary passage, and the
tables of the working protocol. Reads the frozen CREATE summaries of E26, E21 and E23 only.
Fits nothing and scores nothing. It stops if a sentence of the manuscript no longer holds.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import xplot
from xplot import INK, INK2, MUTED, plt

PKG = Path(__file__).resolve().parents[1]
OUT = PKG / "outputs"
HERE = OUT / "e26"
LOCK = HERE / "lock-39520134"
HASH = {21: "986621b048217636e313e7c42183d8bc664fdf7eaa5a826f97028d05befd43d0",
        23: "a9edfa855bc219a7c5681bdfccd2fb0493a0c8178ac687cf2354d5a35bd15736",
        26: "e5249a0fa1d217971a4fd46c3dd11a87d04ee0c0c8b220503f3c0a7897463808"}
# Colour follows the source of a record, as in x56_figures.py. A combined forecast is drawn in ink: orange beside
# the brown of another technology fails the colour-vision check (validate_palette.js, all pairs).
LOCAL, PEERS, OTHER = xplot.BLUE, "#098361", "#a1660a"
STARTS = ("pub", "other", "rest", "median", "kin")
NAME = {"pub": "Published efficiency", "other": "Pumped storage", "rest": "Other technologies",
        "median": "All lithium-ion", "kin": "20 matched plants", "swap": "Closest plant"}
SHORT = {"pub": "Published", "other": "Pumped storage", "rest": "Other families", "median": "All lithium-ion",
         "kin": "20 matched"}
HUE = {"pub": MUTED, "other": OTHER, "rest": OTHER, "median": PEERS, "kin": PEERS, "swap": PEERS}
TAGS = (("_fixed", "Fixed weight", "o"), ("_learned", "Learned weights", "D"), ("_bayes", "Shrinkage", "s"))
BANDS = ("1", "2", "1-2", "3-5", "6-11", "12+")
SMALL = (("na", "Sodium-based"), ("ni", "Nickel-based"), ("fl", "Flow, as filed"), ("mix", "Mixed chemistry"),
         ("fw", "Flywheel"))
WORDS = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
nums = {}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(n):
    path = OUT / f"e{n}" / "results.json"
    if sha(path) != HASH[n]:
        raise ValueError(f"Unexpected CREATE export {n}")
    return json.loads(path.read_text(encoding="utf-8"))


E26, E21, E23 = fetch(26), fetch(21)["runs"]["main"], fetch(23)
# Where the record of the cluster's lock is present, the protocol beside the code must be the locked one.
if LOCK.exists() and (PKG / "hpc/e26_protocol.md").read_bytes() != (LOCK / "e26_protocol.md").read_bytes():
    raise ValueError("The protocol differs from the copy locked on the cluster")
LI, PS, VERDICT = E26["families"]["li"], E26["families"]["ps"], E26["expectations"]


def band(label, part="all", family=LI, group="by_n"):
    return family[group][label][part]


def val(tab, name, field="pooled"):
    return tab["rules"][name][field]


def show(v, places=2):
    return f"{round(v, places) + 0.:,.{places}f}".replace("-", "$-$")


def span(ci, places=2, flip=False):
    lo, hi = sorted(-v for v in ci) if flip else ci
    return f"{show(lo, places)} to {show(hi, places)}"


def cell(tab, name, places=2):
    try:
        return show(val(tab, name), places)
    except KeyError:
        return r"\textemdash"


def diff(tab, name, places=2):
    return f"{show(val(tab, name, 'delta'), places)}\\,[{show(val(tab, name, 'delta_ci')[0], places)}, " \
           f"{show(val(tab, name, 'delta_ci')[1], places)}]"


def checks():
    """Every sentence of the manuscript that rests on E26, stated as a condition."""
    late, cross = band("12+"), E21["li"]["late_cross"]["rules"]
    for mine, theirs in (("own", "own"), ("kin", "kin"), ("other", "other"), ("median", "median"), ("kin_learned", "shrink")):
        if abs(val(late, mine) - cross[theirs]["pooled"]) > 1.e-9:
            raise ValueError(f"E26 and E21 disagree on {mine}")
    told = (VERDICT["1"]["first_half"], VERDICT["1"]["second_half"], VERDICT["2"]["holds"], VERDICT["3"]["holds"],
            VERDICT["4"]["small_holds"], VERDICT["4"]["pumped_holds"], VERDICT["5"]["holds"])
    if told != (True, False, True, True, True, True, False) or list(VERDICT["4"]["families"]) != ["ni"]:
        raise ValueError("An expectation did not come out as the text reports")
    first = LI["first"]["rules"]
    apart = {s: first[s]["delta_ci"] for s in ("pub", "other", "median", "swap")}
    if not (apart["pub"][0] < 0 < apart["pub"][1] and apart["other"][0] < 0 < apart["other"][1] and apart["median"][1] < 0
            and max(first, key=lambda s: first[s]["pooled"]) == "swap"):
        raise ValueError("The text on a plant's first month no longer holds")
    if {round(first[s]["pooled"]) for s in ("pub", "other", "kin")} != {9}:
        raise ValueError("The three starts no longer err by about 9% in a plant's first month")
    start = band("1-2")
    names = [s + tag for s in STARTS for tag, *_ in TAGS if (s, tag) != ("pub", "_bayes")]
    if any(val(start, n, "delta_ci")[1] >= 0 for n in names):
        raise ValueError("A start no longer improves on the own record with one or two earlier records")
    if not .30 <= 1 - val(start, "kin_bayes") / val(start, "own") <= .37:
        raise ValueError("The shrinkage no longer removes about a third of the early error")
    faded = [val(late, s + tag, "delta") for s in STARTS for tag in ("_fixed", "_learned")]
    everything = [val(late, n, "delta") for n in names]
    if max(map(abs, faded)) > .05 or min(everything) < -.1 or val(late, "other_bayes", "delta_ci")[0] <= 0:
        raise ValueError("The text on twelve or more records no longer holds")
    if val(late, "kin_bayes", "delta_ci")[1] >= 0 or val(late, "kin_bayes", "delta_ci")[0] < -.3:
        raise ValueError("The gain of the shrinkage after twelve records is not as stated")
    losses = [round(val(late, s, "percent_of_loss")) for s in ("own", "kin", "other", "pub")]
    if losses != [21, 33, 47, 51]:
        raise ValueError("The shares of the port's losses are not those of the text")
    pumped = band("12+", family=PS)
    if max(abs(val(pumped, s + tag, "delta")) for s in STARTS for tag in ("_fixed", "_learned")) > .1:
        raise ValueError("A start changes the pumped-storage forecast with fading weights")
    gap = band("12+", "published", PS)["rules"]["pub"]
    if not gap["delta"] < 0 or {round(val(pumped, s)) for s in ("pub", "kin")} != {17}:
        raise ValueError("The published efficiency no longer matches matched pumped-storage plants")


# ----------------------------------------------------------------------------------------- numbers
def numbers():
    first, one, two, start, late = LI["first"], band("1"), band("2"), band("1-2"), band("12+")
    pumped = band("12+", family=PS)
    gain = first["rules"]["median"]
    public = max(val(start, "pub_fixed", "delta"), val(start, "pub_learned", "delta"))
    if show(val(start, "pub_fixed", "delta"), 1) != show(val(start, "pub_learned", "delta"), 1):
        raise ValueError("The two fading rules give the published efficiency different gains")
    nums.update(
        FirstMonths=show(first["months"], 0), FirstPub=show(val(first, "pub")), FirstOther=show(val(first, "other")),
        FirstKin=show(val(first, "kin")), FirstMedian=show(val(first, "median")), FirstSwap=show(val(first, "swap")),
        FirstGain=show(-gain["delta"], 1), FirstGainLo=show(-gain["delta_ci"][1], 1), FirstGainHi=show(-gain["delta_ci"][0], 1),
        OneOwn=show(val(one, "own")), OneKin=show(val(one, "kin")), OneBayes=show(val(one, "kin_bayes")),
        OneOther=show(val(one, "other_bayes")), TwoOwn=show(val(two, "own")), TwoBayes=show(val(two, "kin_bayes")),
        StartBayes=show(val(start, "kin_bayes")), StartGain=show(-val(start, "kin_bayes", "delta")),
        StartGainLo=show(-val(start, "kin_bayes", "delta_ci")[1]), StartGainHi=show(-val(start, "kin_bayes", "delta_ci")[0]),
        StartWins=str(val(start, "kin_bayes", "wins")), StartPos=str(start["positive"]),
        StartPub=show(-public, 1), StartOther=show(-val(start, "other_bayes", "delta"), 1),
        StartLearned=show(val(start, "kin_learned")),
        LatePub=show(val(late, "pub")), LateRest=show(val(late, "rest")), LateMedian=show(val(late, "median")),
        LossOwn=show(val(late, "own", "percent_of_loss"), 0), LossKin=show(val(late, "kin", "percent_of_loss"), 0),
        LossOther=show(val(late, "other", "percent_of_loss"), 0), LossPub=show(val(late, "pub", "percent_of_loss"), 0),
        LateGain=show(-val(late, "kin_bayes", "delta")), LateGainLo=show(-val(late, "kin_bayes", "delta_ci")[1]),
        LateGainHi=show(-val(late, "kin_bayes", "delta_ci")[0]), LateWins=str(val(late, "kin_bayes", "wins")),
        LatePos=str(late["positive"]), LateHarm=show(val(late, "other_bayes", "delta")),
        LateHarmLo=show(val(late, "other_bayes", "delta_ci")[0]), LateHarmHi=show(val(late, "other_bayes", "delta_ci")[1]),
        PsPub=show(val(pumped, "pub")), PsMedian=show(val(pumped, "median")), PsMonths=show(pumped["months"], 0),
        Held=WORDS[3], Part=WORDS[1], Failed=WORDS[1])
    if not all(n.isalpha() for n in nums):
        raise ValueError("A macro name must hold letters only")
    (HERE / "kernel_numbers.tex").write_text("".join(rf"\newcommand{{\kn{n}}}{{{v}}}" + "\n" for n, v in nums.items()),
                                             encoding="utf-8")


# ----------------------------------------------------------------------------------------- tables
def alone_rows():
    rows = [" & ".join(["First month", show(LI["first"]["months"], 0), r"\textemdash",
                        *(cell(LI["first"], s) for s in STARTS), cell(LI["first"], "swap")]) + r"\\"]
    for b in BANDS:
        t = band(b)
        rows.append(" & ".join([b.replace("-", "--"), show(t["months"], 0), cell(t, "own"), *(cell(t, s) for s in STARTS),
                                show(E21["li"]["late"]["rules"]["swap"]["pooled"]) if b == "12+" else r"\textemdash"]) + r"\\")
    return "\n".join(rows)


def mixed_rows(family=LI, group="by_n", bands=BANDS):
    rows = []
    for b in bands:
        t = family[group][b]["all"]
        if "rules" not in t:
            continue
        cells = [cell(t, s + tag) for s in STARTS for tag, *_ in TAGS if (s, tag) != ("pub", "_bayes")]
        rows.append(" & ".join([b.replace("-", "--"), show(t["months"], 0), cell(t, "own"), *cells]) + r"\\")
    return "\n".join(rows)


def contrast_rows():
    rows = []
    for b in BANDS:
        t, cost, costl, kin = band(b), band(b, "cost_bayes"), band(b, "cost_learned"), band(b, "rule_kin")
        rows.append(" & ".join([b.replace("-", "--"), diff(t, "kin_bayes"), diff(t, "other_bayes"), diff(t, "other_fixed"),
                                diff(t, "pub_fixed"), diff(cost, "other_bayes"), diff(costl, "other_learned"),
                                diff(kin, "kin_bayes")]) + r"\\")
    return "\n".join(rows)


def panel_rows():
    rows = []
    for b, t in LI["panel"].items():
        t = t["all"]
        rows.append(" & ".join([b.replace("-", "--"), show(t["months"], 0),
                                *(cell(t, n) for n in ("own", "kin", "kin_learned", "kin_bayes", "other", "other_fixed",
                                                       "other_bayes", "pub", "pub_fixed"))]) + r"\\")
    return "\n".join(rows)


def small_rows():
    rows = []
    for key, name in SMALL:
        g = E26["families"][key]["late"]
        for part, label in (("with_kind", "with"), ("without_kind", "without")):
            t = g[part]
            if not t.get("months"):
                continue
            head = [name, label, str(t.get("series", 0)), show(t["months"], 0)]
            if "rules" not in t:
                rows.append(" & ".join(head + ["no intake"] + [r"\textemdash"] * 4) + r"\\")
                continue
            rows.append(" & ".join(head + [cell(t, n) for n in ("own", "median", "other", "other_fixed", "other_bayes")]) + r"\\")
    return "\n".join(rows)


def supplement():
    first, one, two, start, mid, late = LI["first"], band("1"), band("2"), band("1-2"), band("3-5"), band("12+")
    pumped, v, cov = band("12+", family=PS), VERDICT, {k: E26["families"][k]["coverage"] for k in E26["families"]}
    counts = E26["counts"]
    ni = v["4"]["families"]["ni"]
    rule = {b: band(b, "rule_kin")["rules"]["kin_bayes"] for b in BANDS}
    pubgap = {b: band(b, "published")["rules"]["pub"] for b in ("1", "1-2", "12+")}
    eligible = {k: sum(n for name, n in counts.items() if name.startswith(k + "_")) for k in ("li", "ps", "na", "ni", "fl", "mix", "fw")}
    small_sources = sum(cov[k]["sources_ever"] for k, _ in SMALL)
    early = E21["li"]["early"]["rules"]
    if abs(early["shrink"]["pooled"] - val(start, "kin_learned")) > 1.e-9:
        raise ValueError("E26 and E21 disagree on the weighted average with one or two records")
    text = rf"""\subsection*{{Starting estimates and a plant's own record (E26)}}

We added this comparison on 23 December 2026, after everything above had been seen. It asks how specific a starting
estimate must be while a plant has no record, and what is left of the start once the plant's own record is added. The
protocol, five expectations and the wording each outcome would permit were recorded and hashed on the cluster before
scoring, and the programme ran once. It first recalculated seven forecasts of the reanalysis above (own, ratio, matched,
family median, closest peer, other technology and the weighted average) for all {show(LI['months'], 0)} lithium-ion and
{show(PS['months'], 0)} pumped-storage site-months and found no difference from the stored values. It would have written
nothing otherwise. Earlier that day we had regrouped the stored forecasts by number of records, which showed the other
technology used alone at each length of record.

\paragraph{{Records.}} The rules are those of the reanalysis: final monthly values through 2025 from plants that file
monthly quantities, dated equipment attributes and the order of observation. Besides lithium-ion and pumped-storage plants
we read sodium-based, nickel-based, flow and mixed-chemistry battery plants and flywheels in the same way
({show(eligible['na'], 0)}, {show(eligible['ni'], 0)}, {show(eligible['fl'], 0)}, {show(eligible['mix'], 0)} and
{show(eligible['fw'], 0)} eligible months). No compressed-air series files monthly quantities, and
{show(counts['chemistry_not_in_a_family'], 0)} months of other single chemistries were left out. Home batteries are not
included. In the order of observation, the homes of 2018 had no US source with twelve reported months.

\paragraph{{Starting estimates.}} Five estimates use no record of the target. The first is the fleet-average monthly
round-trip efficiency published for 2019 by the US Energy Information Administration, 82\% for batteries and 79\% for
pumped storage~\cite{{eia2021}}. The forecast is the delivery divided by that value. The page appeared in February 2021,
so for earlier months this estimate is a reference that no operator could have used, and the comparisons changed little
when we kept only the months from March 2021. The second is the median coefficients of the other technology, as above.
The third pools the eligible sources of all other families ({cov['ps']['sources_ever']} pumped-storage series and
{small_sources} of the small families became sources at some time). The mixed-chemistry family may contain lithium-ion
equipment, and plants filed as flow batteries resemble lithium-ion plants, so this estimate is not free of the target's
technology. The fourth is the median of all plants of the target's technology and the fifth that of the 20 matched plants.
The closest single plant is listed only.

\paragraph{{Adding the own record.}} Three rules treat every start alike. A fixed weight gives the own forecast $n/(n+2)$
after $n$ earlier records. Learned weights are those of the weighted average above, chosen from the past errors of the
family in bands of $n$ and kept apart for each start. The third rule, shrinkage, uses no past error of the target's
family. For the sources $S$ of a start let $(\alpha_0,b_0)$ be their median coefficients, with $b=\beta/P$. Let $s_\alpha$
and $s_b$ be 1.4826 times the median absolute deviations of the two coefficients across $S$, at least 0.01 and 0.001. Let
$\sigma$ be the median over $S$ of the root-mean-square residual of each source's own fit, in units of $Ph$ and at least
$10^{{-4}}$. Over the target's latest twelve eligible months $j$ the estimate minimises
\[
  \sum_j\Bigl(\frac{{C_j}}{{Ph_j}}-\alpha\frac{{x_j}}{{Ph_j}}-b\Bigr)^2
  +\Bigl(\frac{{\sigma}}{{s_\alpha}}\Bigr)^2(\alpha-\alpha_0)^2+\Bigl(\frac{{\sigma}}{{s_b}}\Bigr)^2(b-b_0)^2,
  \qquad 1\leq\alpha\leq5,\quad b\geq0,
\]
with $P$ the target's current power, and predicts $\alpha x+bPh$. It fits two terms from the first record. The published
efficiency has no sources and takes no shrinkage.

\paragraph{{Lithium-ion plants.}} Supplementary Table~\ref{{tab:e26alone}} gives the starts used alone and
Supplementary Table~\ref{{tab:e26mixed}} each start with the own record. In a plant's first month the published
efficiency, the pumped-storage coefficients and the matched plants could not be told apart, and the median of all
lithium-ion plants was {show(-val(first, 'median', 'delta'))} points more accurate than the matched plants
(95\% interval {span(val(first, 'median', 'delta_ci'), flip=True)}). The closest single plant was the least accurate.
With one or two earlier records every start improved on the own ratio under every rule, with intervals below zero.
In those months the weighted average of the reanalysis had erred by {show(early['shrink']['pooled'])}\%, which is
{show(-early['shrink']['delta'])} points below the own ratio (95\% interval {span(early['shrink']['delta_ci'], flip=True)}
in that analysis). Shrinkage towards matched plants gave {show(val(start, 'kin_bayes'))}\%.
After twelve or more records the fixed and the learned weights left the own forecast within
{show(max(abs(val(late, s + t, 'delta')) for s in STARTS for t in ('_fixed', '_learned')))} points whatever the start.
Shrinkage towards matched plants lowered the pooled error by {show(-val(late, 'kin_bayes', 'delta'), 3)} points
({span(val(late, 'kin_bayes', 'delta_ci'), 3, flip=True)}) and was the more accurate in {val(late, 'kin_bayes', 'wins')} of
{late['positive']} series. With every series weighted equally the change was {show(val(late, 'kin_bayes', 'mean_delta'))}
points ({span(val(late, 'kin_bayes', 'mean_delta_ci'))}). Supplementary Table~\ref{{tab:e26contrast}} gives the paired
differences.

\begin{{table}}[htbp]\centering\small
\caption{{\textbf{{Starting estimates used alone at lithium-ion plants.}} Pooled absolute error in percent of intake, by
the number of earlier monthly records. All estimates in a row were scored on the same months. The closest plant after
twelve records is from the reanalysis above.}}
\label{{tab:e26alone}}
\setlength{{\tabcolsep}}{{4pt}}
\fit{{\begin{{tabular}}{{@{{}}lrrrrrrrr@{{}}}}
\toprule
Earlier records & Months & Own & Published & Pumped storage & Other families & All lithium-ion & 20 matched & Closest\\
\midrule
{alone_rows()}
\bottomrule
\end{{tabular}}}}
\end{{table}}

\begin{{table}}[htbp]\centering\small
\caption{{\textbf{{Each start with the plant's own record.}} Pooled absolute error in percent of intake at lithium-ion
plants. F is the fixed weight, L the learned weights and S the shrinkage. The learned weights with the 20 matched plants
are the weighted average of the reanalysis above.}}
\label{{tab:e26mixed}}
\setlength{{\tabcolsep}}{{3pt}}
\fit{{\begin{{tabular}}{{@{{}}lrrrrrrrrrrrrrrrr@{{}}}}
\toprule
 & & & \multicolumn{{2}}{{c}}{{Published}} & \multicolumn{{3}}{{c}}{{Pumped storage}} & \multicolumn{{3}}{{c}}{{Other families}}
 & \multicolumn{{3}}{{c}}{{All lithium-ion}} & \multicolumn{{3}}{{c}}{{20 matched}}\\
\cmidrule(lr){{4-5}}\cmidrule(lr){{6-8}}\cmidrule(lr){{9-11}}\cmidrule(lr){{12-14}}\cmidrule(l){{15-17}}
Earlier records & Months & Own & F & L & F & L & S & F & L & S & F & L & S & F & L & S\\
\midrule
{mixed_rows()}
\bottomrule
\end{{tabular}}}}
\end{{table}}

\begin{{table}}[htbp]\centering\small
\caption{{\textbf{{Paired differences at lithium-ion plants.}} Percentage points of intake with 95\% percentile intervals
from 2,000 resamples of plant series. The first four columns are a combined forecast less the own forecast, so negative
values favour the combination. The next two are pumped storage less the 20 matched plants as the start, under shrinkage
and under learned weights. The last is shrinkage less learned weights with the matched plants.}}
\label{{tab:e26contrast}}
\setlength{{\tabcolsep}}{{3pt}}
\fit{{\begin{{tabular}}{{@{{}}lrrrrrrr@{{}}}}
\toprule
 & \multicolumn{{4}}{{c}}{{Less the own forecast}} & \multicolumn{{2}}{{c}}{{Pumped storage less matched}} & \\
\cmidrule(lr){{2-5}}\cmidrule(lr){{6-7}}
Earlier records & Matched, S & Pumped storage, S & Pumped storage, F & Published, F & S & L & S less L, matched\\
\midrule
{contrast_rows()}
\bottomrule
\end{{tabular}}}}
\end{{table}}

\paragraph{{Expectations.}} We had written down five.
\begin{{enumerate}}
\item With one earlier record, pumped storage added to the own record by learned weights would err by at most 1.1 points
more than the matched plants added the same way, and by at most 0.3 points with three to five records. The first half
held ({show(v['1']['one_record'])} points, {span(band('1', 'cost_learned')['rules']['other_learned']['delta_ci'])}). The
second failed narrowly ({show(v['1']['three_to_five'], 3)} points, {span(band('3-5', 'cost_learned')['rules']['other_learned']['delta_ci'])}).
As the protocol required in that case, the main text gives the measured costs and does not say that a start may come from
another technology without loss.
\item With twelve or more records all five starts added by learned weights would lie within 0.05 points of the own
forecast. This held (between {show(min(v['2']['deltas'].values()), 3)} and {show(max(v['2']['deltas'].values()), 3)} points).
\item With one earlier record the published efficiency and the pumped-storage coefficients, each used alone, could not
be told apart. This held: the published efficiency erred by {show(pubgap['1']['delta'])} points more
({span(pubgap['1']['delta_ci'])}). With one or two records and with twelve or more the interval excluded zero
({show(pubgap['1-2']['delta'])}, {span(pubgap['1-2']['delta_ci'])}; {show(pubgap['12+']['delta'])}, {span(pubgap['12+']['delta_ci'])}).
\item In at least half of the small families that have a start of their own kind, lithium-ion coefficients would be no
less accurate than that start, and at pumped-storage plants a lithium-ion start added by learned weights would lie within
0.05 points of the own forecast. Both held, the first on little evidence. Only the nickel-based family had such a start
in months with positive intake ({ni['series']} series, {ni['months']} months), where lithium-ion coefficients mispredicted
{show(ni['other'])}\% of intake and the family's own median {show(ni['kind'])}\%. At pumped storage the change was
{show(v['4']['pumped_delta'], 3)} points.
\item Shrinkage and learned weights with the matched plants would differ by less than 0.1 points at every length of
record. This failed. Shrinkage was more accurate by {show(-rule['1']['delta'])} points with one earlier record
({span(rule['1']['delta_ci'], flip=True)}) and by {show(-rule['2']['delta'])} with two ({span(rule['2']['delta_ci'], flip=True)}),
and within {show(max(abs(rule[b]['delta']) for b in ('3-5', '6-11', '12+')))} points afterwards. As the protocol required,
the main text reports the shrinkage and states that the weighted average understated what matched plants add to a short
record.
\end{{enumerate}}

\paragraph{{Pumped storage and the small families.}} At pumped-storage plants with twelve or more records
({show(pumped['months'], 0)} months) the own forecast mispredicted {show(val(pumped, 'own'))}\% of intake. Used alone, the
published efficiency gave {show(val(pumped, 'pub'))}\%, the matched plants {show(val(pumped, 'kin'))}\%, all pumped-storage
plants {show(val(pumped, 'median'))}\%, the other families {show(val(pumped, 'rest'))}\% and lithium-ion plants
{show(val(pumped, 'other'))}\%. A plain ratio therefore served this technology as well as fitted coefficients of matched
plants. The fixed and learned weights left the own forecast within
{show(max(abs(val(pumped, s + t, 'delta')) for s in STARTS for t in ('_fixed', '_learned')))} points. Shrinkage towards all
pumped-storage plants raised the error by {show(val(pumped, 'median_bayes', 'delta'))} points
({span(val(pumped, 'median_bayes', 'delta_ci'))}). Supplementary Table~\ref{{tab:e26small}} lists the small families. Their
own records were the most accurate source in each, and the counts allow no comparison between sources.

\begin{{table}}[htbp]\centering\small
\caption{{\textbf{{Small families after twelve or more records.}} Pooled absolute error in percent of intake. Months are
split by whether at least three other series of the family could supply a start of its own kind. The last two columns add
lithium-ion coefficients to the own record with the fixed weight (F) and by shrinkage (S).}}
\label{{tab:e26small}}
\setlength{{\tabcolsep}}{{4pt}}
\fit{{\begin{{tabular}}{{@{{}}llrrrrrrr@{{}}}}
\toprule
Family & Own-kind start & Series & Months & Own & Own kind & Lithium-ion & Lithium-ion, F & Lithium-ion, S\\
\midrule
{small_rows()}
\bottomrule
\end{{tabular}}}}
\end{{table}}

\paragraph{{Seen after scoring.}} Four things were not anticipated. Shrinkage towards pumped storage made a lithium-ion
plant's forecast worse than its own record after twelve or more months, by {show(val(late, 'other_bayes', 'delta'))} points
({span(val(late, 'other_bayes', 'delta_ci'))}) and in {val(late, 'other_bayes', 'losses')} of {late['positive']} series. The
rule takes its confidence from how closely the sources of a start agree with one another. We did not test which coefficient
carries the harm. Second, the pooled start of all other families was as accurate as the median of all lithium-ion plants
({show(val(late, 'rest'))} and {show(val(late, 'median'))}\% after twelve records), which its composition may explain.
Third, in a plant's first month the 20 matched plants were less accurate than the unmatched median. Fourth, in the fixed
group of {LI['panel_series']} plants the order of the rules changed from one band to the next and the intervals were wide
(Supplementary Table~\ref{{tab:e26panel}}).

\begin{{table}}[htbp]\centering\small
\caption{{\textbf{{The fixed group of {LI['panel_series']} lithium-ion plants.}} Pooled absolute error in percent of intake for
the plants scored at every record from the second to the thirty-sixth. L is learned weights, S shrinkage and F the fixed
weight.}}
\label{{tab:e26panel}}
\setlength{{\tabcolsep}}{{4pt}}
\fit{{\begin{{tabular}}{{@{{}}lrrrrrrrrrr@{{}}}}
\toprule
 & & & \multicolumn{{3}}{{c}}{{20 matched}} & \multicolumn{{3}}{{c}}{{Pumped storage}} & \multicolumn{{2}}{{c}}{{Published}}\\
\cmidrule(lr){{4-6}}\cmidrule(lr){{7-9}}\cmidrule(l){{10-11}}
Earlier records & Months & Own & Alone & L & S & Alone & F & S & Alone & F\\
\midrule
{panel_rows()}
\bottomrule
\end{{tabular}}}}
\end{{table}}
"""
    (HERE / "kernel.tex").write_text(text, encoding="utf-8")


def spec():
    """Tables for WORLD_SPEC section 32.7, in the wording of that file."""
    head = "| 此前记录 | 站月 | 本机 | 公布值 | 另一种技术 | 其余各技术 | 同技术全体 | 最像的 20 座 |\n|---|---:|---:|---:|---:|---:|---:|---:|\n"
    f = LI["first"]
    out = ["**单独使用**（合计误差，% 取电量）\n\n" + head + "| 0（投运当月） | " + " | ".join(
        [f"{f['months']:,}", "—", *(f"{val(f, s):.2f}" for s in STARTS)]) + " |\n"]
    for b in BANDS:
        t = band(b)
        out.append(f"| {b} | {t['months']:,} | {val(t, 'own'):.2f} | " + " | ".join(f"{val(t, s):.2f}" for s in STARTS) + " |\n")
    for tag, name in (("_fixed", "固定权重"), ("_learned", "学出的权重"), ("_bayes", "由数据定强度")):
        out.append(f"\n**加上本机，{name}**\n\n" + head)
        for b in BANDS:
            t = band(b)
            cells = ["—" if (s, tag) == ("pub", "_bayes") else f"{val(t, s + tag):.2f}" for s in STARTS]
            out.append(f"| {b} | {t['months']:,} | {val(t, 'own'):.2f} | " + " | ".join(cells) + " |\n")
    (HERE / "spec_tables.md").write_text("".join(out), encoding="utf-8")


# ----------------------------------------------------------------------------------------- Fig. 5
def title(ax, text):
    ax.set_title(text, loc="left", fontsize=7.8, fontweight="bold", color=INK, pad=5)


def figure():
    fig = plt.figure(figsize=(7.2, 5.5))
    late = band("12+")
    # a, starts used alone: a plant's first month and months with twelve or more earlier records
    ax = fig.add_axes([.175, .60, .285, .315])
    rows = ("pub", "other", "rest", "median", "kin", "swap")
    swap = E21["li"]["late"]["rules"]["swap"]
    for i, s in enumerate(rows):
        for shift, source, face in ((-.17, LI["first"]["rules"][s], "white"), (.17, swap if s == "swap" else late["rules"][s], HUE[s])):
            m, (lo, hi) = source["pooled"], source["ci"]
            ax.errorbar(m, i + shift, xerr=[[m - lo], [hi - m]], fmt="o", color=HUE[s], mfc=face, mec=HUE[s], markersize=4.8,
                        markeredgewidth=1.1, elinewidth=1.05, capsize=2.2, zorder=4)
    own = val(late, "own")
    ax.axvline(own, color=LOCAL, lw=1, ls=(0, (6, 4)), zorder=1)
    ax.text(own - .4, 2.5, "Own record, 12 or more records", fontsize=6.6, color=INK2, rotation=90, va="center", ha="right")
    ax.set(xlim=(0, 16.5), ylim=(5.6, -1.75), xticks=range(0, 16, 5), xlabel="Error (% of intake)")
    ax.set_yticks(range(len(rows)), [NAME[s] for s in rows])
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    key = [plt.Line2D([], [], marker="o", color="none", mfc=face, mec=INK2, mew=1.1, ms=4.8, label=label)
           for face, label in (("white", "First month"), (INK2, "12 or more records"))]
    ax.legend(handles=key, loc="upper right", handletextpad=.2, borderaxespad=.1, labelspacing=.3)
    title(ax, "Starts used alone")
    xplot.panel(ax, "a", x=-.57, y=1.03)
    # b and c, the start alone, the own record alone and both, by the number of earlier records
    curve, n = LI["curve"]["all"], range(1, 13)
    for i, (s, head, mark, alone) in enumerate((("kin", "Start: 20 matched plants", "^", "Start alone"),
                                               ("other", "Start: pumped storage", "X", "Start alone"))):
        bx = fig.add_axes([.555 + i * .235, .60, .195, .315])
        lines = [("own", LOCAL, "o", "-", LOCAL, "Own record alone", 4.2), (s, HUE[s], mark, "-", HUE[s], alone, 4.6),
                 (s + "_bayes", INK, "D", "-", INK, "Both, shrinkage", 3.3)]
        if s == "other":
            lines.append((s + "_fixed", INK2, "D", (0, (3, 2)), "white", "Both, fixed weight", 3.3))
        for k, colour, shape, dash, face, label, size in lines:
            bx.plot(list(n), [curve[str(j)][k] for j in n], color=colour, lw=1.1, ls=dash, marker=shape, ms=size, mfc=face,
                    mec=colour if face == "white" else "white", mew=.7 if face == "white" else .35, label=label,
                    zorder=5 if k.endswith("_bayes") else 3)
        bx.set(xlim=(.4, 12.6), ylim=(0, 13), xticks=[1, 3, 6, 9, 12], yticks=range(0, 13, 4))
        if i == 0:
            bx.set_ylabel("Error (% of intake)")
            bx.set_xlabel("Monthly records before the forecast", x=1.1)
        else:
            bx.set_yticklabels([])
        bx.legend(loc="upper right", handlelength=1.6, borderaxespad=.1, labelspacing=.3)
        title(bx, head)
        xplot.panel(bx, "bc"[i], x=-.27 if i == 0 else -.17, y=1.03)
    # d, change in error when a start is added to the own record
    for i, (b, head, lim, ticks) in enumerate((("1-2", "One or two records", (-5.6, .7), [-4, -2, 0]),
                                              ("12+", "12 or more records", (-.28, 1.3), [0, .5, 1]))):
        dx = fig.add_axes([.175 + i * .205, .095, .185, .33])
        t = band(b)
        dx.axvline(0, color=INK2, lw=1, ls=(0, (6, 4)), zorder=1)
        for r, s in enumerate(STARTS):
            for shift, (tag, _, shape) in zip((-.25, 0, .25), TAGS):
                if (s, tag) == ("pub", "_bayes"):
                    continue
                m, (lo, hi) = val(t, s + tag, "delta"), val(t, s + tag, "delta_ci")
                face = "white" if tag == "_fixed" else HUE[s]
                dx.errorbar(m, r + shift, xerr=[[m - lo], [hi - m]], fmt=shape, color=HUE[s], mfc=face, mec=HUE[s],
                            markersize=4.2 if shape != "o" else 4.5, markeredgewidth=1., elinewidth=1., capsize=1.8, zorder=4)
        dx.set(xlim=lim, ylim=(4.6, -.6), xticks=ticks)
        dx.set_yticks(range(len(STARTS)), [NAME[s] for s in STARTS] if i == 0 else [])
        dx.grid(axis="y", visible=False)
        dx.grid(axis="x", visible=True)
        title(dx, head)
        if i == 0:
            xplot.panel(dx, "d", x=-.88, y=1.03)
            dx.set_xlabel("Change in error from adding the start (points)", x=1.055)
    key = [plt.Line2D([], [], marker=shape, color="none", mfc="white" if tag == "_fixed" else INK2, mec=INK2, mew=1., ms=4.4,
                      label=label) for tag, label, shape in TAGS]
    fig.legend(handles=key, loc="lower left", bbox_to_anchor=(.175, .468), ncol=3, columnspacing=1.2, handletextpad=.2,
               borderaxespad=0)
    # e, hot-water tanks: next year's standing loss. Filled marks are means over homes, open marks medians.
    ex = fig.add_axes([.715, .095, .27, .33])
    cases = (("adjacent_5", "Five idle nights\nor more"), ("adjacent_2", "Two idle nights\nor more"))
    marks = (("own", "Home's own estimate", LOCAL, "o"), ("kin", "Other homes", PEERS, "^"), ("mix", "Mean of the two", INK, "D"))
    for r, (case, _) in enumerate(cases):
        g = E23[case]
        for row, stat in ((r - .14, "mean"), (r + .2, "median")):
            ex.plot([min(g[k][stat] for k, *_ in marks), max(g[k][stat] for k, *_ in marks)], [row, row], color="#d6d4cb",
                    lw=1.2, zorder=2)
            for k, label, colour, shape in marks:
                solid = stat == "mean"
                ex.plot(g[k][stat], row, marker=shape, color=colour, mfc=colour if solid else "white",
                        mec="white" if solid else colour, mew=.5 if solid else 1., ms=(6.2 if shape != "D" else 5.2) - (0 if solid else 1.4),
                        ls="none", label=label if (r == 0 and solid) else None, zorder=4)
        ex.text(1.03, r + .47, f"{g['homes']} homes", fontsize=6.6, color=INK2, ha="right", va="center")
    ex.set(xlim=(0, 1.05), ylim=(1.75, -1.5), xticks=[0, .25, .5, .75, 1.])
    ex.set_xlabel("Error in next year's standing loss\n(kWh per day)", linespacing=1.1)
    ex.set_yticks(range(2), [label for _, label in cases])
    ex.grid(axis="y", visible=False)
    ex.grid(axis="x", visible=True)
    ex.legend(loc="upper left", handletextpad=.2, borderaxespad=.1, labelspacing=.25)
    ex.text(.045, .775, "Filled, mean over homes; open, median", transform=ex.transAxes, fontsize=6.6, color=INK2, ha="left",
            va="top")
    title(ex, "Hot-water tanks")
    xplot.panel(ex, "e", x=-.42, y=1.03)
    xplot.save(fig, HERE, "fig_start")


def text():
    numbers()
    supplement()
    print(len(nums), "numbers written")


if __name__ == "__main__":
    xplot.style()
    checks()
    jobs = dict(figure=figure, text=text, spec=spec)
    for name in sys.argv[1:] or jobs:
        jobs[name]()
