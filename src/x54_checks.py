"""Render the E21 field checks from the exported CREATE summary, without fitting any forecasts.

    conda run --no-capture-output -n fleet python -B src/x54_checks.py
"""
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "outputs/e21"
SHA = "986621b048217636e313e7c42183d8bc664fdf7eaa5a826f97028d05befd43d0"
FAMILIES = {"li": "US lithium-ion plants", "ps": "US pumped-storage plants", "act": "ACT home batteries"}
SHORT = {"li": "Lithium-ion", "ps": "Pumped storage", "act": "Home batteries"}
NAMES = {
    "own": "Own", "ratio": "Latest ratio", "kin": "Matched", "median": "All peers",
    "swap": "Closest peer", "shrink": "Weighted average", "attributes": "Fleet regression",
    "global": "Joint regression",
}
DASH = r"\textemdash"


def number(x, places=2):
    if x is None:
        return DASH
    if not math.isfinite(x):
        raise ValueError(x)
    s = f"{round(x, places) + 0.:,.{places}f}"
    return s.replace("-", "$-$")


def count(x):
    return f"{x:,}"


def span(interval):
    return "[" + ", ".join(number(x) for x in interval) + "]"


def estimate(v, name="delta"):
    if abs(v[name]) < .05:
        return number(v[name], 3) + r"\,[" + ", ".join(number(x, 3) for x in v[name + "_ci"]) + "]"
    return number(v[name]) + r"\," + span(v[name + "_ci"])


def table(label, caption, headers, rows):
    n = len(headers)
    lines = [r"\begin{table}[htbp]\centering\small", r"\caption{" + caption + "}",
             r"\label{tab:e21" + label + "}", r"\setlength{\tabcolsep}{4pt}",
             r"\fit{\begin{tabular}{@{}l" + "r" * (n - 1) + r"@{}}",
             r"\toprule", " & ".join(headers) + r"\\", r"\midrule"]
    for row in rows:
        if isinstance(row, str):
            if lines[-1] != r"\midrule":
                lines.append(r"\midrule")
            lines.append(r"\multicolumn{" + str(n) + r"}{@{}l}{\textit{" + row + r"}}\\")
            continue
        if len(row) != n:
            raise ValueError(row)
        lines.append(" & ".join(row) + r"\\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}}", r"\end{table}"])


def check(res):
    """Catch inconsistent coverage, pair counts and signs before formatting results."""
    if res["draws"] != 2000 or sum(row["n"] for row in res["annual"].values()) != 62:
        raise ValueError("Unrecognised E21 summary")
    for run in res["runs"].values():
        for f in FAMILIES.keys() & run.keys():
            tab = run[f]
            coverage = tab["coverage"]
            assert tab["description"]["months"] == coverage["months"]
            common = sum(gr["months"] for gr in tab["by_n"].values())
            assert common == sum(gr["months"] for gr in tab["by_active"].values())
            assert common + tab["first"]["months"] + coverage.get("few_donors", 0) + coverage.get("no_power", 0) == coverage["months"]
            late = tab["late"]
            assert late["months"] == tab["fixed"]["months"]
            assert late["months"] - late["fallback"] == tab["late_fit"]["months"]
            assert late["trained"] == tab["late_trained"]["months"]
            assert late["months"] >= tab["fixed_active"]["months"]
            for group in ("late", "late_cross", "fixed", "fixed_active", "late_fit", "late_trained"):
                g = tab[group]
                if "rules" not in g:
                    continue
                for k, value in g["rules"].items():
                    if k != g["reference"]:
                        assert value["wins"] + value["losses"] + value["ties"] == g["positive"]
                        assert math.isclose(value["pooled"] - g["rules"][g["reference"]]["pooled"], value["delta"], abs_tol=1.e-9)


def flow(main):
    rows = []
    for f in FAMILIES:
        cohort = main[f]
        desc, counts, late = (cohort[k] for k in ("description", "coverage", "late"))
        missing = counts.get("no_power", 0)
        limited = counts.get("few_donors", 0)
        early = counts["months"] - missing - limited - late["months"]
        rows.append([SHORT[f], r"\,--\,".join(desc["period"]), count(desc["series"]), count(desc["months"]),
                     count(missing), count(limited), count(early), count(late["months"]), count(late["series"]),
                     count(late["positive"])])
    return table("flow", r"""\textbf{From eligible monthly records to the main comparisons.}
The first two counts give all series and months in each sample. We then set aside
months lacking a power scale, months with fewer than three eligible peers and
months with too little own history, in that order. The last three counts give the
remaining months, distinct series and series with positive total intake over those months.""",
                 ("Group", "Period", "Series", "Months", "No scale", "Few peers", "Short", "Scored", "Sites", "Positive"), rows)


def paired(main):
    rows = []
    for f, title in FAMILIES.items():
        group = main[f]["late"]
        rows.append(title + r", " + count(group["months"]) + " months")
        for key, name in NAMES.items():
            v = group["rules"][key]
            row = [name, number(v["pooled"]), number(v["median"]) + r"\," + span([v["q25"], v["q75"]])]
            if key == "own":
                row.extend([DASH] * 3)
            else:
                row.extend([estimate(v), estimate(v, "mean_delta"),
                            "/".join(count(v[s]) for s in ("wins", "ties", "losses"))])
            rows.append(row)
    return table("paired", r"""\textbf{Errors on identical months within each group.}
Errors are percentages of intake. Brackets after the median
give the first and third quartiles across series. The two differences are the
row's error less the own forecast's error, in percentage points, with paired
95\% intervals. The final column counts series where the row beats, ties or
loses to the own forecast.""",
                 ("Forecast", "Pooled", "Median [quartiles]", "Pooled difference", "Mean difference", "Win/tie/loss"), rows)


def robust(runs):
    rows = []
    main = runs["main"]
    for f, title in FAMILIES.items():
        tabs = [("Main", main[f]["late"])]
        if f != "act":
            tabs.extend((label, runs[k][f]["late"]) for k, label in
                        (("monthly", "M only"), ("lagged", "Prior filings"), ("nonflat", "Varying ratios")))
        tabs.extend((label, main[f][k]) for k, label in (("late_fit", "Own fit available"),
                    ("late_trained", "Regressions trained"), ("late_cross", "External source")))
        rows.append(title)
        for label, g in tabs:
            if "rules" not in g:
                rows.append([label, count(g["months"])] + [DASH] * 7)
                continue
            rules = g["rules"]
            row = [label, count(g["months"]), count(g["series"])]
            row.extend(number(rules[k]["pooled"]) for k in ("own", "kin", "shrink", "global"))
            row.extend([number(rules.get("other", {}).get("pooled")), estimate(rules["kin"])])
            rows.append(row)
    return table("robust", r"""\textbf{Sensitivity to reporting, fit availability and the source of the forecast.}
Each row compares pooled errors on the same months (\%). Weighted is the
average of own and matched predictions with a weight learned from earlier errors.
Joint uses the regression with own history. External uses pumped storage for
US lithium-ion plants and US lithium-ion plants for the other two groups. The last
column gives matched minus own in percentage points with a 95\% interval.
A dash denotes an unavailable or inapplicable comparison.""",
                 ("Sample", "Months", "Series", "Own", "Matched", "Weighted", "Joint", "External", "Difference"), rows)


def age(li):
    rows = []
    for key, name, bands in (
            ("by_n", "All earlier records", ("1", "2", "3-5", "6-11", "12+")),
            ("by_active", "Earlier months with positive intake and delivery", ("0", "1", "2", "3-5", "6-11", "12+")),
            ("balanced36", "All earlier records, same sites for 35 forecasts", ("1-2", "3-5", "6-11", "12-23", "24-35"))):
        rows.append(name)
        for label in bands:
            g = li[key].get(label)
            if not g or "rules" not in g:
                continue
            vals = g["rules"]
            row = [label.replace("-", "--"), count(g["months"]), count(g["series"]), count(g["positive"])]
            row.extend(number(vals[k]["pooled"]) for k in ("ratio", "own", "kin", "shrink", "global"))
            row.extend([count(vals["kin"]["losses"]), estimate(vals["kin"])])
            rows.append(row)
    return table("age", r"""\textbf{US lithium-ion plants by length of their earlier record.}
The first two panels group the same scored months in two ways.
The third retains only sites scored on every record from the second to the
thirty-sixth. The positive column counts series with positive total intake in
the scored months. The wins column counts those series in which the own
forecast beats the matched forecast. Errors are pooled percentages of
intake. The difference is matched minus own in points with a 95\% interval.""",
                 ("Earlier", "Months", "Series", "Positive", "Ratio", "Own", "Matched", "Weighted", "Joint", "Own wins", "Difference"), rows)


def fixed(main):
    rows = []
    for key, prefix, label in (("fixed", "r", "All recorded months"), ("fixed_active", "a", "Months with positive intake and delivery")):
        rows.append(label)
        for f in FAMILIES:
            g = main[f][key]
            if "rules" not in g:
                rows.append([SHORT[f], count(g["months"])] + [DASH] * 7)
                continue
            vals = g["rules"]
            row = [SHORT[f], count(g["months"]), count(g["series"]), number(vals["kin"]["pooled"])]
            row.extend(number(vals.get(prefix + str(length), {}).get("pooled")) for length in (1, 2, 3, 6, 12))
            rows.append(row)
    return table("fixed", r"""\textbf{Changing history length while keeping each target month fixed.}
Pooled errors (\% of intake) of the matched model and the own ratio, using
the indicated number of earlier records. Each row requires enough history for
its longest window, six months for homes and twelve for plants. The matched
model is unchanged across windows within a row.""",
                 ("Group", "Months", "Series", "Matched", "1", "2", "3", "6", "12"), rows)


def annual(data):
    rows = []
    for key, label in (("monthly", "Monthly values only"), ("annual", "Annual totals only"), ("mixed_or_unknown", "Mixed or unknown")):
        a = data[key]
        rows.append([label, count(a["n"])] + [number(a[k]) for k in ("hold", "own", "hindsight")] + [count(a["own_wins"])])
    return table("annual", r"""\textbf{Previously scored annual efficiency forecasts by reporting history.}
Mean absolute errors in percentage points. Holding uses the last annual
efficiency. The own fit uses the outcome year's delivery. Hindsight includes
the outcome in the fit. Wins compare the own fit with holding.""",
                 ("Earlier reporting", "Plants", "Holding", "Own fit", "Hindsight", "Own wins"), rows)


def description(main):
    li = main["li"]["description"]
    fit = li["fit24"]
    groups = []
    for key in FAMILIES:
        desc = main[key]["description"]
        v = desc["ratio"]
        groups.append(number(v["median"]) + r"\," + span([v["q25"], v["q75"]]) +
                      " for " + count(desc["positive_intake"]) + " " + FAMILIES[key])
    variance = main["variance"]
    shares = [number(x * 100, 2) + r"\%" for x in variance["shares"]]
    return rf"""\paragraph{{Differences between sites.}}
For series with positive intake over the record, the median [quartiles] of
total delivery divided by total intake was {groups[0]}, {groups[1]} and
{groups[2]}. Among the lithium-ion plants, {count(li["beyond_one"])}
ratios exceeded one. The corresponding count for pumped storage was
{count(main["ps"]["description"]["beyond_one"])}. Reservoir inflows and
changes in the energy stored complicate the interpretation of these ratios.

For {count(variance["series"])} US series with at least two months of positive
intake we also decomposed the variance of monthly $D/C$, weighting series
equally and months equally within each series. The variance of the two
technology means, the variance of site means within technologies and the
variance across months within sites accounted for {shares[0]}, {shares[1]} and
{shares[2]}, respectively. These uncapped ratios are sensitive to small
denominators. In pumped storage the average of the monthly ratios with
equal site weights was {number(main["ps"]["description"]["components"]["mean"])}.
The variance shares therefore describe the reported ratios and cannot
be read as a breakdown of physical loss. Supplementary
Table~\ref{{tab:e24spread}} sets them beside measures that a few extreme months
cannot dominate. In {count(fit["n"])} lithium-ion series spanning at least
24 eligible months we fitted $C-D=bC+ch$ by ordinary least squares. In
{count(fit["invalid"])} series $b$ lay outside $[0,1]$ or $c$ was negative.
A fitted time term can therefore be a poor measure of physical standing loss."""


def evidence(li):
    group = li["late"]
    rules = group["rules"]
    k = rules["kin"]
    direction = "lay above zero" if k["delta_ci"][0] > 0 else "did not lie wholly above zero"
    majority = "a majority" if 2 * k["losses"] > group["positive"] else "at most half"
    tests = [rules[m]["delta_ci"][0] > -.3 for m in ("shrink", "global")]
    conclusion = {
        (True, True): "Both intervals excluded an improvement of that size.",
        (True, False): "The interval excluded that improvement for the weighted average only.",
        (False, True): "The interval excluded that improvement for the joint regression only.",
        (False, False): "Neither interval excluded an improvement of that size.",
    }[tuple(tests)]
    loss = [number(rules[key]["percent_of_loss"], 1) + r"\%" for key in ("own", "kin")]
    return rf"""\paragraph{{Interpretation.}}
For US lithium-ion plants we expected the own forecast to improve on
the matched forecast. The interval for matched minus own {direction},
and the own forecast won in {majority} of the series with positive intake
({count(k["losses"])} of {count(group["positive"])}).
Weighting the two forecasts reduced the pooled error by
{number(-rules["shrink"]["delta"], 3)} percentage points, but increased the
mean of the individual errors by {number(rules["shrink"]["mean_delta"])} points.
The joint regression increased pooled error by {number(rules["global"]["delta"])} points.
As a scale check, absolute errors for own and matched amounted to
{loss[0]} and {loss[1]} of aggregate intake less delivery on these same
months. That denominator includes any unmeasured net change in stored energy.
For the weighted average and joint regression we asked whether the lower
limit for the pooled difference versus own exceeded $-0.3$ percentage points,
the improvement used as a reference in E20. {conclusion}
This check covers the specified estimators and does not establish equivalence."""


def generate(res):
    runs = res["runs"]
    main = runs["main"]
    li = main["li"]
    stats = main["counts"]
    early = li["early"]
    first = li["first"]
    return "\n\n".join([
        r"""\subsection*{Conditional forecasts from reported monthly values}

We designed this reanalysis (E21) after examining the original port tests
(E16--E18 and E20, below) and the reporting histories. We recorded checksums
of the protocol and code before scoring. All estimates are retrospective.
For each eligible month the task was to estimate intake $C$ given delivery
$D$, elapsed hours $h$ and, where measured, the change $\Delta S$ in stored
energy. The operating schedule was given.

\paragraph{Which months count.}
From the PUDL release of Forms EIA-923 and EIA-860~\cite{pudl} we used
final monthly storage records through 2025, grouped by plant and prime mover.
Gross generation $D$ and gross less net generation $C$ had to be present
and non-negative. We kept zeros. Monthly reporters (M) and plants supplying
individual monthly values once a year (AM) were eligible. Plants supplying
only annual totals (A) have estimated monthly values. We excluded those
plant-years and years without reporting codes throughout, including when
fitting peers and learning weights. A battery plant qualified when its latest
technology filing contained only the lithium-ion code among non-empty codes.
We identified pumped storage by prime mover. We assumed that operators
knew the current year's equipment attributes and had timely access to meter
readings. Public releases can arrive later.""",
        rf"""Of the eligible US lithium-ion plant-months, {count(stats["li_M"])}
were M and {count(stats["li_AM"])} were AM. We used the latest available
report year up to and including the target year, without filling from a
later year. The scale $P$ was the summed rated power of the series' existing
generators. Missing power precluded matching in that month.""",
        r"""In the Australian Capital Territory (ACT) trial~\cite{actnextgen}
we integrated consecutive finite readings within a local calendar month
by the trapezoidal rule, for intervals up to 450 seconds. Coverage had
to reach 80\% and integrated load had to be positive. We fixed the sign
from the first eligible month by whose end the correlation of mean power
and change in stored energy per hour reached 0.2 in absolute value over at
least 30 intervals with absolute mean power above 0.05~kW. That month
served as history. The power scale was the 99.5th percentile of absolute
power through the previous eligible month.""",
        flow(main),
        description(main),
        r"""\paragraph{Comparisons on the same months.}
We used the latest twelve eligible months, or all earlier eligible months
if fewer. The main comparison required at least twelve earlier records at
plants and six at homes (Supplementary Table~\ref{tab:e21flow}). We updated
models only after predicting all sites for the month. With $x=D+\Delta S$
and $\Delta S=0$ assumed at plants, the ratio forecast divides $x$ by
$\sum x/\sum C$ over the history, bounded to $[0.2,1.05]$ and set to one
for zero total intake. The own forecast fits $C=\alpha x+\beta h$ by
least squares with $1\leq\alpha\leq5$ and $\beta\geq0$. It falls back to
the ratio with fewer than three earlier records, non-positive total $x$
or $C$, or a range of $x/h$ no larger than $10^{-12}$.

Each eligible peer supplied its most recent fit using the same window length,
subject to the same minimum history for its group, without the fallback.
We excluded the target and required at least three peers. The matched
forecast uses the medians of $\alpha$ and $\beta/P$ among up to 20 nearest
peers and restores the time term with the target's $P$. Alternatives use
all eligible peers or the closest single peer. Euclidean coordinates were
$\log(P)/2$, log duration in hours (minimum 0.1), the first year of an
existing capacity record less 2020 divided by five, and indicators for
frequency regulation, AC coupling, DC coupling, firming co-located renewable
generation and arbitrage. Unreported or inapplicable coordinates were zero.
We broke ties by identifier.

\paragraph{Learning from several sites.}
Let $n$ count earlier records and $a$ those with positive intake and
delivery. The weighted average combines own and matched forecasts with
the weight on own chosen in steps of 0.05 from zero to one. We minimized
total absolute error on earlier months in the same group and history
band ($n=1$, 2, 3--5, 6--11 or at least 12), breaking ties in favour of the
smaller weight. Until 30 earlier site-months qualified we used $n/(n+2)$.""",
        r"""Two regressions used all earlier site-months in the same group where
both forecasts existed, including the target site's history. Each estimates
$(C-B)/(Ph)$, with baseline $B$. The fleet regression starts from the
matched forecast. It uses a constant, annual sine and cosine terms, matching
coordinates, their products with $u=x/(Ph)$ including $u$ itself, $u^2$
and the matched forecast divided by $Ph$. The joint regression starts from
the own forecast and adds the own and ratio forecasts and own minus matched,
each divided by $Ph$, recent $\sum x/(P\sum h)$, $a/n$, $\min(n,12)/12$ and
their products with $u$. We used weighted least squares with weights $Ph$
and a ridge penalty on each slope of 0.01 times its predictor's weighted
sum of squared deviations from the mean, floored before scaling at
$10^{-8}\sum Ph$. We used the baseline until 30 training site-months across
sites were available and bounded predicted intake from below at zero.""",
        r"""\paragraph{Uncertainty.}
For each method we divided summed absolute errors by summed intake over
the same months. We separately calculated this percentage within each
series, omitting zero-total series only from these individual comparisons.
We resampled whole series in pairs across methods 2,000 times, recomputing
the ratios of sums and the mean of the individual differences separately,
skipping undefined ratios. The 95\% percentile intervals condition on the
fitted forecasts. They omit uncertainty from refitting, shared training
records, common time shocks and model selection. Separate bootstrap draws
can give slightly different limits for identical sets of months.""",
        paired(main),
        evidence(li),
        r"""\paragraph{Sensitivity analyses.}
We rebuilt the US comparison three times, including histories, peer pools,
models and weights. The first used only M filings. The second used equipment
attributes and technology codes through the preceding year. The third
excluded plant-years with at least three months of positive intake and
delivery in which the range of $D/C$ was below 0.1\% of its median.
This retrospective screen uses a full year. A nearly constant ratio alone
does not establish that values were allocated. We also restricted the main
comparisons to months with a successful own fit, months after regression
training began and months with three or more eligible external sources.
The external forecast uses the medians across that group. Lithium-ion
plants and home batteries represent different applications of one technology.
No ACT month had enough eligible US lithium-ion peers for that comparison.""",
        robust(runs),
        rf"""\paragraph{{How much history.}}
In {count(first["months"])} first eligible records at US lithium-ion plants
with enough peers the matched forecast had a pooled error of
{number(first["rules"]["kin"]["pooled"])}\%. With one or two earlier records,
own and matched errors were {number(early["rules"]["own"]["pooled"])}\% and
{number(early["rules"]["kin"]["pooled"])}\%, respectively. Of {count(early["series"])}
series in that comparison, {count(early["positive"])} had positive total intake
in the scored months. The own forecast won in {count(early["rules"]["kin"]["losses"])}
of them. The pooled difference was {estimate(early["rules"]["kin"])}
percentage points (matched minus own, 95\% interval). At three to five
earlier records the ordering by pooled error reversed when we restricted the
comparison to the {count(li["balanced36"]["3-5"]["series"])} sites scored at
every record from the second to the thirty-sixth. Both intervals spanned zero.
Earlier records can include idle months or span reporting gaps, and the own
rule itself can change at three records. These comparisons do not establish
a universal time in service at which one method overtakes another.""",
        age(li),
        r"""We also shortened the history of each target month in turn while
retaining the ratio forecast throughout. In the second comparison we
counted only earlier records with positive intake and delivery. These
comparisons measure the effect of discarding observations at a given site
and date. They cannot reproduce commissioning conditions.""",
        fixed(main),
        r"""\paragraph{Reporting history of the annual targets.}
The annual test in Note~3 uses annual totals. For the subsequent comparison
that supplied each plant with its outcome year's delivery, we grouped the
existing E17 scores by reporting history through the forecast origin. Annual
totals allocated to months do not supply independent monthly measurements.
This post hoc grouping leaves the original forecasts unchanged.""",
        annual(res["annual"]),
    ]) + "\n"


if __name__ == "__main__":
    data = (HERE / "results.json").read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if sha != SHA:
        raise ValueError(f"E21 summary differs from the record ({sha})")
    summary = json.loads(data)
    check(summary)
    text = generate(summary)
    assert text.count(r"\begin{table}") == text.count(r"\end{table}") == 6
    assert text.count("{") == text.count("}")
    (HERE / "checks.tex").write_text(text, encoding="utf-8")
    print("E21 source verified. Wrote six tables to outputs/e21/checks.tex.")

