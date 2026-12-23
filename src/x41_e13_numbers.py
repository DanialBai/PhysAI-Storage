"""Write what the manuscript prints of the field test on the EIA forms (E13) from its scored results.

    conda run --no-capture-output -n fleet python src/x41_e13_numbers.py

Reads outputs/e13/results.json, forecast_targets.csv and feasibility.json (brought back from the
cluster and checked against SHA256SUMS) and writes, beside them, field_numbers.tex (macros for
main.tex and supplement.tex) and four table bodies. No number of E13 is typed in the manuscript.
Protocol and results: analysis/WORLD_SPEC.md sections 18 and 18.9.
"""
import csv
import json
import statistics
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[1] / "outputs" / "e13"


def interval(d, digits=2, scale=1.0):
    return "$%.*f$ ($%.*f$ to $%.*f$)" % (digits, scale * d["mean"], digits, scale * d["low"], digits, scale * d["high"])


def main():
    res = json.loads((FOLDER / "results.json").read_text())
    counts = json.loads((FOLDER / "feasibility.json").read_text())
    with (FOLDER / "forecast_targets.csv").open(newline="", encoding="utf-8") as f:
        targets = list(csv.DictReader(f))
    primary, rates, pumped, ratio = res["primary"], res["source_rates_by_cutoff"], res["pumped_storage_source"], res["ratio"]
    retire = res["retirement"]
    if len(targets) != primary["targets"]:
        raise ValueError("the table of targets and the summary disagree on how many targets there are")
    median = {m: statistics.median(float(r["err_" + m]) for r in targets) for m in ("hold", "own", "source", "pumped")}
    for m in ("hold", "own", "source"):
        if abs(median[m] - primary["median_abs_error"][m]) > 1e-9:
            raise ValueError(f"median error of {m} in the table of targets differs from the summary")
    lithium = [100 * v["lithium"]["median"] for v in rates.values()]
    water = [100 * v["pumped"]["median"] for v in rates.values()]
    horizons = [int(r["horizon"]) for r in targets]
    sens = res["sensitivity"]
    worse = [s["source_less_hold"]["mean"] for s in sens.values()]
    with (FOLDER / "retirement_cases.csv").open(newline="", encoding="utf-8") as f:
        cases = [r["technology"] for r in csv.DictReader(f)]
    if len(cases) != retire["counts"]["cases"]:
        raise ValueError("the table of cases and the summary disagree on how many cases there are")
    yearly = counts["targets"]["reporting_frequency_of_usable_battery_plant_years"]
    agree = counts["other_definition"]["rows_compared_and_agreeing_by_prime_mover"]["BA"]

    v = {
        "usTargets": primary["targets"],
        "usBatterySeries": counts["schedule"]["series_by_prime_mover"]["BA"],
        "usSourceMin": min(x["lithium"]["plants"] for x in rates.values()),
        "usSourceMax": max(x["lithium"]["plants"] for x in rates.values()),
        "usPumpedMin": min(x["pumped"]["plants"] for x in rates.values()),
        "usPumpedMax": max(x["pumped"]["plants"] for x in rates.values()),
        "usCutoffMin": min(rates), "usCutoffMax": max(rates),
        "usHorizonMin": min(horizons), "usHorizonMax": max(horizons),
        "usRateMin": f"{min(lithium):.2f}", "usRateMax": f"{max(lithium):.2f}",
        "usPumpedRateMin": f"{min(water):.2f}", "usPumpedRateMax": f"{max(water):.2f}",
        "usTargetRate": f"{100 * ratio['target_rate_median']:.2f}",
        "usTargetRateLow": f"{100 * ratio['target_rate_interval'][0]:.2f}",
        "usTargetRateHigh": f"{100 * ratio['target_rate_interval'][1]:.2f}",
        "usRatio": f"{ratio['lithium']['ratio']:.2f}",
        "usRatioLow": f"{ratio['lithium']['ratio_interval'][0]:.2f}",
        "usRatioHigh": f"{ratio['lithium']['ratio_interval'][1]:.2f}",
        "usPumped": f"{pumped['mean_abs_error']['pumped']:.1f}",
        "usSensMin": f"{min(worse):.2f}", "usSensMax": f"{max(worse):.2f}",
        "usWinOwn": primary["source_less_own"]["first_smaller"],
        "usWinHold": primary["source_less_hold"]["first_smaller"],
        "usHoldWins": primary["source_less_hold"]["second_smaller"],
        "usRetPlants": retire["counts"]["battery_plants_with_a_score"],
        "usRetRetired": retire["counts"]["plants_fully_retired"],
        "usRetCases": retire["counts"]["cases"],
        "usRiskSet": f"{retire['counts']['median_risk_set']:.0f}",
        "usRetFew": retire["counts"]["too_few_years_before"],
        "usRetEarly": retire["counts"]["index_year_too_early"],
        "usRetLithium": cases.count("LIB"), "usRetSodium": cases.count("NAB"),
        "usRetOther": len(cases) - cases.count("LIB") - cases.count("NAB"),
        "usLowUse": sum(float(r["discharged_y2"]) < 300 for r in targets),
        "usYearlyShare": f"{100 * yearly['A'] / sum(yearly.values()):.0f}",
        "usAgreeShare": f"{100 * agree['agree'] / agree['compared']:.0f}",
        "usRateInside": sum(-3 <= x <= -0.2 for x in lithium),
        "usRateYears": len(lithium),
    }
    for name, key in (("Hold", "hold"), ("Own", "own"), ("Source", "source")):
        v["us" + name] = f"{primary['mean_abs_error'][key]:.1f}"
        v["usMed" + name] = f"{primary['median_abs_error'][key]:.1f}"
    for name, d in (("DiffOwn", primary["source_less_own"]), ("DiffHold", primary["source_less_hold"]),
                    ("PumpedDiff", pumped["pumped_less_hold"])):
        for suffix, key in (("", "mean"), ("Low", "low"), ("High", "high")):
            v["us" + name + suffix] = f"{d[key]:.2f}"
    for s in "ABC":
        for suffix, key in (("", "concordance"), ("Low", "low"), ("High", "high")):
            v["usConc" + s + suffix] = f"{retire[s][key]:.2f}"
    (FOLDER / "field_numbers.tex").write_text(
        "\n".join(r"\newcommand{\%s}{%s}" % item for item in v.items()) + "\n", encoding="utf-8")

    def table(name, spec, head, rows):
        lines = [r"\begin{tabular}{@{}%s@{}}" % spec, r"\toprule", head + r"\\", r"\midrule"]
        lines += [" & ".join(str(c) for c in row) + r"\\" for row in rows]
        lines += [r"\bottomrule", r"\end{tabular}"]
        (FOLDER / f"table_{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    mean = dict(primary["mean_abs_error"], pumped=pumped["mean_abs_error"]["pumped"])
    table("forecast", "lrr", "Forecast from the second usable year & Mean error & Median error",
          [(label, f"{mean[m]:.1f}", f"{median[m]:.1f}") for m, label in (
              ("hold", "Hold the latest value"), ("own", "Extrapolate the plant's first two usable years"),
              ("source", "Use the rate of the earlier lithium-ion cohort"), ("pumped", "Use the rate of pumped-storage plants"))])
    table("rates", "lrrrrrr",
          "Forecast year & Targets & Source plants & Median rate & Mean rate & Pumped-storage plants & Median rate",
          [(c, sum(r["y2"] == c for r in targets), x["lithium"]["plants"], f"${100 * x['lithium']['median']:.2f}$",
            f"${100 * x['lithium']['mean']:.2f}$", x["pumped"]["plants"], f"${100 * x['pumped']['median']:.2f}$")
           for c, x in sorted(rates.items())])
    table("sensitivity", "lrll", "Analysis & Targets & Earlier cohort less own trend & Earlier cohort less persistence",
          [(label, s["targets"], interval(s["source_less_own"]), interval(s["source_less_hold"])) for label, s in (
              ("As specified", primary), ("Mean rate in place of the median", sens["mean_rate"]),
              ("Energy taken in read from the reported column", sens["reported_consumption"]),
              ("Targets whose use stayed within a factor of two", sens["steady_use"]),
              ("Plants without a step in capacity", sens["no_capacity_step"]))])
    other = res["retirement_reported_consumption"]

    def conc(d):
        return "%.2f (%.2f to %.2f)" % (d["concordance"], d["low"], d["high"])

    table("retirement", "lll", "Score at the index year & As specified & Energy taken in from the reported column",
          [(label, conc(retire[s]), conc(other[s])) for s, label in (
              ("A", "Fall in efficiency since the first usable year"), ("B", "Fall in energy discharged since then"),
              ("C", "Age"))])
    print("written", len(v), "macros and four tables to", FOLDER)


if __name__ == "__main__":
    main()
