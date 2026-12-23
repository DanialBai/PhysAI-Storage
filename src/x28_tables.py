#!/usr/bin/env python3
"""X28 --- the supplementary tables of the first batch on the cluster (E8), written from data/runs/x27_batch.

Reads data/runs/x27_batch/summary.json (x27_batch.py) and nothing else, and writes LaTeX tables to
outputs/tables/e8_*.tex, which writing/supplement.tex reads with \\input. No number in them is typed.

    e8_rates        the worlds of the rate family: slope learned, datasheet slope, units at the floor
    e8_transfers    every real transfer of a slope alone, by target and by the ratio it carries
    e8_forms        the battery with another form of fade, beside the base world
    e8_cold         the cold start in the base world, nine fleet sizes, two hundred fleets of each
    e8_cold_worlds  the same at 30 homes in the seven named worlds
    e8_worlds       a hundred worlds drawn afresh: the criteria, the cold start, the six transfers

Run:  conda run --no-capture-output -n fleet python src/x28_tables.py     (after x27_batch.py)
"""
from __future__ import annotations

import json
import sys

from x26_tables import OUT, ci, num, pct, signed, tabular
from xcommon import BASE_RUNS

NAME = {"battery": "battery", "h2": "hydrogen unit", "h2fast": "hydrogen unit, faster"}
WORLD = {"base": "base", "rot1": "turn 1", "rot2": "turn 2", "fit034": "3.4 c", "fit065": "6.5 c", "kappa2": "rates", "walk2": "walks"}


def write(name, text):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.tex").write_text(text, encoding="utf-8")
    print(f"[x28] wrote {OUT / name}.tex")


def rates(A):
    head = ["fuel cell's loss & slope the & datasheet & datasheet & units at the & cost of not knowing \\\\",
            "(\\% per 1,000 h) & fleet learns & slope & over learned & floor, year 15 & (A\\$ per home per year) \\\\"]
    rows = []
    for n, w in sorted(A["worlds"].items(), key=lambda kv: kv[1]["rate"]):
        fl = w.get("at_the_floor", {})
        rows.append([f"{w['rate']:g}" + (" (base world)" if n == "base" else ""), num(100 * w["slope"]), num(100 * w["datasheet"]),
                     pct(w["datasheet_over_fleet"]), pct(fl.get("15")), f"{num(w['cost']['lost_to_truth'])} {ci(w['cost']['ci95'])}"])
    write("e8_rates", tabular("lrrrrr", head, rows))


def transfers(A):
    def source(r):
        if r["source"] == "h2fast":
            return f"hydrogen unit at {r['rate']:g}"
        return NAME[r["source"]]
    head = ["target & source & ratio of slopes & share removed & gain over the quote alone & probe at that ratio \\\\"]
    rows = []
    groups = (("battery", lambda r: r["target"] == "battery"), ("hydrogen unit (0.5)", lambda r: r["target"] == "h2"),
              ("hydrogen unit at the rate named", lambda r: r["target"] == "h2fast"))
    for k, (label, keep) in enumerate(groups):
        if k:
            rows.append("\\midrule")
        sel = sorted((r for r in A["pairs"] if keep(r)), key=lambda r: r["ratio"])
        for j, r in enumerate(sel):
            tgt = (label if j == 0 else "") if r["target"] != "h2fast" else f"hydrogen unit at {r['rate']:g}"
            rows.append([tgt, source(r), num(r["ratio"]), pct(r["removed"]), f"{signed(r['gain'])} {ci(r['ci95'], sign=True)}", pct(r["probe_at_ratio"])])
    write("e8_transfers", tabular("llrrrr", head, rows))


def forms(B, A):
    base = next(w for n, w in A["worlds"].items() if n == "base")
    cols = (("law_sqrt", "fast, then slow"), ("law_square", "slow, then fast"))
    head = [" & " + " & ".join(c for _, c in cols) + " \\\\"]
    g = lambda name, f: [f(B[n]) if n in B else "--" for n, _ in cols]
    src = lambda t: (lambda d: next(f"{num(r['ratio'])}, {pct(r['removed'])}" for r in d["as_source"] if r["target"] == t))
    rows = [["level the fleet fits (share of the quote)"] + g("", lambda d: pct(d["level"])),
            ["slope the fleet fits (points a year)"] + g("", lambda d: num(100 * d["slope"])),
            ["datasheet slope"] + g("", lambda d: num(100 * d["datasheet"])),
            ["cost of not knowing (A\\$ per home per year)"] + g("", lambda d: f"{num(d['cost']['lost_to_truth'])} {ci(d['cost']['ci95'])}"),
            "\\midrule",
            ["as a source, to the hydrogen unit: ratio, share removed"] + g("", src("h2")),
            ["as a source, to the faster unit: ratio, share removed"] + g("", src("h2fast")),
            "\\midrule",
            ["as a target: slope at 0.5, 1, 1.5, 2 times its own"] + g("", lambda d: ", ".join(pct(d["probe"][k]) for k in ("0.5", "1", "1.5", "2"))),
            ["\\quad at 3 and 4 times"] + g("", lambda d: ", ".join(pct(d["probe"][k]) for k in ("3", "4"))),
            ["\\quad the hydrogen unit's slope, no level"] + g("", lambda d: pct(d["xs_h2"])),
            ["\\quad the same with the target fleet's level"] + g("", lambda d: pct(d["xsf_h2"])),
            ["\\quad the faster unit's slope, no level"] + g("", lambda d: pct(d["xs_h2fast"])),
            "\\midrule",
            ["its own fleet, ladder rule"] + g("", lambda d: pct(d["fleet"])),
            ["its own fleet, straight line"] + g("", lambda d: pct(d["line"])),
            ["\\quad line less ladder rule (A\\$ per home per year)"] + g("", lambda d: f"{signed(d['line_minus_fleet']['gain'])} {ci(d['line_minus_fleet']['ci95'], sign=True)}"),
            ["a home's own record"] + g("", lambda d: pct(d["own"])),
            ["fleet and own"] + g("", lambda d: pct(d["fleet_own"]))]
    write("e8_forms", tabular("lrr", head, rows))


def rng(r):
    return f"{pct(r['p5'])} to {pct(r['p95'])}" if r else "--"


def cold(C):
    d = C["worlds"]["base"]
    last = lambda e: "none" if e["first_window_without_a_gain"] is None else f"year {e['first_window_without_a_gain']}"
    head = ["homes & \\multicolumn{2}{c}{the fleet's own line} & \\multicolumn{2}{c}{borrowed slope} & borrowed $-$ own line & years of record & first window \\\\",
            " & share & across fleets & share & across fleets & (A\\$ per decision-year) & saved & without a gain \\\\"]
    rows = []
    for k in d["sizes"]:
        e = d["by_size"][k]
        r = e.get("replicates")
        g = e["borrowed_minus_line"]
        s = e["years_saved"].get("3", "--")
        rows.append([("about 200" if k == "pool" else k), pct(e["line"]), rng(r["line"]) if r else "--", pct(e["borrowed"]),
                     rng(r["borrowed"]) if r else "--", f"{signed(g['gain'])} {ci(g['ci95'], sign=True)}", str(s), last(e)])
    write("e8_cold", tabular("lrrrrrrr", head, rows))
    head = ["world & own line & borrowed & borrowed $-$ own line & years & first window & \\multicolumn{2}{c}{10 homes, across fleets} & largest fall of the \\\\",
            " & & & (A\\$ per decision-year) & saved & without a gain & own line & borrowed & own line with size \\\\"]
    rows = []
    for n, w in C["worlds"].items():
        e = w["by_size"]["30"]
        g = e["borrowed_minus_line"]
        r = w["by_size"]["10"].get("replicates")
        rows.append([WORLD.get(n, n), pct(e["line"]), pct(e["borrowed"]), f"{signed(g['gain'])} {ci(g['ci95'], sign=True)}", str(e["years_saved"].get("3", "--")),
                     last(e), rng(r["line"]) if r else "--", rng(r["borrowed"]) if r else "--", f"{100 * w['C2']['largest_drop']:.0f} points"])
    write("e8_cold_worlds", tabular("lrrrrrrrr", head, rows))


def worlds(D):
    n = D["n"]
    v = D["D1"]
    three = lambda q: " / ".join(pct(x) for x in q)
    rows = [[f"criteria of Supplementary Table 6, worlds in which each holds (of {n})",
             f"probe {v['probe']}; cold start {v['cold_start']} of {v['cold_start_asked']} asked; datasheet ranking {v['foreseen']}"],
            ["the six transfers: sign as the probe gives it, of those decided", f"{v['pairs_agree']} of {v['pairs_decided']}"],
            "\\midrule"]
    for k, label in (("10", "10 homes"), ("30", "30 homes"), ("100", "100 homes"), ("pool", "about 200 homes")):
        e = D["by_size"][k]
        rows.append([f"first three years, {label}: own line (5th / 50th / 95th percentile of worlds)", " / ".join(pct(e["line"][i]) for i in (0, 2, 4))])
        rows.append(["\\quad borrowed slope", " / ".join(pct(e["borrowed"][i]) for i in (0, 2, 4))])
        rows.append(["\\quad worlds in which the borrowed slope beats the own line, interval above zero", f"{e['gain_interval_above_zero']}"])
    rows.append("\\midrule")
    for key, label in (("h2->battery", "hydrogen unit to battery"), ("battery->h2", "battery to hydrogen unit"), ("battery->h2fast", "battery to faster unit"),
                       ("h2->h2fast", "hydrogen unit to faster unit"), ("h2fast->battery", "faster unit to battery"), ("h2fast->h2", "faster unit to hydrogen unit")):
        rows.append([f"{label}: ratio; share removed (5th / 50th / 95th)", " / ".join(num(x) for x in D["ratios"][key]) + "; " + three(D["removed"][key])])
    rows.append("\\midrule")
    for t in ("battery", "h2", "h2fast"):
        rows.append([f"slope the fleet learns, {NAME[t]} (points a year; 5th / 50th / 95th)", " / ".join(num(100 * x) for x in D["D5"][t]["range"])])
    d4 = D["D4"]
    rows.append("\\midrule")
    rows.append(["about 200 homes alone, first three years: share of the variance across worlds that lies between the three rotations",
                 pct(d4["share_between_rotations"])])
    for k, e in d4["one_at_a_time"].items():
        rows.append([f"\\quad only {k} drawn afresh, {e['n']} worlds: standard deviation; range", f"{100 * e['sd']:.0f} points; {pct(e['lo'])} to {pct(e['hi'])}"])
    write("e8_worlds", tabular("p{0.62\\linewidth}r", [" & \\\\"], rows))


def main():
    S = json.loads((BASE_RUNS / "x27_batch" / "summary.json").read_text(encoding="utf-8"))
    if S.get("A") and S["A"].get("n_new"):
        rates(S["A"])
        transfers(S["A"])
        if S.get("B"):
            forms(S["B"], S["A"])
    if S.get("C"):
        cold(S["C"])
    if S.get("D"):
        worlds(S["D"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
