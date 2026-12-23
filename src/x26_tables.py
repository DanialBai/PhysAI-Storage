#!/usr/bin/env python3
"""X26 --- the supplementary tables, written from the run summaries.

Every number is read from data/runs/**/summary.json; nothing is typed in. Each
table is written as a LaTeX `tabular` to outputs/tables/NAME.tex, which
writing/supplement.tex reads with \\input. Run x25_robustness.py first: the
tables across worlds are read from its summary.

    ladder_law       the complete ladders of the three worlds whose hidden
                     condition is a law of age (monthly view, three folds)
    ladder_views     the same rules seeing more or less: hourly meter, monthly
                     totals, annual totals (battery), the bill only
    ladder_tank      the complete ladder of the hot-water tank
    matrix_monthly   the six transfers in the base world, every borrowed rule
    matrix_metered   the same with an hourly meter
    worlds_slopes    slope learned by each fleet and the datasheet slope, by world
    worlds_cost      cost of not knowing and the target's own rules, by world
    worlds_probe     the probe, by world and target
    worlds_xs        the six transfers by world: borrowed slope, and its ratio
    worlds_xq        the same, checked by the target fleet, beside the target's own line
    worlds_xe        the same as losses of the channels the source exercises
    worlds_cold3     cold start, first three years, by world and fleet size
    worlds_life      cold start, whole life, by world and fleet size
    worlds_criteria  the four criteria fixed beforehand, by world

It also writes data/runs/x26_tables/summary.json: the ranges across worlds that
the manuscript quotes, so that the prose can be checked against a file.

The hydrogen embodiment is constructed. Monthly view and three folds unless a
table says otherwise.

Run:  conda run --no-capture-output -n fleet python src/x26_tables.py
"""
from __future__ import annotations

import json
import sys

from xcommon import BASE_RUNS, OUTPUTS

RUN = "x26_tables"
OUT = OUTPUTS / "tables"
VIEW = "monthly"
TARGETS = ("battery", "h2", "h2fast")
LADDER = {"battery": "x08_views_folds3", "h2": "x18_h2_folds3", "h2fast": "x19_h2_folds3"}
LONG = {"battery": "battery", "h2": "hydrogen unit", "h2fast": "hydrogen unit, faster"}
SHORT = {"battery": "B", "h2": "H", "h2fast": "Hf"}
HEAD = {"base": "base", "rot1": "turn 1", "rot2": "turn 2", "fit034": "3.4 c", "fit065": "6.5 c", "kappa2": "rates", "walk2": "walks"}
LADDER_RULES = (("base", "quote only"), ("own", "own record"), ("own_level", "own record, level only"), ("fleet", "fleet record (ladder rule)"),
                ("fleet_median", "fleet record, median fit$^{\\dagger}$"), ("line", "fleet record, straight line"), ("fleet_own", "fleet and own"),
                ("nom90", "supplied curve, 90\\% left after ten years"), ("nom80", "supplied curve, 80\\%"), ("nom70", "supplied curve, 70\\%"),
                ("nom60", "supplied curve, 60\\%"), ("sensor", "sensor of today's state"), ("sensor_law", "sensor and the law"))
VIEW_RULES = (("base", "quote only"), ("own", "own record"), ("fleet", "fleet record (ladder rule)"), ("fleet_own", "fleet and own"),
              ("sensor_law", "sensor and the law"))
VIEWS = (("metered", "hourly meter"), ("monthly", "monthly totals"), ("annual", "annual totals"), ("billed", "bill only"))
TANK_RULES = (("base", "limit only"), ("own", "own idle nights"), ("fleet", "fleet's idle nights"), ("fleet_own", "fleet and own idle nights"),
              ("own_energy", "own yearly energy of the heater"), ("fleet_energy", "fleet's yearly energy"),
              ("nom1", "supplied ageing, 1\\% a year"), ("nom3", "supplied ageing, 3\\% a year"), ("sensor", "sensor of today's leak"),
              ("sensor_law", "sensor and the law"))
MATRIX_RULES = (("xs", "slope, no level (\\texttt{xs})"), ("xsl", "slope and the source's level (\\texttt{xsl})"),
                ("xso", "slope, level from the home (\\texttt{xso})"), ("xsf", "slope, level from the target fleet (\\texttt{xsf})"),
                ("xp", "slope checked from the second year (\\texttt{xp})"), ("xq", "slope checked once three ages are on record (\\texttt{xq})"),
                ("xm", "the source's fleet model, verbatim (\\texttt{xm})"), ("xc", "channel losses, all three (\\texttt{xc})"),
                ("xcf", "channel losses, level from the target fleet (\\texttt{xcf})"), ("xe", "losses of exercised channels (\\texttt{xe})"),
                ("xef", "exercised channels, level from the target fleet (\\texttt{xef})"))
OWN_RULES = (("fleet", "target's own fleet, ladder rule"), ("line", "target's own fleet, straight line"),
             ("chan", "target's own fleet, channel fit"))
SIZES = (("10", "10"), ("30", "30"), ("100", "100"), ("pool", "about 200"))


def load(run, root=BASE_RUNS):
    return json.loads((root / run / "summary.json").read_text())


def num(x, d=2):
    s = f"{abs(x):.{d}f}"
    return ("$-$" if x < 0 and float(s) != 0 else "") + s


def signed(x, d=2):
    s = f"{abs(x):.{d}f}"
    return ("$-$" if x < 0 and float(s) != 0 else "+") + s


def pct(x):
    if x is None:
        return "--"
    v = round(100 * x)
    return ("$-$" if v < 0 else "") + f"{abs(v):.0f}\\%"


def ci(pair, d=2, sign=False):
    f = signed if sign else num
    return f"[{f(pair[0], d)}, {f(pair[1], d)}]"


def tabular(spec, head, rows):
    L = [f"\\begin{{tabular}}{{@{{}}{spec}@{{}}}}", "\\toprule"] + list(head) + ["\\midrule"]
    for r in rows:
        L.append(r if isinstance(r, str) else " & ".join(r) + " \\\\")
    return "\n".join(L + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def write(name, text):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.tex").write_text(text, encoding="utf-8")
    print(f"[x26] wrote {OUT / name}.tex")


# ------------------------------------------------------------------ the ladders
def ladder_tables(S):
    L = {w: load(run) for w, run in LADDER.items()}
    rows = []
    for rule, label in LADDER_RULES:
        cells = [label]
        for w in TARGETS:
            c = L[w]["closed_loop"][f"{VIEW}_all"]
            base = c["base"]["lost_to_truth"]
            if rule == "line":                                   # scored with the transfer rules (x21), same folds and view
                x = S["targets"][w]["views"][VIEW]["closed_loop"]["line"]
                cells += [f"{num(x['lost_to_truth'])} {ci(x['ci95'])}", pct(x["removed"])]
            else:
                x = c[rule]
                cells += [f"{num(x['lost_to_truth'])} {ci(x['ci95_truth'])}", "--" if rule == "base" else pct(1 - x["lost_to_truth"] / base)]
        rows.append(cells)
        if rule == "base":
            rows.append("\\midrule")
    net = ["net value with full information"] + [x for w in TARGETS for x in (num(L[w]["closed_loop"][f"{VIEW}_all"]["oracle_net"], 0), "")]
    rows += ["\\midrule", net]
    head = [" & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{LONG[w]}}}" for w in TARGETS) + " \\\\",
            "rule & " + " & ".join("lost & removed" for _ in TARGETS) + " \\\\"]
    write("ladder_law", tabular("lrrrrrr", head, rows))

    rows = []
    for w in TARGETS:
        rows.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{LONG[w]}}}}} \\\\")
        for rule, label in VIEW_RULES:
            cells = ["\\quad " + label]
            for view, _ in VIEWS:
                c = L[w]["closed_loop"].get(f"{view}_all")
                if c is None:
                    cells.append("--")
                    continue
                base, x = c["base"]["lost_to_truth"], c[rule]["lost_to_truth"]
                cells.append(num(x) if rule == "base" else f"{num(x)} ({pct(1 - x / base)})")
            rows.append(cells)
        if w != TARGETS[-1]:
            rows.append("\\midrule")
    head = ["rule & " + " & ".join(label for _, label in VIEWS) + " \\\\"]
    write("ladder_views", tabular("lrrrr", head, rows))

    T = load("x15_tank_same_folds3")
    c = T["closed_loop"]["all"]
    base = c["base"]["above_truth"]
    rows = []
    for rule, label in TANK_RULES:
        x = c[rule]
        rows.append([label, f"{num(x['above_truth'])} {ci(x['ci95_truth'])}", "--" if rule == "base" else pct(1 - x["above_truth"] / base),
                     num(x["restorations"])])
        if rule == "base":
            rows.append("\\midrule")
    head = ["rule & cost above the reference rule & removed & restorations per home \\\\"]
    write("ladder_tank", tabular("lrrr", head, rows))
    return dict(cost={w: dict(value=L[w]["closed_loop"][f"{VIEW}_all"]["base"]["lost_to_truth"],
                              ci95=L[w]["closed_loop"][f"{VIEW}_all"]["base"]["ci95_truth"],
                              share_of_net=L[w]["closed_loop"][f"{VIEW}_all"]["base"]["lost_to_truth"] / L[w]["closed_loop"][f"{VIEW}_all"]["oracle_net"])
                          for w in TARGETS},
                tank=dict(value=base, ci95=c["base"]["ci95_truth"], share_of_cost=base / c["truth_cost"] if "truth_cost" in c else None),
                billed_over_base={w: {r: L[w]["closed_loop"]["billed_all"][r]["lost_to_truth"] / L[w]["closed_loop"]["billed_all"]["base"]["lost_to_truth"]
                                      for r in ("own", "fleet", "fleet_own")} for w in TARGETS})


# ------------------------------------------------------------------ the six transfers in the base world
def matrix_tables(S):
    for view in S["across"]:
        M = S["across"][view]["matrix"]
        name = lambda r: f"{SHORT[r['source']]}$\\to${SHORT[r['target']]}"
        rows = [["ratio of the borrowed slope to the target's own"] + [num(r["scalar_ratio"]) for r in M], "\\midrule"]
        for rule, label in MATRIX_RULES:
            rows.append([label] + [pct(r[rule]) for r in M])
        rows.append("\\midrule")
        for rule, label in OWN_RULES:
            rows.append([label] + [pct(r[rule]) for r in M])
        rows += ["\\midrule", ["cost of not knowing (\\aud\\ per home per year)"] + [num(r["base_loss"]) for r in M],
                 ["paired gain of \\texttt{xs} over the quote alone"] + [signed(r["xs_minus_base"]["gain"]) for r in M],
                 ["\\quad 95\\% interval"] + [ci(r["xs_minus_base"]["ci95"], sign=True) for r in M]]
        head = ["source$\\to$target & " + " & ".join(name(r) for r in M) + " \\\\"]
        write(f"matrix_{view}", tabular("l" + "r" * len(M), head, rows))


# ------------------------------------------------------------------ across worlds
def world_tables(R):
    W = R["worlds"]
    names = list(W)
    cols = "l" + "r" * len(names)
    over = " & ".join(HEAD[n] for n in names) + " \\\\"

    rows = [[HEAD[n]] + [f"{num(100 * W[n]['slopes'][t])} ({num(100 * W[n]['datasheet'][t])})" for t in TARGETS] for n in names]
    write("worlds_slopes", tabular("lrrr", ["world & " + " & ".join(LONG[t] for t in TARGETS) + " \\\\"], rows))

    rows = []
    for t in TARGETS:
        rows.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{LONG[t]}}}}} \\\\")
        for n in names:
            c = W[n]["cost"][t]
            rows.append(["\\quad " + HEAD[n], f"{num(c['value'])} {ci(c['ci95'])}", pct(c["fleet"]), pct(c["line"]), pct(c["own"])])
        if t != TARGETS[-1]:
            rows.append("\\midrule")
    head = ["world & cost of not knowing & fleet, ladder rule & fleet, straight line & own record \\\\"]
    write("worlds_cost", tabular("lrrrr", head, rows))

    rhos = list(W["base"]["probe"]["battery"]["measured"])
    rows = []
    for t in TARGETS:
        rows.append(f"\\multicolumn{{{len(rhos) + 1}}}{{@{{}}l}}{{\\emph{{{LONG[t]}}}}} \\\\")
        for n in names:
            rows.append(["\\quad " + HEAD[n]] + [pct(v) for v in W[n]["probe"][t]["measured"].values()])
        if t != TARGETS[-1]:
            rows.append("\\midrule")
    write("worlds_probe", tabular("l" + "r" * len(rhos), ["multiple of the target's own slope & " + " & ".join(rhos) + " \\\\"], rows))

    pair = lambda p: f"{SHORT[p['source']]}$\\to${SHORT[p['target']]}"
    P = {n: W[n]["pairs"] for n in names}
    k6 = range(len(P["base"]))
    write("worlds_xs", tabular(cols, ["source$\\to$target & " + over],
                               [[pair(P["base"][k])] + [f"{pct(P[n][k]['removed'])} ({num(P[n][k]['ratio'])})" for n in names] for k in k6]))
    write("worlds_xq", tabular(cols, ["source$\\to$target & " + over],
                               [[pair(P["base"][k])] + [f"{pct(P[n][k]['removed_checked'])} / {pct(W[n]['cost'][P[n][k]['target']]['line'])}"
                                                        for n in names] for k in k6]))
    write("worlds_xe", tabular(cols, ["source$\\to$target & " + over],
                               [[pair(P["base"][k])] + [pct(P[n][k]["removed_exercised"]) for n in names] for k in k6]))

    rows = []
    for n in names:
        for size, label in SIZES:
            a = W[n]["cold"][size]["first_three_years"]
            g = a["borrowed_minus_line"]
            rows.append([HEAD[n] if size == SIZES[0][0] else "", label, f"{num(a['cost'])} {ci(a['cost_ci95'])}", pct(a["fleet"]), pct(a["line"]),
                         pct(a["borrowed"]), f"{signed(g['gain'])} {ci(g['ci95'], sign=True)}"])
        if n != names[-1]:
            rows.append("\\midrule")
    head = ["world & homes & cost of not knowing & ladder rule & own line & borrowed slope & borrowed $-$ own line \\\\"]
    write("worlds_cold3", tabular("llrrrrr", head, rows))

    rows = []
    for n in names:
        ratio = {(p["source"], p["target"]): p["ratio"] for p in W[n]["pairs"]}
        for size, label in SIZES:
            b = W[n]["cold"][size]["whole_life"]
            g = b["borrowed_minus_line"]
            first = size == SIZES[0][0]
            rows.append([HEAD[n] if first else "", label, pct(b["line"]), pct(b["borrowed"]), pct(b["checked"]),
                         f"{signed(g['gain'])} {ci(g['ci95'], sign=True)}", pct(b["too_steep"]), pct(b["too_steep_checked"]),
                         (num(ratio[("battery", "h2")]) + " / " + num(ratio[("h2fast", "h2")])) if first else ""])
        if n != names[-1]:
            rows.append("\\midrule")
    head = [" & & & \\multicolumn{3}{c}{slope from the battery} & \\multicolumn{2}{c}{slope from the faster unit} & \\\\",
            "world & homes & own line & borrowed & checked & borrowed $-$ own line & borrowed & checked & ratios \\\\"]
    write("worlds_life", tabular("llrrrrrrr", head, rows))

    word = lambda ok: "holds" if ok else "\\textbf{fails}"
    rows = []
    for n in names:
        c = W[n]["criteria"]
        cold = word(c["cold_start"]) if c["cold_start_asked"] else f"not asked ({'holds' if c['cold_start'] else 'fails'})"
        rows.append([HEAD[n], word(c["probe"]), f"{word(c['pairs'])} ({c['pairs_decided']}/6)", f"{cold}, ratio {num(c['cold_start_ratio'])}",
                     f"{word(c['foreseen'])}, {num(W[n]['foreseen']['rank_corr'])}"])
    head = ["world & probe & six transfers & cold start (30 homes, three years) & foreseen from datasheets \\\\"]
    write("worlds_criteria", tabular("lllll", head, rows))

    # ---- what the manuscript quotes across worlds
    rng = lambda v: [min(v), max(v)]
    first = lambda n, size: W[n]["cold"][size]["first_three_years"]
    life = lambda n, size: W[n]["cold"][size]["whole_life"]
    gap = [(100 * (p["removed_checked"] - W[n]["cost"][p["target"]]["line"]), n, p["source"], p["target"]) for n in names for p in W[n]["pairs"]]
    bh = {n: next(p for p in W[n]["pairs"] if (p["source"], p["target"]) == ("battery", "h2")) for n in names}
    return dict(
        worlds=names, transfers=len(gap),
        signs_agree=int(sum(bool(p["agrees"]) for n in names for p in W[n]["pairs"])),
        signs_decided=int(sum(p["agrees"] is not None for n in names for p in W[n]["pairs"])),
        first_three_years={size: dict(own_line=rng([first(n, size)["line"] for n in names]),
                                      borrowed=rng([first(n, size)["borrowed"] for n in names]),
                                      gain=rng([first(n, size)["borrowed_minus_line"]["gain"] for n in names]),
                                      gain_lower_bound_min=min(first(n, size)["borrowed_minus_line"]["ci95"][0] for n in names),
                                      by_world={n: dict(own_line=first(n, size)["line"], borrowed=first(n, size)["borrowed"],
                                                        gain=first(n, size)["borrowed_minus_line"]) for n in names})
                           for size, _ in SIZES},
        whole_life_pool={n: dict(ratio=bh[n]["ratio"], own_line=life(n, "pool")["line"], borrowed=life(n, "pool")["borrowed"],
                                 checked=life(n, "pool")["checked"], borrowed_minus_line=life(n, "pool")["borrowed_minus_line"]) for n in names},
        too_steep={n: dict(ratio=next(p["ratio"] for p in W[n]["pairs"] if (p["source"], p["target"]) == ("h2fast", "h2")),
                           unchecked_pool=life(n, "pool")["too_steep"], checked={s: life(n, s)["too_steep_checked"] for s, _ in SIZES},
                           own_line={s: life(n, s)["line"] for s, _ in SIZES},
                           checked_minus_line_10=life(n, "10")["too_steep_checked_minus_line"]) for n in names},
        checked_minus_own_line_points=dict(lowest=min(gap)[0], where=list(min(gap)[1:]), highest=max(gap)[0], where_highest=list(max(gap)[1:]),
                                           on_h2=rng([g[0] for g in gap if g[3] == "h2"])),
        foreseen_rank={n: W[n]["foreseen"]["rank_corr"] for n in names},
        battery_to_h2=dict(slope=rng([bh[n]["removed"] for n in names]), exercised=rng([bh[n]["removed_exercised"] for n in names]),
                           ratio=rng([bh[n]["ratio"] for n in names]), by_world={n: [bh[n]["ratio"], bh[n]["removed"], bh[n]["removed_exercised"]] for n in names}),
        slopes={t: dict(learned=rng([W[n]["slopes"][t] for n in names]), by_world={n: [W[n]["slopes"][t], W[n]["datasheet"][t]] for n in names})
                for t in TARGETS},
        own_record_h2=rng([W[n]["cost"]["h2"]["own"] for n in names]),
        criteria={n: W[n]["criteria"] for n in names})


def view_numbers():
    """What the manuscript quotes about the record the operator holds: the battery's rules under each view, what a
    rule told the true condition still loses to the full-information optimum, and what a settlement shows by age."""
    S = load(LADDER["battery"])
    out = {}
    for view, _ in VIEWS:
        c = S["closed_loop"][f"{view}_all"]
        base = c["base"]["lost_to_truth"]
        by = S["learning"][view]["shortfall_share_by_age"]
        learners = ("own", "fleet", "fleet_own")
        out[view] = dict(
            cost=base, removed={r: 1 - c[r]["lost_to_truth"] / base for r in learners + ("sensor", "sensor_law")},
            learners_lose_times_the_quote=[min(c[r]["lost_to_truth"] / base for r in learners), max(c[r]["lost_to_truth"] / base for r in learners)],
            reference_rule_lost_to_the_optimum=c["truth"]["lost_to_oracle"],
            settlement_by_age={a: dict(n=by[a]["n"], median=by[a]["median"], p10=by[a]["p10"], p90=by[a]["p90"], spread=by[a]["p90"] - by[a]["p10"])
                               for a in ("0", "1", "5", "8", "12") if a in by})
    return out


def main():
    S = load("x21_transfer")
    R = load("x25_robustness")
    out = dict(run=RUN, view=VIEW, ladders=ladder_tables(S), views=view_numbers())
    matrix_tables(S)
    out["across_worlds"] = world_tables(R)
    d = BASE_RUNS / RUN
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.json").write_text(json.dumps(out, indent=2))
    print(f"[x26] {len(out['across_worlds']['worlds'])} worlds; summary written to {d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
