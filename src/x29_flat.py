#!/usr/bin/env python3
"""X29 (E9) --- the world with a single-rate tariff, set beside the base world and held against what was written down.

The world `flat` (analysis/WORLD_SPEC.md section 13) replaces the seasonal
time-of-use offer by the single-rate offer of the same price sheet and is
built in full, so every rule and every view is scored in it
(hpc/flat.sbatch, runs under data/runs/variants/flat/). This script reads run
summaries only, of that world and of the base world, and scores nothing.

  truth      what the labels say before any rule is scored: the asset's share
             of the bill, what the controller leaves unearned, at which prices
             the full-information optimum keeps the first asset
  A1 to A5   the four criteria of section 11.5, as x25_robustness.py applies
             them to an E7 world, and the ratio of the slopes
  B1, B2     the level of the shortfall, and what carrying the source's level does
  C1 to C6   the ladders of the three law-type worlds and of the tank
  D1, D2     what the record must contain (battery, four views)

The criteria and the expectations are those of section 13.3, written before
the world was scored; nothing may be added to them here. A paired interval is
read where a summary holds one. For "the fleet's straight line against a
home's own record" (C2) no summary holds the pair: the two shares are set
side by side and the paired difference of the ladder's fleet rule over the
own record is given beside them.

Writes data/runs/x29_flat/summary.json and report.txt and, once the world is
fully scored, outputs/tables/e9_ladders.tex, e9_views.tex and e9_transfers.tex
(Supplementary Tables 28 to 30; "two rates" is the base world).
Run:  conda run --no-capture-output -n fleet python src/x29_flat.py
"""
from __future__ import annotations

import json
import sys

from x25_robustness import digest
from xcommon import BASE_RUNS, E9_VARIANTS

RUN = "x29_flat"
NAME = "flat"
assert NAME in E9_VARIANTS
VIEW = "monthly"
TARGETS = ("battery", "h2", "h2fast")
LADDER = {"battery": "x08_views_folds3", "h2": "x18_h2_folds3", "h2fast": "x19_h2_folds3"}
LABELS = {"battery": "x05_battery", "h2": "x17_h2", "h2fast": "x19_h2"}
VIEWS = ("metered", "monthly", "annual", "billed")
LEARNERS = ("own", "fleet", "fleet_own")
RULES = ("own", "own_level", "fleet", "fleet_own", "nom90", "nom80", "nom70", "nom60", "sensor", "sensor_law")
TANK = "x15_tank_same_folds3"
TANK_RULES = ("own", "fleet", "fleet_own", "own_energy", "fleet_energy", "nom1", "nom3", "sensor", "sensor_law")
ROOT = {"base": BASE_RUNS, NAME: BASE_RUNS / "variants" / NAME}


def load(world, run):
    p = ROOT[world] / run / "summary.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def clear(ci):
    """Does a 95% interval exclude zero?"""
    return bool(ci[0] > 0 or ci[1] < 0)


def ladder(world, X):
    """The ladder of each law-type world: the cost of not knowing, what each rule removes, and the pairs a summary holds."""
    out = {}
    for t in TARGETS:
        S = load(world, LADDER[t])
        if S is None:
            continue
        c = S["closed_loop"][f"{VIEW}_all"]
        base = c["base"]["lost_to_truth"]
        told = clear(c["base"]["ci95_truth"])
        line = X["targets"][t]["views"][VIEW]["closed_loop"]["line"] if X else None
        con = S["contrasts"][VIEW]
        out[t] = dict(
            cost=base, cost_ci95=c["base"]["ci95_truth"], cost_can_be_told_from_zero=told, net_value_with_full_information=c["oracle_net"],
            cost_share_of_net=base / c["oracle_net"],
            removed={r: 1 - c[r]["lost_to_truth"] / base for r in RULES if r in c}, lost={r: c[r]["lost_to_truth"] for r in ("base",) + RULES if r in c},
            line=None if line is None else dict(removed=line["removed"], lost=line["lost_to_truth"], ci95=line["ci95"]),
            fleet_minus_own=con.get("fleet_minus_own"), fleet_own_minus_own=con.get("fleet_own_minus_own"),
            fleet_own_minus_fleet=con.get("fleet_own_minus_fleet"), sensor_minus_base=con.get("sensor_minus_base"),
            sensor_law_minus_base=con.get("sensor_law_minus_base"), own_minus_base=con.get("own_minus_base"),
            optimum_keeps_first_asset={str(p): S["one_step"][f"{VIEW}_{p}"]["oracle_keep"] for p in S["prices"]})
    return out


def views(world):
    """The battery's rules under the four records."""
    S = load(world, LADDER["battery"])
    if S is None:
        return None
    out = {}
    for v in VIEWS:
        c = S["closed_loop"].get(f"{v}_all")
        if c is None:
            continue
        base = c["base"]["lost_to_truth"]
        out[v] = dict(cost=base, cost_ci95=c["base"]["ci95_truth"], removed={r: 1 - c[r]["lost_to_truth"] / base for r in LEARNERS + ("sensor_law",)},
                      learners_lose_times_the_quote={r: c[r]["lost_to_truth"] / base for r in LEARNERS},
                      fleet_minus_base=S["contrasts"][v].get("fleet_minus_base"),
                      reference_rule_lost_to_the_optimum=c["truth"]["lost_to_oracle"])
    return out


def tank(world):
    S = load(world, TANK)
    if S is None:
        return None
    c = S["closed_loop"]["all"]
    base = c["base"]["above_truth"]
    return dict(cost=base, cost_ci95=c["base"]["ci95_truth"], cost_can_be_told_from_zero=clear(c["base"]["ci95_truth"]),
                removed={r: 1 - c[r]["above_truth"] / base for r in TANK_RULES if r in c},
                own_minus_base=S["contrasts"].get("own_minus_base"), fleet_minus_base=S["contrasts"].get("fleet_minus_base"),
                homes_with_idle_nights=S.get("scored_homes_with_idle_nights"))


def truth(world):
    """What the labels alone say; no rule is involved."""
    out = {}
    B, C, H, H1 = load(world, "x05_battery"), load(world, "x07_causal"), load(world, "x17_h2"), load(world, "x19_h2")
    if B:
        out["battery"] = dict(as_new_saving_by_size=B.get("as_new_saving_by_size"), cycles_per_year_by_size=B.get("cycles_per_year_by_size"),
                              failed_solves=B.get("failed_solves"))
    if C:
        out["battery_controller"] = dict(beats_optimum=C.get("beats_optimum"), share_of_quote_not_earned_as_new=C.get("share_of_quote_not_earned_as_new"),
                                         holding_costs_money=C.get("holding_costs_money"))
    if H:
        out["h2"] = dict(as_new_saving_by_size=H.get("as_new_saving_by_size"), controller=H.get("controller"), clock=H.get("clock"), checks=H.get("checks"),
                         failed_solves=H.get("failed_solves"), f_grid=H.get("f_grid"),
                         optimum_keeps_first_asset={p: v["optimum_keeps_first_asset"] for p, v in H["decision_profile"]["by_price"].items()},
                         buys_per_home={p: v["buys_per_home"] for p, v in H["decision_profile"]["by_price"].items()},
                         first_size=H["decision_profile"]["first_size"])
        if "decision_profile_battery_world" in H:
            D = H["decision_profile_battery_world"]
            out["battery_decisions"] = dict(optimum_keeps_first_asset={p: v["optimum_keeps_first_asset"] for p, v in D["by_price"].items()},
                                            buys_per_home={p: v["buys_per_home"] for p, v in D["by_price"].items()}, first_size=D["first_size"])
    if H1:
        out["h2fast"] = dict(checks=H1.get("checks"), truth=H1.get("truth"))
    return out


def transfer(world):
    X = load(world, "x21_transfer")
    if X is None:
        return None, None
    D = digest(X)
    A = X["across"][VIEW]
    D["levels"] = {t: X["targets"][t]["knowledge"][VIEW]["fleets"][t]["g"] for t in TARGETS}
    D["agrees_with_ladder"] = X.get("agrees_with_ladder")
    D["level_carried"] = []
    for row in A["matrix"]:
        s, t = row["source"], row["target"]
        c = X["targets"][t]["views"][VIEW]["contrasts"].get(f"xs@{s}_minus_xsl@{s}")
        D["level_carried"].append(dict(source=s, target=t, xs=row["xs"], xsl=row["xsl"], xsf=row["xsf"], xs_minus_xsl=c))
    D["foreseen_pairs"] = [dict(source=p["source"], target=p["target"], ratio_foreseen=p["ratio_foreseen"], ratio_learned=p["ratio_learned"],
                                removed_foreseen=p["removed_foreseen"], removed_measured=p["removed_measured"]) for p in A["foreseen"]["pairs"]]
    Xc = load(world, "x21_transfer_concurrent")
    if Xc:
        D["concurrent"] = [dict(source=r["source"], target=r["target"], ratio=r["scalar_ratio"], xs=r["xs"]) for r in Xc["across"][VIEW]["matrix"]]
    return D, X


def criteria(W):
    """Section 13.3, on the world `flat`; the base world is used only where a criterion compares with it."""
    F, B = W[NAME], W["base"]
    T, L, V, K = F["transfer"], F["ladder"], F["views"], F["tank"]
    out = {}
    c = T["criteria"]
    out["A1"] = dict(holds=bool(c["probe"]), probe={t: T["probe"][t]["measured"] for t in TARGETS})
    out["A2"] = dict(holds=bool(c["pairs"]), decided=c["pairs_decided"],
                     pairs=[dict(source=p["source"], target=p["target"], ratio=p["ratio"], removed=p["removed"], sign=p["sign"],
                                 probe_at_ratio=p["probe_at_ratio"], agrees=p["agrees"]) for p in T["pairs"]])
    d = T["cold"]["30"]["first_three_years"]
    out["A3"] = dict(asked=c["cold_start_asked"], holds=bool(c["cold_start"]), ratio=c["cold_start_ratio"], own_line=d["line"], borrowed=d["borrowed"],
                     borrowed_minus_line=d["borrowed_minus_line"], cost=d["cost"], cost_ci95=d["cost_ci95"])
    over = {t: T["datasheet"][t] / T["slopes"][t] - 1 for t in TARGETS}
    out["A4"] = dict(holds=bool(c["foreseen"]), rank_corr=T["foreseen"]["rank_corr"], datasheet_over_learned=over,
                     expected_slow_unit_within_a_tenth=bool(abs(over["h2"]) <= 0.10), expected_fast_unit_overstated=bool(over["h2fast"] > 0))
    ratio = T["slopes"]["h2"] / T["slopes"]["battery"]
    ratio_base = B["transfer"]["slopes"]["h2"] / B["transfer"]["slopes"]["battery"]
    out["A5"] = dict(slopes=T["slopes"], slopes_base=B["transfer"]["slopes"], h2_over_battery=ratio, h2_over_battery_base=ratio_base,
                     expected_between_1_1_and_1_7=bool(1.1 <= ratio <= 1.7), expected_above_the_base_world=bool(ratio > ratio_base))
    out["B1"] = dict(levels=T["levels"], levels_base=B["transfer"]["levels"], expected_all_below_two_per_cent=bool(all(abs(v) < 0.02 for v in T["levels"].values())))
    pairs = []
    for f, b in zip(T["level_carried"], B["transfer"]["level_carried"]):
        assert (f["source"], f["target"]) == (b["source"], b["target"])
        gf, gb = f["xs_minus_xsl"]["gain"], b["xs_minus_xsl"]["gain"]
        pairs.append(dict(source=f["source"], target=f["target"], flat=f["xs_minus_xsl"], base=b["xs_minus_xsl"], less_than_half=bool(abs(gf) < 0.5 * abs(gb))))
    out["B2"] = dict(holds=bool(all(p["less_than_half"] for p in pairs)), pairs=pairs)
    r = L["battery"]["removed"]
    best = max(LEARNERS + ("own_level",), key=lambda k: r[k])
    out["C1"] = dict(holds=bool(r["own"] > 0.5 and best == "fleet_own"), own=r["own"], fleet=r["fleet"], fleet_own=r["fleet_own"],
                     line=L["battery"]["line"]["removed"], best_learning_rule_of_the_ladder=best, fleet_own_minus_own=L["battery"]["fleet_own_minus_own"],
                     fleet_own_minus_fleet=L["battery"]["fleet_own_minus_fleet"], cost_can_be_told_from_zero=L["battery"]["cost_can_be_told_from_zero"])
    h = L["h2"]
    out["C2"] = dict(point_estimate_holds=bool(h["line"]["removed"] > h["removed"]["own"]), line=h["line"]["removed"], own=h["removed"]["own"],
                     fleet=h["removed"]["fleet"], paired_interval="not in any summary for the straight line; the ladder's fleet rule is given instead",
                     fleet_minus_own=h["fleet_minus_own"], fleet_rule_clear_of_zero=bool(h["fleet_minus_own"]["ci95"][0] > 0),
                     cost_can_be_told_from_zero=h["cost_can_be_told_from_zero"])
    out["C3"] = dict(holds=bool(L["h2fast"]["removed"]["own"] > 0.5), own=L["h2fast"]["removed"]["own"],
                     cost_can_be_told_from_zero=L["h2fast"]["cost_can_be_told_from_zero"])
    out["C4"] = dict(holds=bool(L["h2"]["removed"]["sensor"] < 0 and L["h2fast"]["removed"]["sensor"] < 0 and all(L[t]["removed"]["sensor_law"] > 0 for t in TARGETS)),
                     sensor={t: L[t]["removed"]["sensor"] for t in TARGETS}, sensor_law={t: L[t]["removed"]["sensor_law"] for t in TARGETS},
                     sensor_minus_base={t: L[t]["sensor_minus_base"] for t in TARGETS})
    if K:
        k = K["removed"]
        out["C5"] = dict(holds=bool(k["fleet"] < 0.10 and k["sensor"] > 0.90 and k["own"] > 0), fleet=k["fleet"], sensor=k["sensor"], own=k["own"],
                         own_minus_base=K["own_minus_base"], cost=K["cost"], cost_ci95=K["cost_ci95"])
    out["C6"] = dict(cost={t: L[t]["cost"] for t in TARGETS}, cost_base={t: B["ladder"][t]["cost"] for t in TARGETS},
                     cost_ci95={t: L[t]["cost_ci95"] for t in TARGETS},
                     expected_battery_below_the_base_world=bool(L["battery"]["cost"] < B["ladder"]["battery"]["cost"]))
    seen = [v for v in ("metered", "monthly", "annual") if v in V]
    out["D1"] = dict(holds=bool(all(V[v]["removed"]["fleet"] > 0.5 for v in seen)), fleet={v: V[v]["removed"]["fleet"] for v in seen},
                     own={v: V[v]["removed"]["own"] for v in seen}, fleet_own={v: V[v]["removed"]["fleet_own"] for v in seen})
    out["D2"] = dict(holds=bool(all(x > 1 for x in V["billed"]["learners_lose_times_the_quote"].values())),
                     learners_lose_times_the_quote=V["billed"]["learners_lose_times_the_quote"], cost=V["billed"]["cost"], cost_ci95=V["billed"]["cost_ci95"])
    return out


def report(out):
    L = []
    P = L.append
    pc = lambda x: "   n/a" if x is None else f"{100 * x:+6.0f}%"
    g = lambda c: "n/a" if c is None else f"{c.get('gain', c.get('saves')):+.2f} [{c['ci95'][0]:+.2f},{c['ci95'][1]:+.2f}]"
    W = out["worlds"]
    P("E9: the world with a single-rate tariff beside the base world (monthly view, three folds, closed loop, whole life unless said)")
    P("\nbefore any rule: what the labels say")
    for n, w in W.items():
        t = w["truth"]
        P(f"   {n}")
        if "battery" in t:
            P(f"      battery, as-new saving by size {t['battery']['as_new_saving_by_size']}")
            P(f"      battery, cycles a year by size {t['battery']['cycles_per_year_by_size']}")
        if "battery_controller" in t:
            P(f"      battery controller: {json.dumps(t['battery_controller'])[:300]}")
        if "battery_decisions" in t:
            P(f"      battery, the optimum keeps the first pack, by price: {({p: round(v, 3) for p, v in t['battery_decisions']['optimum_keeps_first_asset'].items()})}")
        if "h2" in t:
            P(f"      hydrogen, as-new saving by size {t['h2']['as_new_saving_by_size']}")
            P(f"      hydrogen, the optimum keeps the first unit, by price: {({p: round(v, 3) for p, v in t['h2']['optimum_keeps_first_asset'].items()})}")
            P(f"      hydrogen controller: {json.dumps(t['h2']['controller'])[:300]}")
    P("\nthe ladders: cost of not knowing (A$ per home per year) and the share each rule removes")
    for t in TARGETS:
        P(f"   {t}")
        for n, w in W.items():
            l = w["ladder"].get(t)
            if not l:
                continue
            P(f"      {n:>5}: cost {l['cost']:.2f} [{l['cost_ci95'][0]:.2f},{l['cost_ci95'][1]:.2f}] ({100 * l['cost_share_of_net']:.1f}% of net value {l['net_value_with_full_information']:.0f})"
              f"   line {pc(l['line']['removed']) if l['line'] else 'n/a'}" + "".join(f"   {r} {pc(l['removed'][r])}" for r in RULES if r in l["removed"]))
            P(f"             fleet - own {g(l['fleet_minus_own'])}; fleet+own - own {g(l['fleet_own_minus_own'])}; fleet+own - fleet {g(l['fleet_own_minus_fleet'])};"
              f" the optimum keeps the first asset, by price: {({p: round(v, 3) for p, v in l['optimum_keeps_first_asset'].items()})}")
    P("\nthe battery under four records: cost, and share removed by own, fleet, fleet and own, sensor and the law")
    for n, w in W.items():
        for v, x in (w["views"] or {}).items():
            P(f"   {n:>5} {v:>8}: cost {x['cost']:.2f} [{x['cost_ci95'][0]:.2f},{x['cost_ci95'][1]:.2f}]" + "".join(f"   {r} {pc(x['removed'][r])}" for r in x["removed"])
              + f"   reference rule short of the optimum {x['reference_rule_lost_to_the_optimum']:.2f}")
    P("\nthe tank (world 3.1, restored at its own size)")
    for n, w in W.items():
        k = w["tank"]
        if k:
            P(f"   {n:>5}: cost {k['cost']:.2f} [{k['cost_ci95'][0]:.2f},{k['cost_ci95'][1]:.2f}]" + "".join(f"   {r} {pc(v)}" for r, v in k["removed"].items()))
    P("\ntransfers: slopes learned (datasheet), levels, the probe, the six pairs")
    for n, w in W.items():
        T = w["transfer"]
        if not T:
            continue
        P(f"   {n}: slopes " + "  ".join(f"{t} {100 * T['slopes'][t]:.2f} ({100 * T['datasheet'][t]:.2f})" for t in TARGETS)
          + "   levels " + "  ".join(f"{t} {100 * T['levels'][t]:.1f}%" for t in TARGETS) + f"   agrees with the ladder: {T['agrees_with_ladder']}")
        for t in TARGETS:
            P(f"      probe on {t:>7}: " + "  ".join(f"{k}:{pc(v)}" for k, v in T["probe"][t]["measured"].items()))
        for p, lv in zip(T["pairs"], T["level_carried"]):
            P(f"      {p['source'] + ' -> ' + p['target']:>20}  ratio {p['ratio']:5.2f}  xs {pc(p['removed'])}  xsl {pc(lv['xsl'])}  xsf {pc(lv['xsf'])}  checked {pc(p['removed_checked'])}"
              f"  channels {pc(p['removed_exercised'])}  gain {g(p['gain'])}  probe {pc(p['probe_at_ratio'])}  "
              + ("agrees" if p["agrees"] else "undecided" if p["agrees"] is None else "DISAGREES") + f"   xs - xsl {g(lv['xs_minus_xsl'])}")
        for size, d in T["cold"].items():
            a, b = d["first_three_years"], d["whole_life"]
            P(f"      cold start {size:>4}: first three years cost {a['cost']:.2f} [{a['cost_ci95'][0]:.2f},{a['cost_ci95'][1]:.2f}]  own fleet {pc(a['fleet'])}  own line {pc(a['line'])}"
              f"  borrowed {pc(a['borrowed'])}  borrowed - line {g(a['borrowed_minus_line'])}   whole life: line {pc(b['line'])}  borrowed {pc(b['borrowed'])}"
              f"  too steep {pc(b['too_steep'])}  checked {pc(b['too_steep_checked'])}")
        P(f"      foreseen from datasheets: rank correlation {T['foreseen']['rank_corr']:.2f}; " + "; ".join(
            f"{p['source']}->{p['target']} foreseen {p['ratio_foreseen']:.2f} learned {p['ratio_learned']:.2f}" for p in T["foreseen_pairs"]))
    C = out["criteria"]
    if C:
        P("\nwhat was written down beforehand (WORLD_SPEC.md 13.3), on the world `flat`")
        word = lambda ok: "holds" if ok else "FAILS"
        for k, v in C.items():
            if "holds" in v:
                head = word(v["holds"]) + ("" if v.get("asked", True) else " (not asked: the ratio is outside 0.5 to 1.5)")
            elif "point_estimate_holds" in v:
                head = word(v["point_estimate_holds"]) + " by the point estimates"
            else:
                head = "no criterion; expectations: " + ", ".join(f"{a[9:]} {'as expected' if b else 'NOT as expected'}" for a, b in v.items() if a.startswith("expected_"))
            extra = ", ".join(f"{a[9:]} {'as expected' if b else 'NOT as expected'}" for a, b in v.items() if a.startswith("expected_")) if "holds" in v else ""
            P(f"   {k}: {head}" + (f"; {extra}" if extra else ""))
    return "\n".join(L)


def tables(out):
    """Supplementary tables of the note on the single-rate tariff, to outputs/tables/e9_*.tex. No number is typed."""
    from x26_tables import ci, num, pct, signed, tabular
    from xcommon import OUTPUTS

    W = out["worlds"]
    B, F = W["base"], W[NAME]
    d = OUTPUTS / "tables"
    d.mkdir(parents=True, exist_ok=True)

    def write(name, text):
        (d / f"{name}.tex").write_text(text, encoding="utf-8")
        print(f"[x29] wrote {d / name}.tex")

    both = lambda f: [f(B), f(F)]
    # ---- the four ladders, the base world beside the single-rate world
    rows = [["cost of not knowing (\\aud\\ per home per year)"]
            + [x for t in TARGETS for x in both(lambda w: num(w["ladder"][t]["cost"]))] + both(lambda w: num(w["tank"]["cost"])), "\\midrule"]
    for rule, label, tank_rule in (("own", "own record", "own"), ("fleet", "fleet record (ladder rule)", "fleet"), ("line", "fleet record (straight line)", None),
                                   ("fleet_own", "fleet and own", "fleet_own"), ("sensor", "sensor of today's state", "sensor"),
                                   ("sensor_law", "sensor and the law", "sensor_law")):
        cell = lambda w, t: pct(w["ladder"][t]["line"]["removed"] if rule == "line" else w["ladder"][t]["removed"][rule])
        rows.append([label] + [x for t in TARGETS for x in both(lambda w: cell(w, t))]
                    + (both(lambda w: pct(w["tank"]["removed"][tank_rule])) if tank_rule else ["--", "--"]))
    head = [" & \\multicolumn{2}{c}{battery} & \\multicolumn{2}{c}{hydrogen unit} & \\multicolumn{2}{c}{hydrogen unit, faster} & \\multicolumn{2}{c}{hot-water tank} \\\\",
            "rule & " + " & ".join("two rates & one rate" for _ in range(4)) + " \\\\"]
    write("e9_ladders", tabular("lrrrrrrrr", head, rows))

    # ---- the battery under four records
    names = (("metered", "hourly meter"), ("monthly", "monthly totals"), ("annual", "annual totals"), ("billed", "bill only"))
    rows = []
    for v, label in names:
        rows.append([label] + both(lambda w: f"{num(w['views'][v]['cost'])} {ci(w['views'][v]['cost_ci95'])}")
                    + [x for r in LEARNERS for x in both(lambda w: pct(w["views"][v]["removed"][r]))]
                    + both(lambda w: pct(w["views"][v]["removed"]["sensor_law"])))
    head = [" & \\multicolumn{2}{c}{cost of not knowing} & \\multicolumn{2}{c}{own record} & \\multicolumn{2}{c}{fleet record} & \\multicolumn{2}{c}{fleet and own} "
            "& \\multicolumn{2}{c}{sensor and the law} \\\\", "record & " + " & ".join("two rates & one rate" for _ in range(5)) + " \\\\"]
    write("e9_views", tabular("lrrrrrrrrrr", head, rows))

    # ---- the six transfers of a slope alone
    short = {"battery": "B", "h2": "H", "h2fast": "Hf"}
    rows = []
    for pb, pf, lf in zip(B["transfer"]["pairs"], F["transfer"]["pairs"], F["transfer"]["level_carried"]):
        assert (pb["source"], pb["target"]) == (pf["source"], pf["target"])
        g = pf["gain"]
        rows.append([f"{short[pf['source']]}$\\to${short[pf['target']]}", num(pb["ratio"]), pct(pb["removed"]), num(pf["ratio"]), pct(pf["removed"]),
                     f"{signed(g['gain'])} {ci(g['ci95'], sign=True)}", pct(pf["probe_at_ratio"]), pct(lf["xsl"]), pct(pf["removed_checked"])])
    head = [" & \\multicolumn{2}{c}{two rates} & \\multicolumn{6}{c}{one rate} \\\\",
            "source$\\to$target & ratio & slope alone & ratio & slope alone & gain over the quote alone & probe at the ratio & with the source's level & checked \\\\"]
    write("e9_transfers", tabular("lrrrrrrrr", head, rows))


def main():
    worlds = {}
    for n in ("base", NAME):
        D, X = transfer(n)
        worlds[n] = dict(truth=truth(n), ladder=ladder(n, X), views=views(n), tank=tank(n), transfer=D)
    complete = all(worlds[NAME][k] for k in ("ladder", "views", "tank", "transfer")) and len(worlds[NAME]["ladder"]) == len(TARGETS)
    out = dict(run=RUN, view=VIEW, world=NAME, spec=E9_VARIANTS[NAME], complete=bool(complete), worlds=worlds,
               criteria=criteria(worlds) if complete else None)
    d = BASE_RUNS / RUN
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    text = report(out)
    (d / "report.txt").write_text(text, encoding="utf-8")
    print(text)
    if complete:
        tables(out)
    print(f"\n[x29] {'complete' if complete else 'the world is not fully scored yet: truth and whatever exists are reported, no criterion'}; written to {d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
