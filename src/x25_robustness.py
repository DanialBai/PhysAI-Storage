#!/usr/bin/env python3
"""X25 (E7) --- the transfer results in the changed worlds (five, and a sixth added afterwards), held against what was written down beforehand.

Reads the base world's data/runs/x21_transfer/summary.json and each variant's
data/runs/variants/NAME/x21_transfer/summary.json (x23_variants.py builds the
labels, x21_transfer.py --variant NAME --views monthly --no-told scores them)
and applies the four criteria of analysis/WORLD_SPEC.md section 11.5, which
were fixed before any variant was scored:

    probe        on every target, a slope at 0.5, 0.75 and 1 times the target's
                 own removes a positive share of the cost of not knowing, and
                 at 3 and 4 times a negative one
    pairs        for each of the six transfers, the sign of the paired gain of
                 the borrowed slope over the quote alone is the sign of the
                 probe at the ratio that transfer carries in that world
    cold start   hydrogen unit as target, battery as source, 30 homes, first
                 three years: the borrowed slope with the fleet's level beats
                 the fleet's own line, interval above zero. Asked only where
                 the ratio of the two slopes is between 0.5 and 1.5
    foreseen     over the six transfers, the share removed as foreseen from the
                 ratio of datasheet slopes ranks as the measured share does
                 (rank correlation at least 0.8)

A share is meaningful only where the cost itself can be told from zero, so the
cost of not knowing is listed with its interval for every target and world.

Everything is the monthly view, three folds; the rules that are told something
and the tank are not scored in a variant.

Writes data/runs/x25_robustness/summary.json and report.txt.
Run:  conda run --no-capture-output -n fleet python src/x25_robustness.py
"""
from __future__ import annotations

import json
import sys

import numpy as np

from xcommon import BASE_RUNS, VARIANTS

RUN = "x25_robustness"
VIEW = "monthly"
TARGETS = ("battery", "h2", "h2fast")
INSIDE = (0.5, 1.5)                                          # ratios at which the cold-start criterion is asked
POSITIVE, NEGATIVE = ("0.5", "0.75", "1"), ("3", "4")


def world(name):
    root = BASE_RUNS if name == "base" else BASE_RUNS / "variants" / name
    p = root / "x21_transfer" / "summary.json"
    return json.loads(p.read_text()) if p.exists() else None


def digest(S):
    A = S["across"][VIEW]
    out = dict(slopes={}, datasheet=S["datasheet_slope"], cost={}, probe={}, pairs=[], cold={}, checked={})
    for t in TARGETS:
        T = S["targets"][t]
        c = T["views"][VIEW]["closed_loop"]
        out["slopes"][t] = T["knowledge"][VIEW]["fleets"][t]["beta"]
        out["cost"][t] = dict(value=c["base"]["lost_to_truth"], ci95=c["base"]["ci95"], oracle_net=c["oracle_net"],
                              fleet=c["fleet"]["removed"], line=c["line"]["removed"], own=c["own"]["removed"])
        P = A["scan"]["by_target"][t]["measured"]
        out["probe"][t] = dict(measured=P, positive_where_expected=all(P[r] > 0 for r in POSITIVE),
                               negative_where_expected=all(P[r] < 0 for r in NEGATIVE))
    for row in A["matrix"]:
        s, t = row["source"], row["target"]
        P = A["scan"]["by_target"][t]["measured"]
        rho = row["scalar_ratio"]
        at_ratio = float(np.interp(rho, [0.0] + [float(k) for k in P], [0.0] + list(P.values()))) if 0 <= rho <= 4 else None
        gain = row["xs_minus_base"]
        sign = "positive" if gain["ci95"][0] > 0 else "negative" if gain["ci95"][1] < 0 else "undecided"
        out["pairs"].append(dict(source=s, target=t, ratio=rho, removed=row["xs"], removed_checked=row["xq"], removed_exercised=row["xe"],
                                 gain=gain, sign=sign, probe_at_ratio=at_ratio,
                                 agrees=None if at_ratio is None or sign == "undecided" else (sign == "positive") == (at_ratio > 0)))
    F = A["foreseen"]
    out["foreseen"] = dict(rank_corr=F["rank_corr"], pairs=[dict(source=p["source"], target=p["target"], ratio_foreseen=p["ratio_foreseen"],
                                                               ratio_learned=p["ratio_learned"]) for p in F["pairs"]])
    # ---- cold start on the hydrogen unit, battery as the source
    C = S["targets"]["h2"]["cold"]
    for n in ("10", "30", "100", "pool"):
        w3, life = C[n]["windows"]["3"], C[n]["closed_loop"]
        out["cold"][n] = dict(
            first_three_years=dict(cost=w3["base"]["lost_to_truth"], cost_ci95=w3["base"]["ci95"], line=w3["line"]["removed"],
                                   fleet=w3["fleet"]["removed"], borrowed=w3["xsf@battery"]["removed"], checked=w3["xq@battery"]["removed"],
                                   borrowed_minus_line=w3["contrasts"]["xsf@battery_minus_line"]),
            whole_life=dict(line=life["line"]["removed"], fleet=life["fleet"]["removed"], borrowed=life["xsf@battery"]["removed"],
                            checked=life["xq@battery"]["removed"], too_steep=life["xsf@h2fast"]["removed"],
                            too_steep_checked=life["xq@h2fast"]["removed"],
                            borrowed_minus_line=C[n]["contrasts"]["xsf@battery_minus_line"],
                            too_steep_checked_minus_line=C[n]["contrasts"]["xq@h2fast_minus_line"]))
    ratio = next(p["ratio"] for p in out["pairs"] if (p["source"], p["target"]) == ("battery", "h2"))
    d = out["cold"]["30"]["first_three_years"]["borrowed_minus_line"]
    out["criteria"] = dict(
        probe=all(v["positive_where_expected"] and v["negative_where_expected"] for v in out["probe"].values()),
        pairs=all(p["agrees"] for p in out["pairs"] if p["agrees"] is not None),
        pairs_decided=int(sum(p["agrees"] is not None for p in out["pairs"])),
        cold_start_asked=bool(INSIDE[0] <= ratio <= INSIDE[1]), cold_start_ratio=ratio, cold_start=bool(d["ci95"][0] > 0),
        foreseen=bool(F["rank_corr"] is not None and F["rank_corr"] >= 0.8))
    return out


def report(out):
    L = []
    P = L.append
    pc = lambda x: "  n/a" if x is None else f"{100 * x:+5.0f}%"
    names = list(out["worlds"])
    P("E7: the transfer results in changed worlds (monthly view, three folds, whole life unless said; A$ per home per year)")
    P("\nslope of the shortfall in age, points of the quote a year (fleet's whole record; datasheet in brackets)")
    P(f"{'world':>8}" + "".join(f"{t:>20}" for t in TARGETS))
    for n in names:
        W = out["worlds"][n]
        P(f"{n:>8}" + "".join(f"{100 * W['slopes'][t]:>12.2f} ({100 * W['datasheet'][t]:.2f})" for t in TARGETS))
    P("\ncost of not knowing, with its interval; share removed by the target's own fleet (ladder rule, line) and by a home's own record")
    for n in names:
        W = out["worlds"][n]
        P(f"{n:>8}" + "".join(f"   {t}: {W['cost'][t]['value']:.2f} [{W['cost'][t]['ci95'][0]:.2f},{W['cost'][t]['ci95'][1]:.2f}] "
                              f"{pc(W['cost'][t]['fleet'])}{pc(W['cost'][t]['line'])}{pc(W['cost'][t]['own'])}" for t in TARGETS))
    P("\nthe probe: share removed by a slope at a multiple of the target's own")
    for t in TARGETS:
        P(f"   target {t}")
        P(f"{'world':>10}" + "".join(f"{r:>8}" for r in out["worlds"]["base"]["probe"][t]["measured"]))
        for n in names:
            m = out["worlds"][n]["probe"][t]["measured"]
            P(f"{n:>10}" + "".join(f"{pc(v):>8}" for v in m.values()))
    P("\nthe six transfers: ratio the borrowed slope carries; share removed (slope; slope checked by the target fleet; exercised channels);")
    P("paired gain over the quote alone; the probe at that ratio")
    for n in names:
        P(f"   {n}")
        for p in out["worlds"][n]["pairs"]:
            g = p["gain"]
            P(f"   {p['source'] + ' -> ' + p['target']:>22}  {p['ratio']:5.2f}  {pc(p['removed'])} {pc(p['removed_checked'])} {pc(p['removed_exercised'])}   "
              f"{g['gain']:+6.2f} [{g['ci95'][0]:+6.2f},{g['ci95'][1]:+6.2f}]   probe {pc(p['probe_at_ratio'])}   "
              + ("agrees" if p["agrees"] else "undecided" if p["agrees"] is None else "DISAGREES"))
    P("\ncold start, hydrogen unit as target, battery as source: share of the cost removed")
    P(f"{'world':>8}{'homes':>6}   first three years: cost, own fleet, own line, borrowed, checked; borrowed - line        "
      "whole life: own line, borrowed, checked, too steep, too steep checked")
    for n in names:
        for size, d in out["worlds"][n]["cold"].items():
            a, b = d["first_three_years"], d["whole_life"]
            g = a["borrowed_minus_line"]
            P(f"{n:>8}{size:>6}   {a['cost']:5.2f} [{a['cost_ci95'][0]:.2f},{a['cost_ci95'][1]:.2f}] {pc(a['fleet'])} {pc(a['line'])} {pc(a['borrowed'])} "
              f"{pc(a['checked'])}   {g['gain']:+5.2f} [{g['ci95'][0]:+5.2f},{g['ci95'][1]:+5.2f}]      {pc(b['line'])} {pc(b['borrowed'])} "
              f"{pc(b['checked'])} {pc(b['too_steep'])} {pc(b['too_steep_checked'])}")
    P("\nthe criteria written down beforehand (WORLD_SPEC.md 11.5)")
    P(f"{'world':>8}{'probe':>8}{'pairs':>14}{'cold start':>26}{'foreseen':>18}")
    for n in names:
        W = out["worlds"][n]
        c = W["criteria"]
        word = lambda ok: "holds" if ok else "FAILS"
        probe = word(c["probe"])
        pairs = word(c["pairs"]) + " (" + str(c["pairs_decided"]) + "/6)"
        cold = (word(c["cold_start"]) if c["cold_start_asked"] else "not asked (" + word(c["cold_start"]).lower() + ")")
        cold += ", ratio " + format(c["cold_start_ratio"], ".2f")
        fore = word(c["foreseen"]) + ", " + format(W["foreseen"]["rank_corr"], ".2f")
        P(f"{n:>8}{probe:>8}{pairs:>14}{cold:>26}{fore:>18}")
    return "\n".join(L)


def main():
    worlds = {}
    for name in ("base",) + tuple(VARIANTS):
        S = world(name)
        if S is None:
            print(f"[x25] {name}: no transfer run yet, left out")
            continue
        worlds[name] = digest(S)
    out = dict(run=RUN, view=VIEW, worlds=worlds, variants={k: v for k, v in VARIANTS.items()},
               all_hold={k: all(w["criteria"][k] for n, w in worlds.items() if k != "cold_start" or w["criteria"]["cold_start_asked"])
                         for k in ("probe", "pairs", "cold_start", "foreseen")})
    d = BASE_RUNS / RUN
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.json").write_text(json.dumps(out, indent=2))
    text = report(out)
    (d / "report.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"\n[x25] {len(worlds)} worlds, written to {d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
