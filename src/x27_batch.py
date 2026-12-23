#!/usr/bin/env python3
"""X27 (E8) --- the first batch run on the cluster, held against what was written down beforehand.

WHAT IT READS
    Run summaries only (and, for the worlds of the rate family, how many units have reached the
    floor of their round trip, from the labels). Nothing is solved or scored here.

        base and the six E7 worlds     x21_transfer (the draws of section 10.4) and x21_cold200
        fcNNN                          the fuel cell's rate in the faster unit's place: nine worlds
        law_sqrt, law_square           another form of the battery's capacity fade (ours)
        ensNNN                         a hundred worlds with everything random drawn afresh
        onekNN, onewNN, onedNN         twenty worlds each with one thing drawn afresh

WHAT IT DOES
    Applies the criteria of analysis/WORLD_SPEC.md section 12.4, which were fixed, with an
    expectation beside each, before any of these worlds was scored. All four parts were designed
    after the results of E4 to E7 had been seen. A criterion that fails is reported as failed.

        A  the rate family: real transfers at many ratios of the two slopes
        B  the form of the law
        C  the cold start with two hundred fleets of each size
        D  the hundred worlds

    Monthly view, three folds; a share is the share of the cost of not knowing removed; whole
    life unless a launch window is named.

Writes data/runs/x27_batch/summary.json and report.txt.
Run:  conda run --no-capture-output -n fleet python src/x27_batch.py
"""
from __future__ import annotations

import json
import sys

import numpy as np

from x16_h2_world import F_FLOOR
from x25_robustness import digest
from xcommon import BASE_RUNS, E8_FC, E8_VARIANTS, VARIANTS

RUN = "x27_batch"
VIEW = "monthly"
NAMED = ("base",) + tuple(VARIANTS)
SLOW = ("battery", "h2")                                     # targets whose own slope is below two points a year
BASE_FC = 2.0                                                # the fuel cell's rate in the base world's faster unit


def load(name, run="x21_transfer"):
    root = BASE_RUNS if name == "base" else BASE_RUNS / "variants" / name
    p = root / run / "summary.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3:
        return None
    rank = lambda v: np.argsort(np.argsort(v)).astype(float)
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


def probe_at(S, target, rho):
    P = S["across"][VIEW]["scan"]["by_target"][target]["measured"]
    xs = [0.0] + [float(k) for k in P]
    return float(np.interp(rho, xs, [0.0] + list(P.values()))) if 0.0 <= rho <= xs[-1] else None


def pairs_of(S, world, rate):
    """The six directed transfers of one world, with the probe and what the datasheets foresaw."""
    fore = {(p["source"], p["target"]): p for p in S["across"][VIEW]["foreseen"]["pairs"]}
    out = []
    for row in S["across"][VIEW]["matrix"]:
        s, t = row["source"], row["target"]
        g = row["xs_minus_base"]
        sign = "positive" if g["ci95"][0] > 0 else "negative" if g["ci95"][1] < 0 else "undecided"
        at = probe_at(S, t, row["scalar_ratio"])
        f = fore[(s, t)]
        out.append(dict(world=world, rate=rate, source=s, target=t, ratio=row["scalar_ratio"], removed=row["xs"], checked=row["xq"],
                        gain=g["gain"], ci95=g["ci95"], sign=sign, base_loss=row["base_loss"], line=row["line"], probe_at_ratio=at,
                        agrees=None if at is None or sign == "undecided" else (sign == "positive") == (at > 0),
                        ratio_foreseen=f["ratio_foreseen"], removed_foreseen=f["removed_foreseen"]))
    return out


def crossing(rows):
    """Where the share removed changes sign along the ratio: (ratio at zero by a straight line, number of sign changes)."""
    rows = sorted(rows, key=lambda r: r["ratio"])
    flips = [(a, b) for a, b in zip(rows[:-1], rows[1:]) if (a["removed"] > 0) != (b["removed"] > 0)]
    if not flips:
        return None, 0
    a, b = flips[0]
    return float(a["ratio"] + (b["ratio"] - a["ratio"]) * a["removed"] / (a["removed"] - b["removed"])), len(flips)


# ------------------------------------------------------------------ A: the rate family
def part_a():
    base = load("base")
    if base is None:
        return None
    worlds, rows = {}, []
    for r in sorted(set(E8_FC) | {BASE_FC}):
        name = "base" if r == BASE_FC else f"fc{round(100 * r):03d}"
        S = base if r == BASE_FC else load(name)
        if S is None:
            continue
        W = S["across"][VIEW]["foreseen"]["worlds"]
        d = dict(rate=r, slope=W["h2fast"]["fleet"], datasheet=W["h2fast"]["datasheet"],
                 slopes={w_: W[w_]["fleet"] for w_ in W}, cost=S["targets"]["h2fast"]["views"][VIEW]["closed_loop"]["base"])
        d["datasheet_over_fleet"] = d["datasheet"] / d["slope"] - 1.0
        p = (BASE_RUNS if name == "base" else BASE_RUNS / "variants" / name) / "x19_h2" / "labels.npz"
        if p.exists():
            F = np.load(p, allow_pickle=False)["retained"]
            d["at_the_floor"] = {str(a): float((F[:, :, a] <= F_FLOOR + 1e-12).mean()) for a in (5, 10, 15)}
        worlds[name] = d
        for row in pairs_of(S, name, r):
            new = "h2fast" in (row["source"], row["target"])     # battery <-> h2 is the base world's pair in every fc world
            if new or name == "base":
                rows.append(dict(row, new=bool(new and name != "base")))
    new = [r for r in rows if r["new"]]
    if not new:
        return dict(worlds=worlds, pairs=rows, n_new=0)
    out = dict(worlds=worlds, pairs=rows, n_new=len(new))
    dec = [r for r in new if r["agrees"] is not None]
    out["A1"] = dict(decided=len(dec), agree=int(sum(r["agrees"] for r in dec)), holds=bool(dec) and all(r["agrees"] for r in dec),
                     disagree=[f"{r['world']} {r['source']}->{r['target']} ratio {r['ratio']:.2f}" for r in dec if not r["agrees"]])
    a2 = {}
    for t in SLOW:
        sel = [r for r in rows if r["target"] == t]
        x, flips = crossing(sel)
        inside = [r for r in sel if 0.5 <= r["ratio"] <= 1.5]
        beyond = [r for r in sel if r["ratio"] >= 2.0]
        a2[t] = dict(n=len(sel), crossing=x, sign_changes=flips, positive_inside=int(sum(r["removed"] > 0 for r in inside)), inside=len(inside),
                     negative_beyond=int(sum(r["removed"] < 0 for r in beyond)), beyond=len(beyond),
                     holds=bool(flips == 1 and x is not None and 1.5 <= x <= 1.9 and all(r["removed"] > 0 for r in inside)
                                and all(r["removed"] < 0 for r in beyond)),
                     points=[[r["ratio"], r["removed"], r["world"], r["source"]] for r in sorted(sel, key=lambda r: r["ratio"])])
    out["A2"] = dict(by_target=a2, holds=all(v["holds"] for v in a2.values()))
    fast = [r for r in rows if r["target"] == "h2fast"]
    out["fast_targets"] = [[r["rate"], r["source"], r["ratio"], r["removed"]] for r in sorted(fast, key=lambda r: (r["rate"], r["source"]))]
    both = [r for r in new if r["probe_at_ratio"] is not None]
    near = [r for r in both if abs(r["removed"]) <= 2.0 and abs(r["probe_at_ratio"]) <= 2.0]
    rc = spearman([r["probe_at_ratio"] for r in both], [r["removed"] for r in both])
    med = float(np.median([abs(r["removed"] - r["probe_at_ratio"]) for r in near])) if near else None
    out["A3"] = dict(n=len(both), rank_corr=rc, n_within_200=len(near), median_abs_difference=med,
                     holds=bool(rc is not None and rc >= 0.9 and med is not None and med <= 0.10))
    rc = spearman([r["removed_foreseen"] for r in new], [r["removed"] for r in new])
    clear = [r for r in new if not 1.3 <= r["ratio_foreseen"] <= 2.0]
    wrong = [r for r in clear if (r["removed_foreseen"] > 0) != (r["removed"] > 0)]
    out["A4"] = dict(n=len(new), rank_corr=rc, clear_of_the_crossing=len(clear), sign_wrong=len(wrong), holds=bool(rc is not None and rc >= 0.8 and not wrong),
                     wrong=[f"{r['world']} {r['source']}->{r['target']} foreseen ratio {r['ratio_foreseen']:.2f}, measured {100 * r['removed']:.0f}%" for r in wrong],
                     datasheet_over_fleet={n: worlds[n]["datasheet_over_fleet"] for n in worlds})
    sl = [worlds[n]["slope"] for n in sorted(worlds, key=lambda n: worlds[n]["rate"])]
    out["A5"] = dict(slopes=sl, rates=sorted(w["rate"] for w in worlds.values()), holds=bool(all(b > a for a, b in zip(sl[:-1], sl[1:]))))
    return out


# ------------------------------------------------------------------ B: the form of the law
def part_b():
    base = load("base")
    out = {}
    for name in ("law_sqrt", "law_square"):
        S = load(name)
        if S is None or base is None:
            continue
        T = S["targets"]["battery"]
        fl = T["knowledge"][VIEW]["fleets"]["battery"]
        c, cb = T["views"][VIEW]["closed_loop"], base["targets"]["battery"]["views"][VIEW]["closed_loop"]
        P = S["across"][VIEW]["scan"]["by_target"]["battery"]["measured"]
        rows = [r for r in pairs_of(S, name, None)]
        src = [r for r in rows if r["source"] == "battery"]
        tgt = [r for r in rows if r["target"] == "battery"]
        dec = [r for r in src if r["agrees"] is not None]
        con = T["views"][VIEW]["contrasts"]
        d = dict(level=fl["g"], slope=fl["beta"], datasheet=S["datasheet_slope"]["battery"],
                 base_level=base["targets"]["battery"]["knowledge"][VIEW]["fleets"]["battery"]["g"],
                 base_slope=base["targets"]["battery"]["knowledge"][VIEW]["fleets"]["battery"]["beta"],
                 cost=c["base"], as_source=src, as_target=tgt,
                 B2=dict(decided=len(dec), agree=int(sum(r["agrees"] for r in dec)), holds=bool(dec) and all(r["agrees"] for r in dec)),
                 probe=P, xs_h2=c["xs@h2"]["removed"], xsf_h2=c["xsf@h2"]["removed"], xs_h2fast=c["xs@h2fast"]["removed"],
                 fleet=c["fleet"]["removed"], line=c["line"]["removed"], own=c["own"]["removed"], fleet_own=c["fleet_own"]["removed"],
                 base_fleet=cb["fleet"]["removed"], base_line=cb["line"]["removed"], line_minus_fleet=con.get("line_minus_fleet"))
        d["B3"] = dict(probe_positive=all(P[k] > 0 for k in ("0.5", "0.75", "1")), probe_negative=all(P[k] < 0 for k in ("3", "4")),
                       xs_h2_positive=bool(d["xs_h2"] > 0), xsf_minus_xs=d["xsf_h2"] - d["xs_h2"])
        d["B3"]["holds"] = bool(d["B3"]["probe_positive"] and d["B3"]["probe_negative"] and d["B3"]["xs_h2_positive"])
        out[name] = d
    return out or None


# ------------------------------------------------------------------ C: the cold start with two hundred fleets of each size
def part_c():
    out = {}
    for name in NAMED:
        C, std = load(name, "x21_cold200"), load(name)
        if C is None:
            continue
        T = C["targets"]["h2"]["cold"]
        sizes = sorted((k for k in T if k != "pool"), key=int) + ["pool"]
        windows = sorted(int(m) for m in T[sizes[0]]["windows"])
        d = dict(sizes=sizes, draws=T[sizes[0]]["draws"], by_size={})
        for n in sizes:
            w3 = T[n]["windows"]["3"]
            e = dict(cost=w3["base"]["lost_to_truth"], cost_ci95=w3["base"]["ci95"], line=w3["line"]["removed"], fleet=w3["fleet"]["removed"],
                     borrowed=w3["xsf@battery"]["removed"], checked=w3["xq@battery"]["removed"],
                     borrowed_minus_line=w3["contrasts"]["xsf@battery_minus_line"],
                     life=dict(line=T[n]["closed_loop"]["line"]["removed"], borrowed=T[n]["closed_loop"]["xsf@battery"]["removed"],
                               checked=T[n]["closed_loop"]["xq@battery"]["removed"], too_steep_checked=T[n]["closed_loop"]["xq@h2fast"]["removed"]),
                     by_window={str(m): dict(line=T[n]["windows"][str(m)]["line"].get("removed"),
                                             borrowed=T[n]["windows"][str(m)]["xsf@battery"].get("removed"),
                                             cost_ci95=T[n]["windows"][str(m)]["base"]["ci95"]) for m in windows})
            R = T[n].get("replicates", {}).get("3")
            if R and R["line"]["removed"]:
                e["replicates"] = dict(n=T[n]["replicates"]["n"], line=R["line"]["removed"], borrowed=R["xsf@battery"]["removed"],
                                       borrowed_minus_line=R["contrasts"]["xsf@battery_minus_line"])
            saved = {}
            for m in (1, 2, 3, 5):                               # years of record saved: section 12.3
                bw = e["by_window"][str(m)]
                if bw["borrowed"] is None or bw["cost_ci95"][0] <= 0:
                    continue
                later = [m2 for m2 in windows if m2 >= m and e["by_window"][str(m2)]["line"] is not None
                         and e["by_window"][str(m2)]["cost_ci95"][0] > 0 and e["by_window"][str(m2)]["line"] >= bw["borrowed"]]
                saved[str(m)] = (min(later) - m) if later else f"more than {windows[-1] - m}"
            e["years_saved"] = saved
            # ADDED AFTER THE RESULTS WERE SEEN (exploratory). The measure above, fixed beforehand, says "never" at
            # every size: a borrowed slope removes nine tenths of the cost in the first three years, and no rule
            # removes that much over a longer window. What can be read instead is the first launch window in
            # which the borrowed slope's gain over the fleet's own line can no longer be told from zero.
            gone = [m2 for m2 in windows if "contrasts" in T[n]["windows"][str(m2)]
                    and T[n]["windows"][str(m2)]["contrasts"]["xsf@battery_minus_line"]["ci95"][0] <= 0]
            e["first_window_without_a_gain"] = min(gone) if gone else None
            e["gain_by_window"] = {str(m2): T[n]["windows"][str(m2)]["contrasts"]["xsf@battery_minus_line"] for m2 in windows
                                   if "contrasts" in T[n]["windows"][str(m2)]}
            d["by_size"][n] = e
        if std is not None and "30" in std["targets"]["h2"]["cold"]:
            w3 = std["targets"]["h2"]["cold"]["30"]["windows"]["3"]
            d["with_the_draws_of_10_4"] = dict(line=w3["line"]["removed"], borrowed=w3["xsf@battery"]["removed"],
                                               borrowed_minus_line=w3["contrasts"]["xsf@battery_minus_line"])
        num = [n for n in sizes if n != "pool"]
        lines = [d["by_size"][n]["line"] for n in num]
        d["C1"] = bool(d["by_size"]["30"]["borrowed_minus_line"]["ci95"][0] > 0)
        d["C2"] = dict(largest_drop=float(max([a - b for a, b in zip(lines[:-1], lines[1:])] + [0.0])))
        d["C2"]["holds"] = bool(d["C2"]["largest_drop"] <= 0.03)
        r10 = d["by_size"]["10"].get("replicates")
        if r10:
            d["C3"] = dict(line_width=r10["line"]["p95"] - r10["line"]["p5"], borrowed_width=r10["borrowed"]["p95"] - r10["borrowed"]["p5"])
            d["C3"]["holds"] = bool(d["C3"]["line_width"] > 0.20 and d["C3"]["borrowed_width"] < 0.10)
        s3 = d["by_size"]["30"]["years_saved"].get("3")
        d["C4"] = dict(years_saved=s3, holds=bool(s3 is not None and (isinstance(s3, str) or s3 >= 5)))
        B = C["targets"]["battery"]["cold"]["30"]["windows"]["3"]
        d["C5"] = dict(cost=B["base"]["lost_to_truth"], cost_ci95=B["base"]["ci95"], borrowed_minus_line=B["contrasts"]["xsf@h2_minus_line"],
                       interval_includes_zero=bool(B["contrasts"]["xsf@h2_minus_line"]["ci95"][0] <= 0 <= B["contrasts"]["xsf@h2_minus_line"]["ci95"][1]))
        d["seconds"] = C.get("seconds")
        out[name] = d
    if not out:
        return None
    return dict(worlds=out, C1_holds_in=int(sum(w["C1"] for w in out.values())), C2_holds_in=int(sum(w["C2"]["holds"] for w in out.values())),
                C4_holds_in=int(sum(w["C4"]["holds"] for w in out.values())), n=len(out))


# ------------------------------------------------------------------ D: the hundred worlds
def brief(name):
    S = load(name)
    if S is None:
        return None
    d = digest(S)
    c = d["cold"]
    return dict(spec=E8_VARIANTS.get(name, VARIANTS.get(name, {})), criteria=d["criteria"], slopes=d["slopes"],
                pairs=[dict(source=p["source"], target=p["target"], ratio=p["ratio"], removed=p["removed"], agrees=p["agrees"]) for p in d["pairs"]],
                foreseen=d["foreseen"]["rank_corr"], cost={t: d["cost"][t]["value"] for t in d["cost"]},
                cold={n: dict(line=c[n]["first_three_years"]["line"], borrowed=c[n]["first_three_years"]["borrowed"],
                              gain=c[n]["first_three_years"]["borrowed_minus_line"]) for n in c})


def pct(v, q):
    return [float(x) for x in np.percentile(np.asarray(v, float), q)]


def part_d():
    ens = {n: brief(n) for n in E8_VARIANTS if n.startswith("ens")}
    ens = {n: b for n, b in ens.items() if b is not None}
    if not ens:
        return None
    B = list(ens.values())
    n = len(B)
    asked = [b for b in B if b["criteria"]["cold_start_asked"]]
    dec = [p for b in B for p in b["pairs"] if p["agrees"] is not None]
    out = dict(n=n, D1=dict(probe=int(sum(b["criteria"]["probe"] for b in B)), cold_start=int(sum(b["criteria"]["cold_start"] for b in asked)),
                            cold_start_asked=len(asked), foreseen=int(sum(b["criteria"]["foreseen"] for b in B)),
                            pairs_decided=len(dec), pairs_agree=int(sum(p["agrees"] for p in dec)),
                            worlds_with_every_pair_agreeing=int(sum(b["criteria"]["pairs"] for b in B))))
    D1 = out["D1"]
    D1["holds"] = bool(D1["probe"] >= 0.9 * n and D1["cold_start"] >= 0.9 * len(asked) and D1["foreseen"] >= 0.9 * n
                       and D1["pairs_agree"] >= 0.98 * D1["pairs_decided"])
    line30, bor30 = [b["cold"]["30"]["line"] for b in B], [b["cold"]["30"]["borrowed"] for b in B]
    gains = [b["cold"]["30"]["gain"] for b in B]
    out["D2"] = dict(line=pct(line30, [10, 50, 90]), borrowed=pct(bor30, [10, 50, 90]), gain_interval_above_zero=int(sum(g["ci95"][0] > 0 for g in gains)),
                     gain=pct([g["gain"] for g in gains], [5, 50, 95]))
    out["D2"]["holds"] = bool(out["D2"]["line"][0] >= 0.20 and out["D2"]["line"][2] <= 0.50 and out["D2"]["borrowed"][0] >= 0.88 and out["D2"]["borrowed"][2] <= 1.02)
    by_size = {k: dict(line=pct([b["cold"][k]["line"] for b in B], [5, 25, 50, 75, 95]), borrowed=pct([b["cold"][k]["borrowed"] for b in B], [5, 25, 50, 75, 95]),
                       gain_interval_above_zero=int(sum(b["cold"][k]["gain"]["ci95"][0] > 0 for b in B))) for k in ("10", "30", "100", "pool")}
    out["by_size"] = by_size
    pool = np.array([b["cold"]["pool"]["line"] for b in B])
    q = pct(pool, [5, 50, 95])
    out["D3"] = dict(p5=q[0], median=q[1], p95=q[2], holds=bool(0.40 <= q[1] <= 0.55 and q[2] - q[0] >= 0.30))
    rot = np.array([b["spec"]["rotation"] for b in B])
    between = float(sum((rot == k).sum() * (pool[rot == k].mean() - pool.mean()) ** 2 for k in np.unique(rot)) / ((pool - pool.mean()) ** 2).sum())
    one = {}
    for key, label in (("onek", "site rates"), ("onew", "load walks"), ("oned", "the deal")):
        v = [b["cold"]["pool"]["line"] for b in (brief(nm) for nm in E8_VARIANTS if nm.startswith(key)) if b is not None]
        if len(v) > 1:
            one[label] = dict(n=len(v), sd=float(np.std(v, ddof=1)), mean=float(np.mean(v)), lo=float(min(v)), hi=float(max(v)))
    turned = {nm: (brief(nm) or {}).get("cold", {}).get("pool", {}).get("line") for nm in ("base", "rot1", "rot2")}
    out["D4"] = dict(share_between_rotations=between, by_rotation={str(int(k)): dict(n=int((rot == k).sum()), mean=float(pool[rot == k].mean()),
                                                                               sd=float(pool[rot == k].std(ddof=1))) for k in np.unique(rot)},
                     sd_all=float(pool.std(ddof=1)), one_at_a_time=one, the_three_rotations=turned)
    out["D4"]["holds"] = bool(between > 0.5 and len(one) == 3 and one["load walks"]["sd"] > one["site rates"]["sd"] and one["load walks"]["sd"] > one["the deal"]["sd"])
    lim = dict(battery=(0.016, 0.019), h2=(0.015, 0.0175), h2fast=(0.035, 0.039))
    out["D5"] = {t: dict(inside=int(sum(lo <= b["slopes"][t] <= hi for b in B)), range=pct([b["slopes"][t] for b in B], [5, 50, 95])) for t, (lo, hi) in lim.items()}
    out["D5"]["holds"] = bool(all(v["inside"] >= 0.9 * n for v in out["D5"].values()))
    out["costs"] = {t: pct([b["cost"][t] for b in B], [5, 50, 95]) for t in ("battery", "h2", "h2fast")}
    out["ratios"] = {f"{s}->{t}": pct([p["ratio"] for b in B for p in b["pairs"] if (p["source"], p["target"]) == (s, t)], [5, 50, 95])
                     for s, t in (("h2", "battery"), ("battery", "h2"), ("battery", "h2fast"), ("h2", "h2fast"), ("h2fast", "battery"), ("h2fast", "h2"))}
    out["removed"] = {f"{s}->{t}": pct([p["removed"] for b in B for p in b["pairs"] if (p["source"], p["target"]) == (s, t)], [5, 50, 95])
                      for s, t in (("h2", "battery"), ("battery", "h2"), ("battery", "h2fast"), ("h2", "h2fast"), ("h2fast", "battery"), ("h2fast", "h2"))}
    out["worlds"] = ens
    return out


# ------------------------------------------------------------------ the report
def report(out):
    L = []
    P = L.append
    pc = lambda x: "  n/a" if x is None else f"{100 * x:+5.0f}%"
    word = lambda ok: "holds" if ok else "FAILS"
    P("E8: the first batch on the cluster, against analysis/WORLD_SPEC.md section 12.4 (monthly view, three folds)")
    A = out.get("A")
    if A and A.get("n_new"):
        P(f"\n===== A. the rate family: {A['n_new']} new directed transfers =====")
        P("rate (% per 1,000 h), slope the fleet learns, datasheet slope (over the fleet's), units at the floor at 10 and 15 years, cost of not knowing")
        for n, w in sorted(A["worlds"].items(), key=lambda kv: kv[1]["rate"]):
            fl = w.get("at_the_floor", {})
            P(f"   {n:>6} {w['rate']:5.2f}  {100 * w['slope']:5.2f}  {100 * w['datasheet']:5.2f} ({pc(w['datasheet_over_fleet'])})  "
              f"{pc(fl.get('10'))} {pc(fl.get('15'))}   {w['cost']['lost_to_truth']:.2f} [{w['cost']['ci95'][0]:.2f},{w['cost']['ci95'][1]:.2f}]")
        P(f"A1 signs against the probe: {A['A1']['agree']}/{A['A1']['decided']} decided transfers agree: {word(A['A1']['holds'])}"
          + ("".join("\n      " + s for s in A["A1"]["disagree"])))
        for t, v in A["A2"]["by_target"].items():
            P(f"A2 target {t}: {v['positive_inside']}/{v['inside']} positive between 0.5 and 1.5; {v['negative_beyond']}/{v['beyond']} negative at 2 or more; "
              f"sign changes {v['sign_changes']}, at ratio {v['crossing'] if v['crossing'] is None else round(v['crossing'], 2)}: {word(v['holds'])}")
            P("      " + "  ".join(f"{p[0]:.2f}:{pc(p[1]).strip()}" for p in v["points"]))
        P("   targets in the faster unit's place (rate, source, ratio, removed): "
          + "  ".join(f"{p[0]:g}/{p[1]}/{p[2]:.2f}:{pc(p[3]).strip()}" for p in A["fast_targets"]))
        v = A["A3"]
        P(f"A3 share removed against the probe at the ratio carried: rank correlation {v['rank_corr']:.2f} over {v['n']}; "
          f"median difference {100 * v['median_abs_difference']:.0f} points over {v['n_within_200']}: {word(v['holds'])}")
        v = A["A4"]
        P(f"A4 foreseen from datasheets: rank correlation {v['rank_corr']:.2f} over {v['n']}; sign wrong in {v['sign_wrong']} of {v['clear_of_the_crossing']} "
          f"clear of the crossing: {word(v['holds'])}" + "".join("\n      " + s for s in v["wrong"]))
        P(f"A5 slope rises with the rate: {word(A['A5']['holds'])}  " + "  ".join(f"{r:g}:{100 * s:.2f}" for r, s in zip(A["A5"]["rates"], A["A5"]["slopes"])))
    B = out.get("B")
    if B:
        P("\n===== B. the form of the law (battery; ours) =====")
        for n, d in B.items():
            P(f"{n}: level {100 * d['level']:.1f}% (linear world {100 * d['base_level']:.1f}%), slope {100 * d['slope']:.2f} ({100 * d['base_slope']:.2f}), "
              f"datasheet {100 * d['datasheet']:.2f}; cost of not knowing {d['cost']['lost_to_truth']:.2f} [{d['cost']['ci95'][0]:.2f},{d['cost']['ci95'][1]:.2f}]")
            P("   B2 as a source: " + "  ".join(f"->{r['target']} ratio {r['ratio']:.2f} {pc(r['removed']).strip()} probe {pc(r['probe_at_ratio']).strip()} "
                                                 f"{'agrees' if r['agrees'] else 'undecided' if r['agrees'] is None else 'DISAGREES'}" for r in d["as_source"])
              + f": {word(d['B2']['holds'])}")
            P("   B3 as a target: probe " + " ".join(f"{k}:{pc(v).strip()}" for k, v in d["probe"].items())
              + f"; slope from h2 {pc(d['xs_h2']).strip()}, with the fleet's level {pc(d['xsf_h2']).strip()}, from h2fast {pc(d['xs_h2fast']).strip()}: {word(d['B3']['holds'])}")
            g = d["line_minus_fleet"]
            P(f"   B4 its own fleet: ladder rule {pc(d['fleet']).strip()}, line {pc(d['line']).strip()} (linear world {pc(d['base_fleet']).strip()}, {pc(d['base_line']).strip()}); "
              f"own record {pc(d['own']).strip()}, fleet and own {pc(d['fleet_own']).strip()}"
              + (f"; line - ladder rule {g['gain']:+.2f} [{g['ci95'][0]:+.2f},{g['ci95'][1]:+.2f}]" if g else ""))
    C = out.get("C")
    if C:
        P(f"\n===== C. the cold start, hydrogen unit as target, battery as source, first three years =====")
        P(f"C1 borrowed beats the fleet's own line at 30 homes: {C['C1_holds_in']}/{C['n']} worlds; C2 own line does not fall with size: {C['C2_holds_in']}/{C['n']}; "
          f"C4 five years or more saved at 30 homes: {C['C4_holds_in']}/{C['n']}")
        for n, d in C["worlds"].items():
            P(f"   {n} ({d['draws']} draws)   homes: own line, borrowed [5th-95th percentile across replicates]; borrowed - line; years saved at m = 3")
            for k, e in d["by_size"].items():
                r = e.get("replicates")
                rr = (f" [{pc(r['line']['p5']).strip()},{pc(r['line']['p95']).strip()}] | [{pc(r['borrowed']['p5']).strip()},{pc(r['borrowed']['p95']).strip()}]" if r else "")
                g = e["borrowed_minus_line"]
                P(f"      {k:>5}: {pc(e['line'])} {pc(e['borrowed'])}{rr}   {g['gain']:+.2f} [{g['ci95'][0]:+.2f},{g['ci95'][1]:+.2f}]   {e['years_saved'].get('3', 'n/a')}"
                  f"   (exploratory: first window without a gain {e['first_window_without_a_gain']})")
            if "C3" in d:
                P(f"      C3 at 10 homes, width across replicates: own line {100 * d['C3']['line_width']:.0f} points, borrowed {100 * d['C3']['borrowed_width']:.0f}: {word(d['C3']['holds'])}")
            c5 = d["C5"]
            P(f"      C5 battery as the new technology, 30 homes: cost {c5['cost']:.2f} [{c5['cost_ci95'][0]:.2f},{c5['cost_ci95'][1]:.2f}]; borrowed - line "
              f"{c5['borrowed_minus_line']['gain']:+.2f} [{c5['borrowed_minus_line']['ci95'][0]:+.2f},{c5['borrowed_minus_line']['ci95'][1]:+.2f}]")
    D = out.get("D")
    if D:
        P(f"\n===== D. {D['n']} worlds with everything random drawn afresh =====")
        v = D["D1"]
        P(f"D1 criteria of 11.5: probe {v['probe']}/{D['n']}; pairs {v['pairs_agree']}/{v['pairs_decided']} decided transfers agree "
          f"({v['worlds_with_every_pair_agreeing']} worlds with all); cold start {v['cold_start']}/{v['cold_start_asked']} asked; foreseen {v['foreseen']}/{D['n']}: {word(v['holds'])}")
        v = D["D2"]
        P(f"D2 30 homes, first three years, 10th/50th/90th percentile across worlds: own line " + " ".join(pc(x).strip() for x in v["line"])
          + "; borrowed " + " ".join(pc(x).strip() for x in v["borrowed"]) + f"; interval of the gain above zero in {v['gain_interval_above_zero']}: {word(v['holds'])}")
        for k, e in D["by_size"].items():
            P(f"      {k:>5} homes: own line (5/25/50/75/95) " + " ".join(pc(x).strip() for x in e["line"]) + "; borrowed " + " ".join(pc(x).strip() for x in e["borrowed"])
              + f"; gain above zero in {e['gain_interval_above_zero']}")
        v = D["D3"]
        P(f"D3 the whole pool's own line: median {pc(v['median']).strip()}, 5th to 95th {pc(v['p5']).strip()} to {pc(v['p95']).strip()}: {word(v['holds'])}")
        v = D["D4"]
        P(f"D4 share of its variance between the three rotations: {100 * v['share_between_rotations']:.0f}%; by rotation "
          + "  ".join(f"{k}: {pc(d['mean']).strip()} (sd {100 * d['sd']:.0f})" for k, d in v["by_rotation"].items()) + f": {word(v['holds'])}")
        P("      one thing drawn afresh, sd across twenty worlds: " + "  ".join(f"{k} {100 * d['sd']:.0f} points ({pc(d['lo']).strip()} to {pc(d['hi']).strip()})"
                                                                              for k, d in v["one_at_a_time"].items())
          + "; the three rotations alone: " + " ".join(f"{k} {pc(x).strip()}" for k, x in v["the_three_rotations"].items()))
        P("D5 slopes (5th/50th/95th): " + "  ".join(f"{t} {' '.join(f'{100 * x:.2f}' for x in D['D5'][t]['range'])} ({D['D5'][t]['inside']} inside)"
                                                      for t in ("battery", "h2", "h2fast")) + f": {word(D['D5']['holds'])}")
        P("   share removed by a borrowed slope alone (5th/50th/95th): " + "  ".join(f"{k} {' '.join(pc(x).strip() for x in v)}" for k, v in D["removed"].items()))
    return "\n".join(L)


def main():
    out = dict(run=RUN, view=VIEW, A=part_a(), B=part_b(), C=part_c(), D=part_d())
    d = BASE_RUNS / RUN
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    text = report(out)
    (d / "report.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"\n[x27] written to {d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
