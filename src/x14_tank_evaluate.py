#!/usr/bin/env python3
"""X14 (E3b) --- the ladder for a hot-water tank.

THE DECISION
    Each year after the tank goes in: keep it, or restore it to as-new in one
    of four sizes, at a price per kilowatt-hour of heat capacity that commits
    ten years of annuity. Hot water has to be supplied, so there is no "hold
    nothing". The planner is the battery world's (xladder.plan).

WHAT IS HIDDEN
    How much the tank leaks. The tank a home starts with leaks its size's limit
    times a factor that is the home's own (measured in the real record), and a
    little more each year. A restored tank leaks the limit, then ages the same.

WHAT A RULE CAN READ
    Nothing meters the hot water drawn, so the bill cannot be held against a
    quote: an operator who works the draw out of the heater's energy by
    subtracting the leak it believes in will always find its own belief
    confirmed. What can be read is the heater on nights when the house is
    empty. The world replays the real households' nights (x12).

HOW A RULE VALUES A CHOICE
    Every rule prices its believed leak with the same model: the dispatch
    programme's optimum on the last year's profile, read off x13's grid of
    leaks. What it would gain by restoring is, to first order, the leak it
    believes it would remove times what the model says a unit of leak costs at
    this site; the quote is evaluated with the year's true draw, which differs
    from the operator's own reckoning of the draw only in the second order.

THE RULES
    base          every tank leaks its limit
  reading idle nights
    own           this tank's own idle nights: the median, as a factor on the limit
    fleet         the pool's idle nights: a level and a slope in age, for a first tank;
                  the slope alone for a restored one, whose level is the limit by construction
    fleet_own     this tank's median shrunk towards the fleet's line, by n / (n + lambda)
                  with n its number of nights; lambda is chosen each year from the pool
                  alone, by asking which would have predicted each pool home's latest
                  year of nights best
  reading only the heater's yearly energy (the two things an operator without idle nights could do)
    own_energy    takes any rise in this tank's yearly heat since it went in as more leak
    fleet_energy  takes the pool's average rise by age as more leak
  told something
    nom1, nom3    told that the leak grows 1% or 3% a year from the limit
    sensor        told what the tank leaks now
    sensor_law    told the true leak of every tank at every age
    truth         the same, and values it by what the causal controller really gets
    Beside them, never a rule: the ORACLE, with the whole future known.

TWO SCORES, as in the battery world
    closed loop   yearly cost (bill plus annuities) from the year after
                  installation to the horizon, living with its own choices;
                  reported as the cost above `truth` and above the oracle
    one step      holding the first tank throughout, the value lost by this
                  year's action if the oracle did the rest

Writes data/runs/x14_tank_ladder/summary.json and report.txt.
Run:  conda run --no-capture-output -n fleet python src/x14_tank_evaluate.py [--jobs 12]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib

import numpy as np

import xladder as ladder
from x05_world import CRF, T_YEARS
from x12_tank_world import LEAK_GRID, PRICES, RATED_LOSS, SIZES, TankWorld, capacity_kwh, season
from xladder import ANNUITY_YEARS, KEEP
from xcommon import RUNS

RUN = "x14_tank_ladder"
# version of the world -> (labels, module, class, prefix of the run names)
WORLDS = {"3.0": ("x13_tank", "x12_tank_world", "TankWorld", "x14_tank"),
          "3.1": ("x15_tank", "x15_tank_world", "TankWorld31", "x15_tank")}
NS = len(SIZES)
A = T_YEARS
CAP = np.array([capacity_kwh(s) for s in SIZES])
RATED = np.array([RATED_LOSS[s] for s in SIZES])
NOMINAL = {"nom1": 0.01, "nom3": 0.03}
READS_NIGHTS = ("own", "fleet", "fleet_own")
READS_ENERGY = ("own_energy", "fleet_energy")
TOLD = tuple(NOMINAL) + ("sensor", "sensor_law")
RULES = ("base",) + READS_NIGHTS + READS_ENERGY + TOLD + ("truth",)
CONTRASTS = (("own", "base"), ("fleet", "base"), ("fleet_own", "base"), ("fleet_own", "own"), ("fleet_own", "fleet"),
             ("own", "fleet"), ("sensor", "base"), ("sensor", "own"), ("sensor", "fleet_own"), ("nom1", "base"),
             ("nom3", "base"), ("own_energy", "base"), ("fleet_energy", "base"), ("sensor_law", "sensor"),
             ("truth", "sensor_law"))
BANDS = (("young", 1, 5), ("middle", 6, 10), ("old", 11, 15))
SHRINK = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0, np.inf)          # nights of its own record a home needs to weigh as much as the fleet
MIN_FLEET, MIN_ASKED = 10, 8


# ------------------------------------------------------------------ one home
def home_data(L, T, r, menu="all"):
    """Everything about tank row r that the evaluation reads.

    `menu` is what the home may restore its tank to: "all" for any of the four sizes, "same" for
    the size it has. Every array is cut to that menu, so an index into it is an index into the menu."""
    a = int(L["tank_index"][r])
    s0 = int(np.where(np.array(SIZES) == int(L["size0"][r]))[0][0])
    inst = int(L["install"][r])
    pick = np.arange(NS) if menu == "all" else np.array([s0])
    # the nights the heater could be read, year by year: (month, ratio of the reading to the true yearly-mean leak)
    nights = [T.readings(a, t) for t in range(T_YEARS)]
    true_first = np.array([T.loss(a, SIZES[s0], age, first=True) for age in range(A)])
    true_new = np.array([[T.loss(a, SIZES[si], age, first=False) for age in range(A)] for si in pick])
    return dict(row=int(r), a=a, inst=inst, s0=int(np.where(pick == s0)[0][0]), cap=CAP[pick], rated=RATED[pick],
                litres=[int(SIZES[si]) for si in pick], jq=L["jq"][r][:, pick], jf=L["jf"][r], jn=L["jn"][r][:, pick],
                hf=L["hf"][r], hn=L["hn"][r][:, pick], nights=nights, true_first=true_first, true_new=true_new,
                has_nights=bool(sum(len(n[1]) for n in nights) > 0))


def quote(hm, year, si, leak_day):
    """The model's bill for a tank of size si leaking leak_day, on that year's profile."""
    return np.interp(np.clip(leak_day, LEAK_GRID[0], LEAK_GRID[-1]), LEAK_GRID, hm["jq"][year, si])


def true_leak(hm, first, b, age):
    return hm["true_first"][age] if first else hm["true_new"][b, age]


def read_nights(hm, year, first, b, age):
    """What the idle nights of `year` show for the tank held: a factor on the limit, one per night,
    taken to the yearly mean season. Empty if the household was never away with the heater on."""
    month, ratio = hm["nights"][year]
    if len(ratio) == 0:
        return np.zeros(0)
    return true_leak(hm, first, b, age) * ratio / season(month) / hm["rated"][b]


def heat_taken(hm, year, first, b, age):
    return hm["hf"][year, age] if first else hm["hn"][year, b, age]


# ------------------------------------------------------------------ the fleet
def fit_fleet(pool):
    """pool: per pool home, a list of (year, age, night factors) for its first tank, and its yearly heat.
    Returns {decision year: model}. A model holds the fleet's line through yearly medians, how far a
    home should be trusted against it, and the pool's average rise in yearly heat by age."""
    models = {}
    for t in range(1, T_YEARS):
        rows = [(age, np.median(f)) for h in pool for (s, age, f) in h["nights"] if s <= t - 1]
        m = dict(n=len(rows))
        if len(rows) >= MIN_FLEET:
            age = np.array([x[0] for x in rows], dtype=float)
            fac = np.array([x[1] for x in rows])
            X = np.column_stack([np.ones_like(age), age])
            alpha, beta = np.linalg.lstsq(X, fac, rcond=None)[0]
            m.update(alpha=float(alpha), beta=float(beta), amax=float(age.max()), level_median=float(np.median(fac)))
            # how many nights of its own should a home need before it counts as much as the fleet? ask the pool
            err, asked = np.zeros(len(SHRINK)), 0
            for h in pool:
                mine = [(s, age_, f) for (s, age_, f) in h["nights"] if s <= t - 1]
                if len(mine) < 2:
                    continue
                past = np.concatenate([f for (_, _, f) in mine[:-1]])
                past_age = float(np.mean(np.concatenate([np.full(len(f), a_) for (_, a_, f) in mine[:-1]])))
                _, age_last, f_last = mine[-1]
                target = np.median(f_last)
                line = alpha + beta * min(age_last, m["amax"])
                mine_now = np.median(past) + beta * (age_last - past_age)
                for k, lam in enumerate(SHRINK):
                    w = 0.0 if not np.isfinite(lam) else len(past) / (len(past) + lam)
                    err[k] += (target - (w * mine_now + (1 - w) * line)) ** 2
                asked += 1
            m["asked"] = asked
            m["lam"] = float(SHRINK[int(np.argmin(err))]) if asked >= MIN_ASKED else float("inf")
        # the pool's average rise in yearly heat since each tank went in, by age
        rise = {}
        for h in pool:
            for age in range(1, t - h["inst"]):
                rise.setdefault(age, []).append(h["heat"][age] - h["heat"][0])
        m["rise"] = {age: float(np.mean(v)) for age, v in rise.items() if len(v) >= 5}
        models[t] = m
    return models


# ------------------------------------------------------------------ beliefs
def beliefs(rule, hm, t, first, b, a0, rec, model):
    """What `rule` believes each choice will cost a year, with the sign changed.
    Rn[size, age] for a tank restored from now on, Rk[k] for the tank held, k years ahead.
    rec: this tank's own record so far, dict(f=[night factors], age=[their ages], heat=[yearly heat])."""
    K = T_YEARS - t
    q = t - 1
    NS, RATED = len(hm["cap"]), hm["rated"]                     # this home's menu
    ages = np.arange(K, dtype=float)
    held = a0 + ages
    flat = np.ones(K)
    fleet_ok = model is not None and "alpha" in model

    if rule == "truth":
        cost_new = hm["jn"][q][:, :K]
        cost_held = (hm["jf"][q, a0:a0 + K] if first else hm["jn"][q, b, a0:a0 + K])
        return -np.asarray(cost_new, dtype=float), -np.asarray(cost_held, dtype=float)

    new = np.repeat(flat[None, :], NS, axis=0)                  # factor on the limit, restored tank, by age
    if rule in NOMINAL:
        g = NOMINAL[rule]
        fk, new = 1.0 + g * held, np.repeat((1.0 + g * ages)[None, :], NS, axis=0)
    elif rule == "sensor":
        fk = flat * true_leak(hm, first, b, a0) / RATED[b]
    elif rule == "sensor_law":
        fk = (hm["true_first"][a0:a0 + K] if first else hm["true_new"][b, a0:a0 + K]) / RATED[b]
        new = hm["true_new"][:, :K] / RATED[:, None]
    elif rule == "own":
        fk = flat * (np.median(rec["f"]) if len(rec["f"]) else 1.0)
    elif rule in ("fleet", "fleet_own") and fleet_ok:
        beta = model["beta"]
        line = lambda a: (model["alpha"] if first else 1.0) + beta * np.minimum(a, model["amax"])
        new = np.repeat((1.0 + beta * np.minimum(ages, model["amax"]))[None, :], NS, axis=0)
        fk = line(held)
        if rule == "fleet_own" and len(rec["f"]) and np.isfinite(model["lam"]):
            n = len(rec["f"])
            w = n / (n + model["lam"])
            mine = np.median(rec["f"]) + beta * (np.minimum(held, model["amax"]) - float(np.mean(rec["age"])))
            fk = w * mine + (1 - w) * fk
    elif rule == "own_energy":
        rise = (rec["heat"][-1] - rec["heat"][0]) / 365.0 if len(rec["heat"]) >= 2 else 0.0
        fk = flat * max(RATED[b] + rise, 0.0) / RATED[b]
    elif rule == "fleet_energy" and model is not None and model["rise"]:
        known = np.array(sorted(model["rise"]))
        rise = np.array([model["rise"][int(known[np.argmin(np.abs(known - min(a, known.max())))])] for a in held]) / 365.0
        rise_new = np.array([0.0 if a < 1 else model["rise"][int(known[np.argmin(np.abs(known - min(a, known.max())))])]
                             for a in ages]) / 365.0
        fk = np.maximum(RATED[b] + rise, 0.0) / RATED[b]
        new = np.maximum(RATED[:, None] + rise_new[None, :], 0.0) / RATED[:, None]
    else:                                                       # base, and any learner with nothing to go on yet
        fk = flat
    Rn = -np.stack([quote(hm, q, si, RATED[si] * new[si]) for si in range(NS)])
    Rk = -quote(hm, q, b, RATED[b] * fk)
    if not (np.isfinite(Rn).all() and np.isfinite(Rk).all()):
        raise FloatingPointError(f"belief of {rule} is not finite (tank row {hm['row']}, year {t})")
    return Rn, Rk


def start_record(hm, year, first, b, age):
    f = read_nights(hm, year, first, b, age)
    return dict(f=list(f), age=[float(age)] * len(f), heat=[heat_taken(hm, year, first, b, age)])


def extend_record(rec, hm, year, first, b, age):
    f = read_nights(hm, year, first, b, age)
    rec["f"] += list(f)
    rec["age"] += [float(age)] * len(f)
    rec["heat"].append(heat_taken(hm, year, first, b, age))


# ------------------------------------------------------------------ scoring one home
def score_home(hm, models, prices):
    inst, s0 = hm["inst"], hm["s0"]
    years = T_YEARS - inst - 1
    step, loop = [], []
    if years <= 0:
        return step, loop
    rf = -hm["jf"]                                              # true value a year, first tank, (year, age)
    rn = -hm["jn"]                                              # restored tanks, (year, size, age)
    CAP, RATED = hm["cap"], hm["rated"]                         # this home's menu
    tabs = {p: ladder.oracle(rn, p, CAP, CRF, retire=False) for p in prices}
    vfs = {p: ladder.first_asset(rf, tabs[p], retire=False) for p in prices}

    # ---- one step, holding the first tank throughout
    rec = start_record(hm, inst, True, s0, 0)
    for t in range(inst + 1, T_YEARS):
        a0 = t - inst
        bel = {rule: beliefs(rule, hm, t, True, s0, a0, rec, models.get(t)) for rule in RULES}
        for p in prices:
            tab, Vf = tabs[p], vfs[p]
            vbest = float(Vf[t, a0])
            row = dict(h=hm["row"], t=t, age=a0, price=p, vbest=vbest, nights=len(rec["f"]))
            for rule in RULES:
                act = ladder.plan(*bel[rule], p, CAP, CRF, retire=False)
                row[rule] = vbest - ladder.q_first(rf, Vf, tab, t, a0, act, p, CAP, CRF)
                row["k_" + rule] = act == KEEP
            row["k_oracle"] = abs(ladder.q_first(rf, Vf, tab, t, a0, KEEP, p, CAP, CRF) - vbest) < 1e-9
            step.append(row)
        extend_record(rec, hm, t, True, s0, a0)

    # ---- closed loop
    for p in prices:
        row = dict(h=hm["row"], price=p, years=years, has_nights=hm["has_nights"], factor=float(hm["true_first"][0] / RATED[s0]),
                   oracle=-float(vfs[p][inst + 1, 1]) / years)
        for rule in RULES:
            first, b, tb = True, s0, inst
            rec = start_record(hm, inst, True, s0, 0)
            cost, buys, nbuy = 0.0, [], 0
            for t in range(inst + 1, T_YEARS):
                act = ladder.plan(*beliefs(rule, hm, t, first, b, t - tb, rec, models.get(t)), p, CAP, CRF, retire=False)
                if act != KEEP:
                    first, b, tb = False, int(act), t
                    buys.append((t, CAP[b]))
                    nbuy += 1
                    rec = None
                age = t - tb
                cost += hm["jf"][t, age] if first else hm["jn"][t, b, age]
                cost += sum(p * CRF * kwh for tj, kwh in buys if t - tj < ANNUITY_YEARS)
                if rec is None:
                    rec = start_record(hm, t, first, b, age)
                else:
                    extend_record(rec, hm, t, first, b, age)
            row[rule] = cost / years
            row["n_" + rule] = nbuy
        loop.append(row)
    return step, loop


# ------------------------------------------------------------------ a check on the valuation
def valuation_check(homes, prices):
    """Two ways to price a believed leak, on the first tank of every scored home in every year.

    as used       the quote at the believed leak, less the quote at the limit: both with the true draw
    as reckoned   an operator that works the draw out of the heater's energy, taking off the leak it
                  believes in, sees the bill it has; restoring would take the believed excess off it.
                  That is the quote at the true leak, less the quote at the true leak minus the
                  believed excess.
    The two agree to first order. Reported: how far apart they are, and how often the difference would
    change the answer to "is restoring this tank, same size, worth its annuity"."""
    used, reck, flips, cases = [], [], 0, 0
    for hm in homes:
        b = hm["s0"]
        CAP, RATED = hm["cap"], hm["rated"]
        for t in range(hm["inst"] + 1, T_YEARS):
            q, a0 = t - 1, t - hm["inst"]
            true = hm["true_first"][a0]
            for believed in (true, 0.7 * true, 1.3 * true):
                excess = believed - RATED[b]
                if true - excess < 0:
                    continue
                g_used = float(quote(hm, q, b, believed) - quote(hm, q, b, RATED[b]))
                g_reck = float(quote(hm, q, b, true) - quote(hm, q, b, true - excess))
                used.append(g_used)
                reck.append(g_reck)
                for p in prices:
                    cases += 1
                    flips += int((g_used > p * CRF * CAP[b]) != (g_reck > p * CRF * CAP[b]))
    used, reck = np.array(used), np.array(reck)
    big = np.abs(reck) > 5.0
    return dict(cases=int(used.size), median_abs_difference=float(np.median(np.abs(used - reck))),
                p90_abs_difference=float(np.percentile(np.abs(used - reck), 90)),
                median_abs_gain=float(np.median(np.abs(reck))),
                median_relative_difference_where_gain_over_5=float(np.median(np.abs(used - reck)[big] / np.abs(reck)[big])),
                answers_changed=flips, answers=cases, share_changed=float(flips / max(cases, 1)))


# ------------------------------------------------------------------ summaries
def keyed(*names):
    return np.random.default_rng([20261113, zlib.crc32("|".join(str(n) for n in names).encode())])


def summarise(step, loop, models, pool, prices, n_ev, n_pool):
    out = dict(rules=list(RULES), prices=list(prices), homes_scored=n_ev, homes_pool=n_pool,
               groups=dict(reads_idle_nights=list(READS_NIGHTS), reads_yearly_energy=list(READS_ENERGY), told=list(TOLD)),
               closed_loop={}, one_step={}, contrasts={}, band_contrasts={}, by_record={}, learning={})
    # ---- what the fleet had to learn from
    nights = [f for h in pool for (_, _, f) in h["nights"]]
    out["learning"] = dict(
        pool_homes_with_nights=int(sum(1 for h in pool if h["nights"])),
        pool_home_years_with_nights=int(len(nights)), pool_nights=int(sum(len(f) for f in nights)),
        pool_points=[dict(home=k, age=int(age), factor=float(np.median(f)), nights=int(len(f)))
                     for k, h in enumerate(pool) for (_, age, f) in h["nights"]],
        fleet_line={str(t): dict(home_years=m["n"], level=m.get("alpha"), slope_per_year=m.get("beta"),
                                 median=m.get("level_median"), nights_to_match_fleet=(None if not np.isfinite(m.get("lam", np.inf)) else m["lam"]),
                                 asked=m.get("asked", 0)) for t, m in models.items()},
        fleet_rise_in_yearly_heat={str(t): m["rise"] for t, m in models.items() if t in (5, 10, 15)})
    for key in [str(p) for p in prices] + ["all"]:
        sel = [r for r in loop if key == "all" or r["price"] == int(key)]
        hid = np.array([r["h"] for r in sel])
        w = np.array([r["years"] for r in sel], dtype=float)
        orc = np.array([r["oracle"] for r in sel])
        tru = np.array([r["truth"] for r in sel])
        d = dict(n=len(sel), oracle_cost=float(np.average(orc, weights=w)), truth_cost=float(np.average(tru, weights=w)))
        for rule in RULES:
            v = np.array([r[rule] for r in sel])
            m, ci = ladder.clustered(v - orc, w, hid, keyed("oracle", key, rule))
            m2, ci2 = ladder.clustered(v - tru, w, hid, keyed("truth", key, rule))
            d[rule] = dict(above_oracle=m, ci95=ci, above_truth=m2, ci95_truth=ci2,
                           restorations=float(np.mean([r["n_" + rule] for r in sel])))
        out["closed_loop"][key] = d
        if key == "all":
            for a_, b_ in CONTRASTS:
                diff = np.array([r[b_] - r[a_] for r in sel])          # positive: the first costs less
                m, ci = ladder.clustered(diff, w, hid, keyed("pair", a_, b_))
                out["contrasts"][f"{a_}_minus_{b_}"] = dict(saves=m, ci95=ci)
            # homes whose record ever shows an idle night, against homes whose record never does
            for name, flag in (("with_idle_nights", True), ("never", False)):
                sub = [r for r in sel if r["has_nights"] == flag]
                if not sub:
                    continue
                hid_s = np.array([r["h"] for r in sub])
                w_s = np.array([r["years"] for r in sub], dtype=float)
                tru_s = np.array([r["truth"] for r in sub])
                g = dict(homes=int(len(np.unique(hid_s))))
                for rule in RULES:
                    m, ci = ladder.clustered(np.array([r[rule] for r in sub]) - tru_s, w_s, hid_s, keyed("record", name, rule))
                    g[rule] = dict(above_truth=m, ci95=ci)
                out["by_record"][name] = g
            # by how leaky the first tank is
            fac = np.array([r["factor"] for r in sel])
            for name, lo, hi in (("at_or_under_the_limit", 0.0, 1.0), ("up_to_half_over", 1.0, 1.5), ("more_than_half_over", 1.5, 99.0)):
                mk = (fac > lo) & (fac <= hi)
                if mk.sum() == 0:
                    continue
                g = dict(homes=int(len(np.unique(hid[mk]))))
                for rule in RULES:
                    v = np.array([r[rule] for r in sel])
                    g[rule] = float(np.average((v - tru)[mk], weights=w[mk]))
                out["by_record"]["factor_" + name] = g

        sel = [r for r in step if key == "all" or r["price"] == int(key)]
        hid = np.array([r["h"] for r in sel])
        one = np.ones(len(sel))
        d = dict(n=len(sel), oracle_keep=float(np.mean([r["k_oracle"] for r in sel])))
        for rule in RULES:
            m, ci = ladder.clustered(np.array([r[rule] for r in sel]), one, hid, keyed("step", key, rule))
            d[rule] = dict(regret=m, ci95=ci, keep=float(np.mean([r["k_" + rule] for r in sel])))
        out["one_step"][key] = d
        if key == "all":
            for name, lo, hi in BANDS:
                sb = [r for r in sel if lo <= r["age"] <= hi]
                hb = np.array([r["h"] for r in sb])
                ob = np.ones(len(sb))
                out["one_step"]["all_" + name] = dict(n=len(sb), **{rule: float(np.mean([r[rule] for r in sb])) for rule in RULES})
                con = {}
                for a_, b_ in CONTRASTS:
                    m, ci = ladder.clustered(np.array([r[b_] - r[a_] for r in sb]), ob, hb, keyed("band", name, a_, b_))
                    con[f"{a_}_minus_{b_}"] = dict(gain=m, ci95=ci)
                out["band_contrasts"][name] = con
    return out


def report(out):
    lines = []
    P = lines.append
    rules = out["rules"]
    L = out["learning"]
    P(f"scored homes {out['homes_scored']}, pool {out['homes_pool']}; A$ per home per year; 95% intervals clustered by home")
    P(f"the pool's record: {L['pool_homes_with_nights']} homes with idle nights, {L['pool_home_years_with_nights']} home-years, "
      f"{L['pool_nights']} nights")
    P("the fleet's line by decision year (level, slope a year; nights a home needs to weigh as much as the fleet):")
    P("   " + "  ".join(
        f"{t}: {v['level']:.2f} {v['slope_per_year']:+.3f} ({'fleet only' if v['nights_to_match_fleet'] is None else v['nights_to_match_fleet']}; asked {v['asked']})"
        for t, v in L["fleet_line"].items() if v["level"] is not None and int(t) in (3, 5, 8, 11, 15)))
    P("\nCLOSED LOOP, yearly cost above the oracle")
    P(f"{'price':>6}{'oracle':>8}" + "".join(f"{r:>13}" for r in rules))
    for key in [str(p) for p in out["prices"]] + ["all"]:
        c = out["closed_loop"][key]
        P(f"{key:>6}{c['oracle_cost']:>8.0f}" + "".join(f"{c[r]['above_oracle']:>13.2f}" for r in rules))
    c = out["closed_loop"]["all"]
    P("   above `truth` (what not knowing the leak costs): " + "  ".join(
        f"{r} {c[r]['above_truth']:+.2f} [{c[r]['ci95_truth'][0]:+.2f},{c[r]['ci95_truth'][1]:+.2f}]" for r in rules if r != "truth"))
    base = c["base"]["above_truth"]
    P("   share of `base`'s cost removed: " + "  ".join(
        f"{r} {100 * (1 - c[r]['above_truth'] / base):+.0f}%" for r in rules if r not in ("truth", "base")))
    P("   restorations per home: " + "  ".join(f"{r} {c[r]['restorations']:.2f}" for r in rules))
    P("   paired, how much less the first costs than the second: " + "  ".join(
        f"{k.replace('_minus_', ' - ')} {v['saves']:+.2f} [{v['ci95'][0]:+.2f},{v['ci95'][1]:+.2f}]" for k, v in out["contrasts"].items()))
    for name, g in out["by_record"].items():
        if "homes" not in g:
            continue
        P(f"   {name} ({g['homes']} homes), above truth: " + "  ".join(
            f"{r} {(g[r]['above_truth'] if isinstance(g[r], dict) else g[r]):+.2f}" for r in rules if r != "truth"))
    P("\nONE STEP, value lost by this year's action if the oracle did the rest; keep* is how often the oracle keeps")
    P(f"{'price':>6}{'n':>7}{'keep*':>7}" + "".join(f"{r:>13}" for r in rules))
    for key in [str(p) for p in out["prices"]] + ["all"]:
        c = out["one_step"][key]
        P(f"{key:>6}{c['n']:>7}{100 * c['oracle_keep']:>6.0f}%" + "".join(f"{c[r]['regret']:>13.2f}" for r in rules))
    c = out["one_step"]["all"]
    P("   keep share: " + "  ".join(f"{r} {100 * c[r]['keep']:.0f}%" for r in rules) + f"  oracle {100 * c['oracle_keep']:.0f}%")
    for name, _, _ in BANDS:
        b = out["one_step"]["all_" + name]
        P(f"{name:>6}{b['n']:>7}{'':>7}" + "".join(f"{b[r]:>13.2f}" for r in rules))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0, help="score only the first N reserved homes (for testing)")
    ap.add_argument("--menu", choices=("all", "same"), default="all",
                    help="what a home may restore to: any of the four sizes (as specified), or only its own")
    ap.add_argument("--world", choices=tuple(WORLDS), default="3.0", help="version of the thermal world")
    ap.add_argument("--folds", type=int, default=0,
                    help="0: the battery world's split (reserved homes scored, the rest the pool). K > 1: every home is "
                         "scored once, with the homes of the other folds as its pool")
    ap.add_argument("--run", default=None, help="run name; by default made from the world, the menu and the folds")
    a = ap.parse_args()
    label_run, module, cls, prefix = WORLDS[a.world]
    run = a.run or (prefix + ("_ladder" if a.menu == "all" else "_same") + (f"_folds{a.folds}" if a.folds else ""))
    t0 = time.perf_counter()
    L = np.load(RUNS / label_run / "labels.npz", allow_pickle=False)
    L = {k: L[k] for k in L.files}
    T = getattr(__import__(module), cls)()
    assert len(L["tank_index"]) == T.n and np.array_equal(L["tank_index"], np.arange(T.n))
    assert np.allclose(L["factor"], T.factor), "the labels were made for another version of the world"
    homes = {r: home_data(L, T, r, a.menu) for r in range(T.n)}

    def record_of(rows_):
        """The pool's record: every pool home keeps the tank it started with."""
        pool_ = []
        for r in rows_:
            hm = homes[r]
            rows = []
            for s in range(hm["inst"], T_YEARS):
                f = read_nights(hm, s, True, hm["s0"], s - hm["inst"])
                if len(f):
                    rows.append((s, s - hm["inst"], f))
            pool_.append(dict(inst=hm["inst"], nights=rows,
                              heat=[hm["hf"][hm["inst"] + age, age] for age in range(T_YEARS - hm["inst"])]))
        return pool_

    if a.folds > 1:                                              # the world's fixed order of homes, dealt into folds
        place = {int(site): k for k, site in enumerate(T.W.order)}
        ranked = sorted(range(T.n), key=lambda r: place[int(T.site[r])])
        fold_of = {r: k % a.folds for k, r in enumerate(ranked)}
        splits = [([r for r in ranked if fold_of[r] == k], [r for r in ranked if fold_of[r] != k]) for k in range(a.folds)]
    else:
        splits = [([r for r in range(T.n) if L["reserved"][r]], [r for r in range(T.n) if not L["reserved"][r]])]
    if a.limit:
        splits = [(e[: a.limit], p_) for e, p_ in splits]

    from joblib import Parallel, delayed
    step, loop, ev, models, pool, pool_rows = [], [], [], None, None, None
    for k, (ev_k, pool_k) in enumerate(splits):
        pool_rec = record_of(pool_k)
        models_k = fit_fleet(pool_rec)
        res = Parallel(n_jobs=a.jobs, backend="loky")(delayed(score_home)(homes[r], models_k, PRICES) for r in ev_k)
        step += [x for s, _ in res for x in s]
        loop += [x for _, l in res for x in l]
        ev += ev_k
        if k == 0:                                               # the learning diagnostics describe the first split
            models, pool, pool_rows = models_k, pool_rec, pool_k
        print(f"[x14] split {k + 1} of {len(splits)}: pool {len(pool_k)}, scored {len(ev_k)}", flush=True)
    out = summarise(step, loop, models, pool, PRICES, len(ev), len(pool_rows))
    out["world"], out["folds"] = a.world, a.folds
    # home by home, over the six prices: what each of a few rules costs above knowing the leak
    per = {}
    for row in loop:
        d_ = per.setdefault(row["h"], dict(home=int(row["h"]), factor=row["factor"], has_nights=bool(row["has_nights"]),
                                           **{k: [] for k in ("base", "own", "fleet", "fleet_own", "sensor")}))
        for k in ("base", "own", "fleet", "fleet_own", "sensor"):
            d_[k].append(row[k] - row["truth"])
    out["per_home"] = [dict(v, **{k: float(np.mean(v[k])) for k in ("base", "own", "fleet", "fleet_own", "sensor")})
                       for v in per.values()]
    out["valuation_check"] = valuation_check([homes[r] for r in ev], PRICES)
    # who could ever read a night, among the scored homes
    out["scored_homes_with_idle_nights"] = int(sum(homes[r]["has_nights"] for r in ev))
    out["first_tank_factor"] = dict(zip(("p10", "p25", "median", "p75", "p90"), (float(x) for x in np.percentile(
        [homes[r]["true_first"][0] / homes[r]["rated"][homes[r]["s0"]] for r in ev], [10, 25, 50, 75, 90]))))
    out["menu"] = a.menu
    out["seconds"] = time.perf_counter() - t0
    d = RUNS / run
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.json").write_text(json.dumps(out, indent=2))
    V = out["valuation_check"]
    text = report(out) + (
        f"\n\nscored homes whose record ever shows an idle night: {out['scored_homes_with_idle_nights']} of {out['homes_scored']}; "
        f"first tank's leak over the limit, p10/p25/median/p75/p90: "
        + "/".join(f"{out['first_tank_factor'][k]:.2f}" for k in ("p10", "p25", "median", "p75", "p90"))
        + f"\nvaluation check ({V['cases']} cases): the gain from restoring priced as used and as an operator would reckon it differ by "
        f"A$ {V['median_abs_difference']:.2f} at the median (p90 {V['p90_abs_difference']:.2f}; median gain {V['median_abs_gain']:.1f}); "
        f"the answer to 'worth its annuity' changes in {V['answers_changed']} of {V['answers']} ({100 * V['share_changed']:.2f}%)")
    (d / "report.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"\n[x14] {out['seconds']:.0f} s, written to {d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
