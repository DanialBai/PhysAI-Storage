#!/usr/bin/env python3
"""X08 (E2b, E2c) --- the ladder again, with three things changed.

1. WHAT A PACK EARNS is the bill of a controller that cannot see ahead
   (x07_causal), not the optimum of the dispatch programme. The operator's
   quote is still the programme's optimum for an as-new pack.

2. HOW A RULE DECIDES. Every rule now plans over the rest of the horizon by
   the same dynamic programme: keep, buy one of four sizes, or retire, each
   year, with a purchase committing ten years of annuity. Rules differ only in
   the saving they BELIEVE a pack of a given size and age will make. Version 1
   compared five-year averages, which replaces too early and so put a bias of
   the rule itself into the score.

3. WHAT THE OPERATOR CAN SEE OF THE SITE. A view is the profile the operator
   holds for each year once the pack is in. Everything else is the same in
   every view: the quote is the programme's optimum on that profile, and

       shortfall of a settlement = the year's real bill
                                   - the bill the operator's quote said an
                                     as-new pack would leave that year.

   metered   the year's own hourly profile. The quote is exact; the shortfall
             is the pack's and the controller's.
   monthly   the survey year's profile, scaled month by month to the year's
             known totals of consumption and generation (x10_views).
   annual    the same with one total of each a year (x10_views).
   billed    the survey year's profile, never updated: the operator sees the
             bill and nothing else. The shortfall then contains whatever the
             household did since.

   E2b ran the two extremes, metered and billed, and they remain the default.
   E2c adds the two between:
       --regimes metered monthly annual billed   (written to x08_views)
   and, as a robustness check, monthly_strict and annual_strict: the same
   views in which no rule may learn from a year the world happens to let the
   operator rebuild exactly (see STRICT below).

THE RULES (the same in every view)
    base        the quote, for a pack of any age
    own         the quote less a shortfall extrapolated from this home's own
                settlements: a level and a slope in age
    own_level   the same without the slope: the mean shortfall so far, as a
                share of the quote. ADDED WITH E2c, before the two new views
                were scored, as the cautious way to read one home's record.
                In the metered and billed views it came after their results
                were known.
    fleet       the quote less a shortfall learned from the pool's settlements,
                not extrapolated past the oldest pack in the record
    fleet_own   the fleet's curve plus this home's own deviation from it, a
                level and a slope, shrunk towards zero. How hard it is shrunk
                is chosen each year from the pool alone, by asking which
                setting would have predicted each pool home's latest settlement
                best. This is the fleet telling a site how far to trust itself.
    nom90..60   a supplied straight-line fade curve
    sensor      told its own pack's true capacity today
    sensor_law  told the true fade law of every pack, but not its efficiency
    truth       told the true condition of every pack at every age; forecasts
                the future from the same profile as the other rules of the view
    Beside them, never a rule: the ORACLE, with full information and the whole
    future known, by backward induction.

TWO SCORES
    closed loop   what a rule nets from the year after installation to the
                  horizon, living with its own choices; reported as the value
                  lost to the oracle and to `truth`
    one step      holding the first pack throughout, the value lost by the
                  rule's action this year if everything afterwards were done
                  by the oracle

ONE EVALUATION FOR EVERY EMBODIMENT WHOSE HIDDEN CONDITION IS A LAW OF AGE
    Nothing above is about lithium. What a home's record must supply is listed
    in home_data(); an embodiment enters through four entries of it:
        cap     what a purchase is charged on, by size of the menu
        state   the share of its as-new channel an asset of each size keeps at
                each age (capacity for a pack, round trip for a hydrogen unit)
        kind    how the operator's quote depends on that share (at_state)
        floor   below which the share is not modelled
    The battery's record is built here; the hydrogen world's in
    x18_h2_evaluate.py, which then calls evaluate() below. The supplied curves
    nom90..60 say the same thing of either: the share kept after ten years.

SPLITS
    By default the world's reserved homes are scored and the rest are the pool
    (the E2b and E2c records). With --folds K every home is scored once, with
    the homes of the other folds as its pool. A conclusion about a rule that
    learns from the fleet is drawn from the folds.

Writes data/runs/<run>/summary.json and report.txt.
Run:  conda run --no-capture-output -n fleet python src/x08_evaluate.py [--jobs 12] [--regimes ...] [--folds K] [--run NAME]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib

import numpy as np

import xladder as ladder
from x05_world import CRF, PACKS, PATTERN, PRICES, SIZES, SOH_FLOOR, T_YEARS, World
from xladder import ANNUITY_YEARS, KEEP, RETIRE
from xcommon import RUNS

REF_PRICE = 300
RIDGE = 1.0
NS = len(SIZES)
A = T_YEARS
SZ = np.array(SIZES)
G = np.array((0.0,) + SIZES)
VIEWS = ("metered", "monthly", "annual", "billed")           # from the most seen to the least
E2B_REGIMES = ("metered", "billed")
RECONSTRUCTED = ("monthly", "annual")                        # views whose profiles come from x10
# A robustness variant of each reconstructed view. The world replays three metered years, so a year that
# replays the survey year's own metered year is rebuilt exactly, which no real operator enjoys. In the
# strict variant no rule learns anything from such a year: its settlement enters neither a home's own
# record nor the fleet's. Forecasts are unchanged.
STRICT = {"monthly_strict": "monthly", "annual_strict": "annual"}
NOMINAL = {"nom90": 0.90, "nom80": 0.80, "nom70": 0.70, "nom60": 0.60}
E2B_RULES = ("base", "own", "fleet", "fleet_median", "fleet_own") + tuple(NOMINAL) + ("sensor", "sensor_law", "truth")
RULES = ("base", "own", "own_level", "fleet", "fleet_median", "fleet_own") + tuple(NOMINAL) + ("sensor", "sensor_law", "truth")
CONTRASTS = (("own", "base"), ("fleet", "base"), ("fleet", "own"), ("fleet_own", "own"), ("fleet_own", "fleet"),
             ("own_level", "own"), ("fleet", "own_level"), ("fleet", "nom80"), ("fleet", "nom70"),
             ("fleet", "sensor_law"), ("fleet_own", "sensor_law"), ("own", "sensor_law"),
             ("fleet_own", "base"), ("sensor_law", "base"), ("nom70", "base"), ("nom80", "base"),
             # added with the hydrogen world, before it was scored: a sensor that reads only today's condition
             ("fleet_own", "sensor"), ("fleet", "sensor"), ("own", "sensor"), ("sensor", "base"), ("nom90", "base"))
BANDS = (("young", 1, 5), ("middle", 6, 10), ("old", 11, 15))
SHRINK = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, np.inf)     # candidate weights of the fleet against a home's own record
AGE_UNIT = 5.0


# ------------------------------------------------------------------ one home
def home_data(V, C, Q, r, X=None, regimes=E2B_REGIMES):
    """Everything about home row r that the evaluation reads.

    view[regime] holds what the operator of that view believes of each year:
        j0[year]               the bill without a pack
        sq[year, size]         the as-new quote
        sgrid[year, capacity]  the quote against usable capacity (zero capacity saves nothing)
        tr[year, size, age]    what a pack in its true condition would save on that profile
    The real bill of the pack held, jc[year, size, age], is the same in every view.
    """
    j0 = V["j0"][r]
    inst = int(V["install"][r])
    survey = max(inst - 1, 0)
    sq = j0[:, None] - V["jb"][r]                               # the programme's as-new quote, by year
    n60 = PACKS[str(V["pack"][r])][2]
    soh = np.array([[max(SOH_FLOOR, 1.0 - 0.40 * V["kappa"][r] * a * V["efc"][r, si] / n60)
                     for a in range(A)] for si in range(NS)])
    b0 = int(np.argmax(sq[survey] - REF_PRICE * CRF * SZ))
    zero = np.zeros((T_YEARS, 1))
    sgrid = np.concatenate([zero, j0[:, None] - Q["jg"][r]], axis=1)
    jc = C["jc"][r]
    tr = j0[:, None, None] - jc
    view = {}
    for regime in regimes:
        if regime == "metered":
            view[regime] = dict(j0=j0, sq=sq, sgrid=sgrid, tr=tr)
        elif regime == "billed":                                # every year is the survey year
            hold = lambda x: np.repeat(x[survey][None], T_YEARS, axis=0)
            view[regime] = dict(j0=hold(j0), sq=hold(sq), sgrid=hold(sgrid), tr=hold(tr))
        else:
            src = STRICT.get(regime, regime)
            menu = [int(np.where(np.isclose(X["grid"], s))[0][0]) for s in SIZES]
            xj0, xjg = X[f"j0_{src}"][r], X[f"jg_{src}"][r]
            view[regime] = dict(j0=xj0, sq=xj0[:, None] - xjg[:, menu],
                                sgrid=np.concatenate([zero, xj0[:, None] - xjg], axis=1),
                                tr=xj0[:, None, None] - X[f"jc_{src}"][r])
    pat = np.array(PATTERN)
    return dict(row=int(r), inst=inst, survey=survey, j0=j0, jc=jc, state=soh, b0=b0,
                cgrid=np.concatenate([[0.0], Q["grid"]]), view=view, replay=pat == pat[survey],
                kind="capacity", cap=SZ, crf=CRF, floor=SOH_FLOOR)


def at_state(hm, v, q, state, size=None):
    """The operator's quote on year q's profile for assets in a given condition.

    `state` is the share of its as-new channel an asset keeps. With `size` it is the condition of
    one asset of that size (a number, or a run of years); without, state[size, k] for every size.
        capacity     the quote depends on usable capacity alone, so one curve, against capacity,
                     serves every size (sgrid[year, capacity])
        efficiency   one curve for each size, against the share kept (sgrid[year, size, share])
    """
    cap, x, y = hm["cap"], hm["cgrid"], v["sgrid"][q]
    if hm["kind"] == "capacity":
        return np.interp((cap[:, None] if size is None else cap[size]) * state, x, y)
    if size is not None:
        return np.interp(state, x, y[size])
    state = np.broadcast_to(state, (len(cap), np.shape(state)[-1]))
    return np.stack([np.interp(state[si], x, y[si]) for si in range(len(cap))])


def settlement(regime, hm, s, b, a):
    """(quoted as-new saving, age, shortfall) for the pack held in year s."""
    v = hm["view"][regime]
    S = v["sq"][s, b]
    return S, a, S - (v["j0"][s] - hm["jc"][s, b, a])


def seen(regime, hm, s):
    """Does the settlement of year s enter the records? Always, except in a strict view for a year
    that replays the survey year's own metered year."""
    return not (regime in STRICT and hm["replay"][s])


# ------------------------------------------------------------------ learning
def phi(S, a):
    S, a = np.asarray(S, dtype=float), np.asarray(a, dtype=float)
    S, a = np.broadcast_arrays(S, a)
    return np.stack([S, S * a, S * a * a, a, a * a], axis=-1)


def ridge(X, y, lam=RIDGE):
    sd = X.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = X / sd
    return np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ y) / sd


def median_fit(X, y, lam=RIDGE, iters=40, floor=1e-3):
    """The same linear form fitted to the typical settlement instead of the mean one:
    least absolute deviations by reweighting. ADDED AFTER THE FIRST RUN, when the
    least-squares fleet curve was seen to fail on billed settlements; exploratory."""
    sd = X.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = X / sd
    eye = lam * np.eye(Z.shape[1])
    b = np.linalg.solve(Z.T @ Z + eye, Z.T @ y)
    scale = float(np.std(y)) + 1e-9
    for _ in range(iters):
        wt = 1.0 / np.maximum(np.abs(y - Z @ b) / scale, floor)
        b = np.linalg.solve(Z.T @ (Z * wt[:, None]) + eye, Z.T @ (wt * y))
    return b / sd


def fleet_curve(model, S, a, key="w"):
    return phi(S, np.minimum(a, model["amax"])) @ model[key]


def own_deviation(model, records, lam):
    """Level and slope of this home's shortfall around the fleet's curve, shrunk."""
    if not records or not np.isfinite(lam):
        return np.zeros(2)
    S = np.array([r[0] for r in records])
    a = np.array([r[1] for r in records], dtype=float)
    d = np.array([r[2] for r in records])
    res = (d - fleet_curve(model, S, a)) / S
    X = np.column_stack([np.ones_like(a), np.minimum(a, model["amax"]) / AGE_UNIT])
    return np.linalg.solve(X.T @ X + lam * np.eye(2), X.T @ res)


def own_only(records):
    """Level and slope of this home's shortfall as a share of the quote, nothing else."""
    if not records:
        return 0.0, 0.0
    a = np.array([r[1] for r in records], dtype=float)
    y = np.array([r[2] / r[0] for r in records])
    if len(records) == 1 or np.ptp(a) == 0:
        return float(y.mean()), 0.0
    beta, g = np.polyfit(a, y, 1)
    return float(g), float(beta)


def own_level(records):
    """Mean shortfall of this home so far, as a share of the quote."""
    return float(np.mean([r[2] / r[0] for r in records])) if records else 0.0


def fit_fleet(logs):
    """logs: regime -> list over pool homes of that home's settlements [(year, S, a, D)].
    Returns regime -> {decision year: model}."""
    out = {}
    for regime, per_home in logs.items():
        models = {}
        for t in range(1, T_YEARS):
            rec = np.array([x for h in per_home for x in h if x[0] <= t - 1])
            if len(rec) < 15:
                continue
            X = phi(rec[:, 1], rec[:, 2])
            m = dict(w=ridge(X, rec[:, 3]), w_med=median_fit(X, rec[:, 3]),
                     amax=float(rec[:, 2].max()), n=int(len(rec)))
            # how far should a home trust its own record? ask the pool
            err = np.zeros(len(SHRINK))
            cnt = 0
            for h in per_home:
                mine = [(S, a, d) for (s, S, a, d) in h if s <= t - 1]
                if len(mine) < 2:
                    continue
                past, (S, a, d) = mine[:-1], mine[-1]
                x = np.array([1.0, min(a, m["amax"]) / AGE_UNIT])
                target = (d - fleet_curve(m, S, a)) / S
                for k, lam in enumerate(SHRINK):
                    err[k] += (target - own_deviation(m, past, lam) @ x) ** 2
                cnt += 1
            m["lam"] = float(SHRINK[int(np.argmin(err))]) if cnt >= 10 else float("inf")
            m["asked"] = cnt                                    # pool homes with a record long enough to ask
            models[t] = m
        out[regime] = models
    return out


# ------------------------------------------------------------------ beliefs and plans
def beliefs(rule, regime, hm, t, b, a0, own, model):
    """What `rule` believes a pack will save. Returns
    Rn[size, age] for a pack bought from now on, and Rk[k] for the pack held, k years ahead."""
    K = T_YEARS - t
    v = hm["view"][regime]
    q = t - 1                                                  # the last year the operator has anything for
    Sq = v["sq"][q]
    ages = np.arange(K, dtype=float)
    held = None if b is None else a0 + ages
    state = hm["state"]                                        # the share each asset really keeps, by size and age

    if rule in NOMINAL:
        line = lambda a: np.maximum(hm["floor"], 1.0 - (1.0 - NOMINAL[rule]) * a / 10.0)
        Rn = at_state(hm, v, q, line(ages)[None, :])
        Rk = None if b is None else at_state(hm, v, q, line(held), b)
    elif rule == "sensor":
        Rn = np.repeat(Sq[:, None], K, axis=1)
        Rk = None if b is None else np.full(K, float(at_state(hm, v, q, state[b, a0], b)))
    elif rule == "sensor_law":
        Rn = at_state(hm, v, q, state[:, :K])
        Rk = None if b is None else at_state(hm, v, q, state[b, a0:a0 + K], b)
    elif rule == "truth":
        Rn = v["tr"][q][:, :K]
        Rk = None if b is None else v["tr"][q, b, a0:a0 + K]
    else:
        if rule == "base" or (rule in ("fleet", "fleet_median", "fleet_own") and model is None):
            short = lambda S, a: np.zeros(np.broadcast(S, a).shape)
        elif rule == "own":
            g, beta = own_only(own)
            short = lambda S, a: S * np.clip(g + beta * a, -1.0, 1.0)
        elif rule == "own_level":
            g = float(np.clip(own_level(own), -1.0, 1.0))
            short = lambda S, a: S * g + 0.0 * a
        elif rule == "fleet":
            short = lambda S, a: fleet_curve(model, S, a)
        elif rule == "fleet_median":
            short = lambda S, a: fleet_curve(model, S, a, "w_med")
        else:
            dev = own_deviation(model, own, model["lam"])
            short = lambda S, a: fleet_curve(model, S, a) + S * (dev[0] + dev[1] * np.minimum(a, model["amax"]) / AGE_UNIT)
        Rn = np.maximum(Sq[:, None] - short(Sq[:, None], ages[None, :]), 0.0)
        Rk = None if b is None else np.maximum(Sq[b] - short(Sq[b], held), 0.0)
    Rn = np.asarray(Rn, dtype=float)
    Rk = None if Rk is None else np.asarray(Rk, dtype=float)
    if not np.isfinite(Rn).all() or (Rk is not None and not np.isfinite(Rk).all()):
        raise FloatingPointError(f"belief of {rule} in the {regime} view is not finite (home row {hm['row']}, year {t})")
    return Rn, Rk


def plan(Rn, Rk, price, hm):
    """First action of the plan that maximises believed net value to the horizon (xladder.plan)."""
    return ladder.plan(Rn, Rk, price, hm["cap"], hm["crf"])


def oracle(hm, price):
    """Full information, whole future known. Tables of value before acting in year t."""
    return ladder.oracle(hm["j0"][:, None, None] - hm["jc"], price, hm["cap"], hm["crf"])


def q_star(tab, t, b, a0, action, price, hm):
    return ladder.q_star(tab, t, b, a0, action, price, hm["cap"], hm["crf"])



# ------------------------------------------------------------------ scoring one home
def score_home(hm, models, prices, regimes=E2B_REGIMES, rules=RULES):
    inst, b0 = hm["inst"], hm["b0"]
    cap, crf = hm["cap"], hm["crf"]
    years = T_YEARS - inst - 1
    step, loop = [], []
    if years <= 0:
        return step, loop
    tabs = {p: oracle(hm, p) for p in prices}
    for regime in regimes:
        mods = models[regime]
        # ---- one step, holding the first pack
        own = [settlement(regime, hm, inst, b0, 0)] if seen(regime, hm, inst) else []
        for t in range(inst + 1, T_YEARS):
            a0 = t - inst
            bel = {rule: beliefs(rule, regime, hm, t, b0, a0, own, mods.get(t)) for rule in rules}
            for p in prices:
                tab = tabs[p]
                vbest = float(tab[1][t][b0, a0])
                rec = dict(h=hm["row"], t=t, age=a0, price=p, regime=regime, vbest=vbest)
                for rule in rules:
                    act = plan(*bel[rule], p, hm)
                    rec[rule] = vbest - q_star(tab, t, b0, a0, act, p, hm)
                    rec["k_" + rule] = act == KEEP
                rec["k_oracle"] = abs(q_star(tab, t, b0, a0, KEEP, p, hm) - vbest) < 1e-9
                step.append(rec)
            if seen(regime, hm, t):
                own.append(settlement(regime, hm, t, b0, a0))
        # ---- closed loop
        for p in prices:
            rec = dict(h=hm["row"], price=p, regime=regime, years=years,
                       oracle=float(tabs[p][1][inst + 1][b0, 1]) / years)
            for rule in rules:
                b, tb = b0, inst
                own = [settlement(regime, hm, inst, b0, 0)] if seen(regime, hm, inst) else []
                net, buys, nbuy = 0.0, [], 0
                for t in range(inst + 1, T_YEARS):
                    a0 = None if b is None else t - tb
                    act = plan(*beliefs(rule, regime, hm, t, b, a0, own, mods.get(t)), p, hm)
                    if act == RETIRE:
                        b = None
                    elif act != KEEP:
                        b, tb = int(act), t
                        buys.append((t, cap[b]))
                        nbuy += 1
                    if b is not None:
                        age = t - tb
                        net += hm["j0"][t] - hm["jc"][t, b, age]
                        if seen(regime, hm, t):
                            own.append(settlement(regime, hm, t, b, age))
                    net -= sum(p * crf * kwh for tj, kwh in buys if t - tj < ANNUITY_YEARS)
                rec[rule] = net / years
                rec["n_" + rule] = nbuy
            loop.append(rec)
    return step, loop


# ------------------------------------------------------------------ summaries
clustered, rank_corr = ladder.clustered, ladder.rank_corr


def what_a_settlement_shows(logs, regimes, replay=None):
    """How much of what a settlement shows is about the pack. Pool settlements of packs at least a
    year old; the metered view's shortfall is the pack's and the controller's, and is the reference.
    `replay` flags, record by record, the years that replay the survey year's own metered year: a
    reconstructed view rebuilds those exactly, so its spread is also given without them."""
    out = {}
    if "metered" not in logs:
        return out
    ref = np.array([x for h in logs["metered"] for x in h])
    keep = ref[:, 2] >= 1
    age = ref[:, 2].astype(int)
    pack = ref[:, 3] / ref[:, 1]
    true_share = pack[keep]
    other = np.ones(len(ref), bool) if replay is None else ~np.array([x for h in replay for x in h], dtype=bool)
    mad = lambda x: float(1.4826 * np.median(np.abs(x - np.median(x))))
    for regime in regimes:
        if regime in STRICT:                                    # the same settlements as its parent view, fewer of them
            continue
        rec = np.array([x for h in logs[regime] for x in h])
        site = rec[:, 3] / rec[:, 1] - pack                     # what the settlement shows beyond the pack
        shown, noise = (rec[:, 3] / rec[:, 1])[keep], site[keep]
        by_age = {}
        for a in range(A):
            m = age == a
            if m.sum() >= 5:
                by_age[str(a)] = dict(n=int(m.sum()), pack_median=float(np.median(pack[m])), pack_sd=float(pack[m].std()),
                                      site_mean=float(site[m].mean()), site_median=float(np.median(site[m])),
                                      site_sd=float(site[m].std()), site_robust_sd=mad(site[m]))
                mo = m & other
                if mo.sum() >= 5:                               # years that are not a replay of the survey year
                    by_age[str(a)].update(n_other=int(mo.sum()), site_mean_other=float(site[mo].mean()),
                                          site_sd_other=float(site[mo].std()), site_robust_sd_other=mad(site[mo]))
        ko = keep & other
        out[regime] = dict(
            n=int(keep.sum()),
            sd_of_pack_part=float(true_share.std()), sd_of_site_part=float(noise.std()),
            robust_sd_of_site_part=mad(noise),
            n_other=int(ko.sum()), sd_of_site_part_other=float(site[ko].std()),
            robust_sd_of_site_part_other=mad(site[ko]),
            correlation_with_pack_part=float(np.corrcoef(shown, true_share)[0, 1]),
            rank_correlation_with_pack_part=rank_corr(shown, true_share), by_age=by_age)
    return out


def summarise(step, loop, models, logs, prices, n_ev, n_pool, regimes=E2B_REGIMES, rules=RULES, replay=None, legacy=True):
    # Resamples. Everything E2b reported draws from one stream, in E2b's order, so those intervals are
    # reproduced digit for digit whatever is added. Every other statistic has a generator of its own,
    # seeded from its name, so adding or dropping one never moves another. `legacy` keeps the single
    # stream for E2b's cells; a run that is not the battery's reserved split passes False and every
    # statistic is keyed.
    rng_main = np.random.default_rng(20261113)
    keyed = lambda *names: np.random.default_rng([20261113, zlib.crc32("|".join(str(n) for n in names).encode())])
    stream = lambda regime, rule, *tag: (rng_main if (legacy and regime in E2B_REGIMES and rule in E2B_RULES)
                                         else keyed(regime, rule, *tag))
    out = dict(rules=list(rules), regimes=list(regimes), prices=list(prices),
               homes_scored=n_ev, homes_pool=n_pool, one_step={}, closed_loop={}, learning={},
               contrasts={}, what_a_settlement_shows=what_a_settlement_shows(logs, regimes, replay))
    for regime in regimes:
        rec = np.array([x for h in logs[regime] for x in h])
        share = rec[:, 3] / rec[:, 1]
        byage = {}
        for a in range(A):
            m = rec[:, 2] == a
            if m.sum() >= 5:
                byage[str(a)] = dict(n=int(m.sum()), median=float(np.median(share[m])),
                                     p10=float(np.percentile(share[m], 10)), p90=float(np.percentile(share[m], 90)))
        out["learning"][regime] = dict(
            settlements=int(len(rec)), shortfall_share_by_age=byage,
            trust_in_own_record={str(t): (None if not np.isfinite(m["lam"]) else m["lam"])
                                 for t, m in models[regime].items()},
            trust_homes_asked={str(t): int(m["asked"]) for t, m in models[regime].items()},
            last_weights=([float(x) for x in models[regime][max(models[regime])]["w"]] if models[regime] else []))
        for key in [str(p) for p in prices] + ["all"]:
            sel = [r for r in step if r["regime"] == regime and (key == "all" or r["price"] == int(key))]
            hid = np.array([r["h"] for r in sel])
            one = np.ones(len(sel))
            d = dict(n=len(sel), value=float(np.mean([r["vbest"] for r in sel])),
                     oracle_keep=float(np.mean([r["k_oracle"] for r in sel])))
            for rule in rules:
                m, ci = clustered(np.array([r[rule] for r in sel]), one, hid, stream(regime, rule, key, "step"))
                d[rule] = dict(regret=m, ci95=ci, keep=float(np.mean([r["k_" + rule] for r in sel])))
            out["one_step"][f"{regime}_{key}"] = d
            if key == "all":
                for name, lo, hi in BANDS:
                    sb = [r for r in sel if lo <= r["age"] <= hi]
                    out["one_step"][f"{regime}_all_{name}"] = dict(
                        n=len(sb), **{rule: float(np.mean([r[rule] for r in sb])) for rule in rules})

            sel = [r for r in loop if r["regime"] == regime and (key == "all" or r["price"] == int(key))]
            hid = np.array([r["h"] for r in sel])
            w = np.array([r["years"] for r in sel], dtype=float)
            orc = np.array([r["oracle"] for r in sel])
            tru = np.array([r["truth"] for r in sel])
            d = dict(n=len(sel), oracle_net=float(np.average(orc, weights=w)))
            for rule in rules:
                v = np.array([r[rule] for r in sel])
                m, ci = clustered(orc - v, w, hid, stream(regime, rule, key, "oracle"))
                m2, ci2 = clustered(tru - v, w, hid, stream(regime, rule, key, "truth"))
                d[rule] = dict(lost_to_oracle=m, ci95=ci, lost_to_truth=m2, ci95_truth=ci2,
                               buys=float(np.mean([r["n_" + rule] for r in sel])))
            out["closed_loop"][f"{regime}_{key}"] = d
            if key == "all":                                    # paired: how much more the first rule nets than the second
                con = {}
                for a_, b_ in CONTRASTS:
                    if a_ in rules and b_ in rules:
                        diff = np.array([r[a_] - r[b_] for r in sel])
                        m, ci = clustered(diff, w, hid, keyed("pair", regime, a_, b_))
                        con[f"{a_}_minus_{b_}"] = dict(gain=m, ci95=ci)
                out["contrasts"][regime] = con

    # ---- one step, by age of the pack held: paired, how much less the first rule loses than the second
    out["band_contrasts"] = {}
    for regime in regimes:
        sel = [r for r in step if r["regime"] == regime]
        out["band_contrasts"][regime] = {}
        for name, lo, hi in BANDS:
            sb = [r for r in sel if lo <= r["age"] <= hi]
            hid = np.array([r["h"] for r in sb])
            one = np.ones(len(sb))
            con = {}
            for a_, b_ in CONTRASTS:
                if a_ in rules and b_ in rules:
                    m, ci = clustered(np.array([r[b_] - r[a_] for r in sb]), one, hid,
                                      keyed("band", regime, name, a_, b_))
                    con[f"{a_}_minus_{b_}"] = dict(gain=m, ci95=ci)
            out["band_contrasts"][regime][name] = con

    # ---- the same rule seeing less: its net value in a view, less its net value in the metered view (paired)
    out["across_views"] = {}
    if "metered" in regimes:
        ref = [r for r in loop if r["regime"] == "metered"]
        key = [(r["h"], r["price"]) for r in ref]
        hid = np.array([r["h"] for r in ref])
        w = np.array([r["years"] for r in ref], dtype=float)
        for regime in regimes:
            if regime == "metered":
                continue
            sel = [r for r in loop if r["regime"] == regime]
            assert [(r["h"], r["price"]) for r in sel] == key
            con = {}
            for rule in rules:
                m, ci = clustered(np.array([a_[rule] - b_[rule] for a_, b_ in zip(sel, ref)]), w, hid,
                                  keyed("across", regime, rule))
                con[rule] = dict(gain=m, ci95=ci)
            out["across_views"][regime] = con
    return out


def report(out):
    lines = []
    P = lines.append
    regimes, rules = out["regimes"], out["rules"]
    noun = out.get("asset", "pack")                             # what the embodiment calls one asset
    P(f"scored homes {out['homes_scored']}, pool {out['homes_pool']}"
      + (f" (first of {out['folds']} folds)" if out.get("folds") else "")
      + "; A$ per home per year; 95% intervals clustered by home")
    for regime in regimes:
        L = out["learning"][regime]
        P(f"\n===== {regime.upper()} =====")
        P(f"pool settlements {L['settlements']}; shortfall as a share of the quote, by age of {noun} "
          "(median, p10 to p90):")
        P("   " + "  ".join(f"age {a}: {100 * v['median']:.1f}% ({100 * v['p10']:.0f} to {100 * v['p90']:.0f})"
                            for a, v in L["shortfall_share_by_age"].items() if a in ("0", "1", "3", "5", "10", "15")))
        tr = L["trust_in_own_record"]
        P("   weight of the fleet against a home's own record, chosen from the pool, by decision year: "
          + "  ".join(f"{t}:{'fleet only' if v is None else v}" for t, v in tr.items() if int(t) in (3, 5, 8, 11, 15)))
        P("\nCLOSED LOOP, value lost to the oracle")
        P(f"{'price':>6}{'oracle':>8}" + "".join(f"{r:>13}" for r in rules))
        for key in [str(p) for p in out["prices"]] + ["all"]:
            c = out["closed_loop"][f"{regime}_{key}"]
            P(f"{key:>6}{c['oracle_net']:>8.0f}" + "".join(f"{c[r]['lost_to_oracle']:>13.2f}" for r in rules))
        c = out["closed_loop"][f"{regime}_all"]
        P("   all prices, with intervals: " + "  ".join(
            f"{r} {c[r]['lost_to_oracle']:.2f} [{c[r]['ci95'][0]:.2f},{c[r]['ci95'][1]:.2f}]" for r in rules))
        P(f"   lost to `truth` (what not knowing the {noun}'s condition costs): " + "  ".join(
            f"{r} {c[r]['lost_to_truth']:+.2f} [{c[r]['ci95_truth'][0]:+.2f},{c[r]['ci95_truth'][1]:+.2f}]"
            for r in rules if r != "truth"))
        P("   purchases per home: " + "  ".join(f"{r} {c[r]['buys']:.2f}" for r in rules))
        P("   paired, how much more the first nets than the second: " + "  ".join(
            f"{k.replace('_minus_', ' - ')} {v['gain']:+.2f} [{v['ci95'][0]:+.2f},{v['ci95'][1]:+.2f}]"
            for k, v in out["contrasts"][regime].items()))
        P("\nONE STEP, value lost by this year's action if the oracle did the rest; keep* is how often the oracle keeps")
        P(f"{'price':>6}{'n':>7}{'keep*':>7}" + "".join(f"{r:>13}" for r in rules))
        for key in [str(p) for p in out["prices"]] + ["all"]:
            c = out["one_step"][f"{regime}_{key}"]
            P(f"{key:>6}{c['n']:>7}{100 * c['oracle_keep']:>6.0f}%" + "".join(f"{c[r]['regret']:>13.2f}" for r in rules))
        c = out["one_step"][f"{regime}_all"]
        P("   all prices, with intervals: " + "  ".join(
            f"{r} {c[r]['regret']:.2f} [{c[r]['ci95'][0]:.2f},{c[r]['ci95'][1]:.2f}]" for r in rules))
        P("   keep share: " + "  ".join(f"{r} {100 * c[r]['keep']:.0f}%" for r in rules)
          + f"  oracle {100 * c['oracle_keep']:.0f}%")
        for name, _, _ in BANDS:
            b = out["one_step"][f"{regime}_all_{name}"]
            P(f"{name:>6}{b['n']:>7}{'':>7}" + "".join(f"{b[r]:>13.2f}" for r in rules))
        for name, _, _ in BANDS:
            P(f"   {name} {noun}s, paired, how much less the first loses than the second: " + "  ".join(
                f"{k.replace('_minus_', ' - ')} {v['gain']:+.2f} [{v['ci95'][0]:+.2f},{v['ci95'][1]:+.2f}]"
                for k, v in out["band_contrasts"][regime][name].items()))

    # ---- the views side by side
    P("\n===== THE VIEWS SIDE BY SIDE (closed loop, all prices) =====")
    P("value lost to `truth` of the same view; in brackets the share of `base`'s loss removed")
    P(f"{'rule':>14}" + "".join(f"{g:>20}" for g in regimes))
    for r in rules:
        if r == "truth":
            continue
        cells = []
        for g in regimes:
            c = out["closed_loop"][f"{g}_all"]
            base = c["base"]["lost_to_truth"]
            cells.append(f"{c[r]['lost_to_truth']:+8.2f} ({100 * (1 - c[r]['lost_to_truth'] / base):+5.0f}%)")
        P(f"{r:>14}" + "".join(f"{x:>20}" for x in cells))
    P(f"{'truth to oracle':>14}" + "".join(
        f"{out['closed_loop'][f'{g}_all']['truth']['lost_to_oracle']:>20.2f}" for g in regimes))
    P("\nvalue lost to the ORACLE, the same reference in every view")
    P(f"{'rule':>14}" + "".join(f"{g:>20}" for g in regimes))
    for r in rules:
        P(f"{r:>14}" + "".join(
            f"{out['closed_loop'][f'{g}_all'][r]['lost_to_oracle']:>20.2f}" for g in regimes))
    if out["across_views"]:
        P("\nthe same rule seeing less: net value in the view less net value when metered (paired)")
        cols = list(out["across_views"])
        P(f"{'rule':>14}" + "".join(f"{g:>26}" for g in cols))
        for r in rules:
            P(f"{r:>14}" + "".join(
                f"{out['across_views'][g][r]['gain']:>+10.2f} [{out['across_views'][g][r]['ci95'][0]:+6.2f},"
                f"{out['across_views'][g][r]['ci95'][1]:+6.2f}]" for g in cols))
    W = out["what_a_settlement_shows"]
    if W:
        shown = [g for g in regimes if g in W]
        P(f"\nwhat a settlement shows (pool, {noun}s a year old or more), as a share of the quote:")
        P(f"{'':>14}" + "".join(f"{g:>20}" for g in shown))
        for key, label in (("sd_of_site_part", "site part, sd"), ("robust_sd_of_site_part", "site part, robust"),
                           ("sd_of_site_part_other", "sd, not replay"),
                           ("robust_sd_of_site_part_other", "robust, not replay"),
                           ("correlation_with_pack_part", f"corr with {noun}"),
                           ("rank_correlation_with_pack_part", "rank corr")):
            P(f"{label:>18}" + "".join(f"{W[g][key]:>20.3f}" for g in shown))
        P(f"   the {noun}'s own part has a standard deviation of {W[shown[0]]['sd_of_pack_part']:.3f}; "
          "`not replay` leaves out years that replay the survey year's own metered year")
        for g in shown:
            if g == "metered":
                continue
            P(f"   {g}, by age ({noun} part median; site part mean, sd, robust sd; % of the quote): " + "  ".join(
                f"{a}: {100 * v['pack_median']:.1f}; {100 * v['site_mean']:+.1f}, {100 * v['site_sd']:.1f}, "
                f"{100 * v['site_robust_sd']:.1f}" for a, v in W[g]["by_age"].items() if a in ("1", "3", "5", "10", "15")))
    return "\n".join(lines)


def splits_of(order_rows, reserved_rows, pool_rows, folds=0, limit=0):
    """[(rows scored, rows of their pool)]. folds = 0: the world's reserved homes against its pool.
    folds = K > 1: the world's fixed order of homes dealt into K folds, each scored against the rest."""
    if folds > 1:
        fold_of = {r: k % folds for k, r in enumerate(order_rows)}
        out = [([r for r in order_rows if fold_of[r] == k], [r for r in order_rows if fold_of[r] != k]) for k in range(folds)]
    else:
        out = [(list(reserved_rows), list(pool_rows))]
    return [(e[:limit], p_) for e, p_ in out] if limit else out


def evaluate(homes, splits, regimes, prices, jobs=12, legacy=False, tag="x08"):
    """Score every split and summarise. The pool's factual record is one settlement per home per year,
    for the asset it holds; pool homes keep the asset they started with, so the record does not depend
    on the rule being scored. With several splits the learning diagnostics describe the first."""
    from joblib import Parallel, delayed
    t0 = time.perf_counter()
    step, loop, first, n_ev = [], [], None, 0
    for k, (ev, pool) in enumerate(splits):
        logs = {regime: [[(s,) + settlement(regime, homes[r], s, homes[r]["b0"], s - homes[r]["inst"])
                          for s in range(homes[r]["inst"], T_YEARS) if seen(regime, homes[r], s)]
                         for r in pool] for regime in regimes}
        models = fit_fleet(logs)
        print(f"[{tag}] split {k + 1} of {len(splits)}: fleet models fitted, {time.perf_counter() - t0:.0f} s; scoring "
              f"{len(ev)} homes against a pool of {len(pool)} in the views {', '.join(regimes)}", flush=True)
        res = Parallel(n_jobs=jobs, backend="loky")(
            delayed(score_home)(homes[r], models, prices, regimes, RULES) for r in ev)
        step += [x for s, _ in res for x in s]
        loop += [x for _, l in res for x in l]
        n_ev += len(ev)
        if first is None:
            replay = [[bool(homes[r]["replay"][s]) for s in range(homes[r]["inst"], T_YEARS)] for r in pool]
            first = (models, logs, replay, len(pool))
    models, logs, replay, n_pool = first
    out = summarise(step, loop, models, logs, prices, n_ev, n_pool, regimes, RULES, replay, legacy)
    out["folds"] = len(splits) if len(splits) > 1 else 0
    return out


def write(out, run, tag="x08"):
    d = RUNS / run
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.json").write_text(json.dumps(out, indent=2))
    text = report(out)
    (d / "report.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"\n[{tag}] {out['seconds']:.0f} s, written to {d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--n-eval", type=int, default=199)
    ap.add_argument("--limit", type=int, default=0, help="score only the first N homes of each split (for testing)")
    ap.add_argument("--regimes", nargs="+", default=list(E2B_REGIMES), choices=VIEWS + tuple(STRICT),
                    help="views to score; list metered before billed")
    ap.add_argument("--folds", type=int, default=0,
                    help="0: the reserved homes against the pool (the E2b and E2c records). K > 1: every home is scored "
                         "once, with the homes of the other folds as its pool")
    ap.add_argument("--run", default=None, help="run name; x08_ladder for the two views of E2b, x08_views otherwise, "
                                                "with _foldsK appended when folded")
    a = ap.parse_args()
    regimes = tuple(a.regimes)
    run = a.run or (("x08_ladder" if regimes == E2B_REGIMES else "x08_views") + (f"_folds{a.folds}" if a.folds > 1 else ""))
    t0 = time.perf_counter()
    V = np.load(RUNS / "x05_battery" / "labels.npz", allow_pickle=False)
    C = np.load(RUNS / "x07_causal" / "labels.npz", allow_pickle=False)
    Q = np.load(RUNS / "x09_quote_grid" / "labels.npz", allow_pickle=False)
    assert np.array_equal(V["home_index"], C["home_index"]) and np.array_equal(V["home_index"], Q["home_index"])
    X = None
    if any(g in RECONSTRUCTED or g in STRICT for g in regimes):
        X = np.load(RUNS / "x10_views" / "labels.npz", allow_pickle=False)
        assert np.array_equal(V["home_index"], X["home_index"]) and np.allclose(X["grid"], Q["grid"])
        X = {k: X[k] for k in X.files}                           # read once, not once per home
    W = World()
    ev_i, pool_i = W.split(a.n_eval)
    row = {int(hi): k for k, hi in enumerate(V["home_index"])}
    ev = [row[int(i)] for i in ev_i]
    pool = [row[int(i)] for i in pool_i]
    splits = splits_of([row[int(i)] for i in W.order], ev, pool, a.folds, a.limit)
    homes = {r: home_data(V, C, Q, r, X, regimes) for r in ev + pool}
    out = evaluate(homes, splits, regimes, PRICES, a.jobs, legacy=a.folds <= 1)
    out["seconds"] = time.perf_counter() - t0
    write(out, run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
