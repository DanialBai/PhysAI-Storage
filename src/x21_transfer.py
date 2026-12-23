#!/usr/bin/env python3
"""X21 (E4, E5, E6) --- what one fleet's experience is worth to another embodiment.

THE QUESTION
    The ladder (x08, x18) scored what a site learns from its own settlements
    and from a fleet of its own kind. This is the last rung: a fleet of
    ANOTHER kind. Three worlds whose hidden condition is a law of age take
    turns as the target, with the other two as sources:

        battery   lithium-ion pack, the fade in capacity          (x05, x07, x09, x10)
        h2        hydrogen unit, the fade in round trip, 4.0      (x16, x17)
        h2fast    the same unit ageing 2.6 times as fast, 4.1     (x19)

    The sites are the same 299 homes in all three. The protocol was written
    down in analysis/WORLD_SPEC.md section 10 before anything here was scored;
    this header only restates it.

THE SOURCE
    A mature fleet: the source technology's whole record, sixteen years, of the
    homes that form the target's pool in the same fold. A scored home never
    enters a fit in any embodiment. (`--concurrent` gives the source only the
    years before each decision, as if both technologies had started together.)

WHAT IS HANDED OVER: three representations of one fleet's settlements (S the
as-new quote, a the age, D the shortfall)
    scalar     D ~ S (g + beta a): a level and a slope, as shares of the quote
    channel    D ~ c0 S + a sum_c r_c V_c, c in capacity, power, efficiency.
               V_c is what the operator's own model says the whole of channel c
               is worth at that site (x20): the parameter times the derivative
               of the bill. r_c is the share of the channel lost a year.
    verbatim   the fleet model of the ladder, weights and all, two of whose
               five terms are in dollars

RULES ON THE TARGET
  its own, borrowing nothing
    base, own, fleet, fleet_own, nom90, sensor_law, truth   the ladder's, unchanged (x08)
    line        the target fleet's own D ~ S (g + beta a), extrapolated in age
    chan        the target fleet's own fit in channel coordinates
  borrowed from source s (written name@s)
    xs          the source's slope, no level                       zero-shot
    xsl         the source's slope and its level                   zero-shot
    xso         the source's slope, the level from this home's own settlements
    xsf         the source's slope, the level from the target fleet
    xp          the target fleet's line with its slope shrunk towards the source's;
                how hard is chosen each year from the target fleet alone, by asking
                which setting would have predicted last year's settlements
    xq          xp, except that the fleet is not asked until its earlier settlements
                span three distinct ages; until then the borrowed slope stands.
                ADDED AFTER E4-E6 WERE SCORED (xp's check has nothing to go on in
                the second year and throws the prior away at random) AND WRITTEN
                DOWN BEFORE IT WAS SCORED ITSELF: WORLD_SPEC.md section 11.4.
    xm          the source's fleet model, verbatim                 zero-shot
    xc          the source's channel rates, no level               zero-shot
    xcf         the source's channel rates, the level from the target fleet
    xe, xef     the same two with rates only for the channels the source fleet exercises
                (worth a tenth of its as-new saving or more); the other channels are
                handed over as no loss. ADDED AFTER THE FIRST FIT WAS LOOKED AT AND
                BEFORE ANY CHANNEL RULE WAS SCORED: the battery fleet hardly uses the
                power channel and the three-channel fit returns noise for it (a "loss"
                of -15% a year), which a hydrogen unit, whose ratings are worth three
                tenths of its saving, would then price. xc and xcf stay as specified.
  a probe, not a rule an operator could run
    sc@rho      a slope rho times the slope of the target's own whole record

COLD START
    The target fleet is 10, 30 or 100 homes drawn from the fold's pool (5, 5
    and 3 draws), or the whole pool. Its record is as long as the calendar: at
    decision year t it holds years 0 to t-1. The launch window scores a rule
    in closed loop from installation to year m (1, 2, 3, 5), the oracle acting
    afterwards, per decision year: closed loop on young assets.

SCORES   as in the ladder: closed loop first, value lost to `truth`, A$ per
    home per year, intervals clustered by home, rules compared by paired
    differences, three folds. Monthly totals are the main view; metered is the
    upper bound.

VARIANTS (E7)   `--variant NAME --views monthly --no-told` scores the same rules in a
    changed world of x23_variants.py, whose labels hold the as-new quotes only:
    the rules that are told something and the metered view are left out. The
    run is written under data/runs/variants/NAME/.

Writes data/runs/<run>/summary.json and report.txt (run: x21_transfer, or x21_transfer_concurrent).
Run:  conda run --no-capture-output -n fleet python src/x21_transfer.py --jobs 12 [--targets ...] [--concurrent] [--limit N]
      conda run --no-capture-output -n fleet python src/x21_transfer.py --jobs 12 --variant rot1 --views monthly --no-told
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
import zlib

import numpy as np

import x08_evaluate as E
import x18_h2_evaluate as H
import xladder as ladder
from x05_world import C_RATE, PACKS, PRICES, RTE_NEW, SIZES as B_SIZES, T_YEARS, World
from x16_h2_world import ETA_EL, ETA_FC, FADE_EL, SIZES as H_SIZES, STORE_PER_KW
from xladder import ANNUITY_YEARS, KEEP, RETIRE
from xcommon import E8_LAW, RUNS, VARIANT, VARIANT_SPEC

WORLDS = ("battery", "h2", "h2fast")
H2_LABELS = {"h2": "x17_h2", "h2fast": "x19_h2"}
H2_FADE_FC = {"h2": 0.5, "h2fast": float(VARIANT_SPEC.get("fc", 2.0))}   # E8: an `fc` world puts another rate in the faster unit's place
LADDER_RUN = {"battery": "x08_views_folds3", "h2": "x18_h2_folds3", "h2fast": "x19_h2_folds3"}
VIEWS = ("monthly", "metered")                               # the main view first
FOLDS = 3
LADDER_RULES = ("base", "own", "fleet", "fleet_own", "nom90", "sensor_law", "truth")
OWN_FLEET = ("line", "chan")
TOLD = ("nom90", "sensor_law")                               # rules that need the quote against condition: left out with --no-told
BORROWED = ("xs", "xsl", "xso", "xsf", "xp", "xq", "xm", "xc", "xcf", "xe", "xef")
NEEDS_FLEET = ("xsf", "xp", "xq", "xcf", "xef")              # borrowed rules that also read the target fleet
MIN_AGES_Q = 3                                               # xq: distinct ages the earlier record must span before the fleet is asked
EXERCISED = 0.10                                             # a fleet exercises a channel worth at least this share of its as-new saving
SCAN = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
COLD = ((10, 5), (30, 5), (100, 3))                          # (homes in the target fleet, draws)
WINDOWS = (1, 2, 3, 5)                                       # launch windows: decisions up to this calendar year
MIN_REC = 15                                                 # settlements a fleet needs before it fits a line (x08's own threshold)
MIN_LEVEL = 5                                                # settlements it needs before it sets a level under a borrowed slope
MIN_ASK = 10                                                 # settlements on each side before the fleet is asked how far to trust the prior
LAMS = (0.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, np.inf)  # weight of the borrowed slope, in settlement-years squared
TAU = 0.05                                                   # prior spread of a channel's yearly loss
YEAR_BINS = (("1-3", 1, 3), ("4-5", 4, 5), ("6-10", 6, 10), ("11-15", 11, 15))


def at(name, s):
    return f"{name}@{s}"


def rules_for(sources, told=True):
    ladder_rules = tuple(r for r in LADDER_RULES if told or r not in TOLD)
    return (ladder_rules + OWN_FLEET + tuple(at(n, s) for s in sources for n in BORROWED) + tuple(at("sc", f"{r:g}") for r in SCAN))


def fleet_rules(sources):
    """Rules whose beliefs change with the target fleet (fleet_own does too; the cold start leaves it out)."""
    return ("fleet",) + OWN_FLEET + tuple(at(n, s) for s in sources for n in NEEDS_FLEET)


def pairs_for(sources):
    P = [("fleet", "base"), ("line", "base"), ("line", "fleet"), ("chan", "line"), ("chan", "base"), ("own", "base"),
         ("fleet_own", "base"), ("nom90", "base"), ("sensor_law", "base")]
    for s in sources:
        x = lambda n: at(n, s)
        P += [(x("xs"), "base"), (x("xs"), "fleet"), (x("xs"), "line"), (x("xs"), x("xsl")), (x("xsl"), "base"),
              (x("xso"), x("xs")), (x("xso"), "base"), (x("xsf"), x("xs")), (x("xsf"), "base"), (x("xsf"), "fleet"),
              (x("xsf"), "line"), (x("xp"), "base"), (x("xp"), "fleet"), (x("xp"), "line"), (x("xp"), x("xsf")),
              (x("xm"), "base"), (x("xm"), x("xs")), (x("xc"), "base"), (x("xc"), x("xs")), (x("xc"), x("xm")),
              (x("xcf"), "base"), (x("xcf"), x("xsf")), (x("xe"), "base"), (x("xe"), x("xs")), (x("xe"), x("xc")),
              (x("xe"), x("xm")), (x("xef"), "base"), (x("xef"), x("xsf")),
              (x("xq"), "base"), (x("xq"), "fleet"), (x("xq"), "line"), (x("xq"), x("xp")), (x("xq"), x("xsf"))]
    P += [(at("sc", f"{r:g}"), "base") for r in SCAN]
    return P


def cold_pairs(sources):
    P = [("fleet", "base"), ("line", "base"), ("line", "fleet"), ("chan", "line")]
    for s in sources:
        x = lambda n: at(n, s)
        P += [(x("xsf"), "base"), (x("xsf"), "fleet"), (x("xsf"), "line"), (x("xsf"), x("xs")), (x("xp"), "base"),
              (x("xp"), "fleet"), (x("xp"), "line"), (x("xp"), x("xsf")), (x("xcf"), x("xsf")), (x("xs"), "fleet"),
              (x("xs"), "line"), (x("xs"), "base"),
              (x("xq"), "base"), (x("xq"), "fleet"), (x("xq"), "line"), (x("xq"), x("xp")), (x("xq"), x("xsf"))]
    return P


# ------------------------------------------------------------------ the worlds
def channel_values(dj, kind):
    """What the whole of each channel is worth, A$ a year: dj[year, size, 5] -> V[year, size, (capacity, power, efficiency)].
    The parameter's as-new value times minus the derivative of the bill with respect to it."""
    if kind == "battery":
        s = np.array(B_SIZES)[None, :]
        e, p, ec, ed = s, C_RATE * s, np.sqrt(RTE_NEW), np.sqrt(RTE_NEW)
    else:
        s = np.array(H_SIZES)[None, :]
        e, p, ec, ed = STORE_PER_KW * s, s, ETA_EL, ETA_FC
    return np.stack([-e * dj[..., 0], -p * (dj[..., 1] + dj[..., 2]), -(ec * dj[..., 3] + ed * dj[..., 4])], axis=-1)


def load_worlds(regimes):
    V = np.load(RUNS / "x05_battery" / "labels.npz", allow_pickle=False)
    C = np.load(RUNS / "x07_causal" / "labels.npz", allow_pickle=False)
    Q = np.load(RUNS / "x09_quote_grid" / "labels.npz", allow_pickle=False)
    X = np.load(RUNS / "x10_views" / "labels.npz", allow_pickle=False)
    X = {k: X[k] for k in X.files}
    CH = np.load(RUNS / "x20_channels" / "labels.npz", allow_pickle=False)
    idx = V["home_index"]
    for other in (C, Q, X, CH):
        assert np.array_equal(idx, other["home_index"])
    n = len(idx)
    worlds, facts = {}, {}
    homes = {}
    for r in range(n):
        hm = E.home_data(V, C, Q, r, X, regimes)
        hm["chan"] = {g: channel_values(CH["battery_" + g][r], "battery") for g in regimes}
        homes[r] = hm
    worlds["battery"] = homes
    n60 = np.array([PACKS[str(p)][2] for p in V["pack"]])
    facts["battery"] = dict(efc=V["efc"], n60=n60)
    for name, run in H2_LABELS.items():
        L = np.load(RUNS / run / "labels.npz", allow_pickle=False)
        L = {k: L[k] for k in L.files}
        assert np.array_equal(idx, L["home_index"])
        homes = {}
        for r in range(n):
            hm = H.home_data(L, r, regimes)
            hm["chan"] = {g: channel_values((L["dj"] if g == "metered" else CH["h2_monthly"])[r], "h2") for g in regimes}
            homes[r] = hm
        worlds[name] = homes
        facts[name] = dict(hours=L["hours"])
    return worlds, facts, idx


def datasheet_slope(name, hm, facts):
    """The slope a site could write down before any settlement exists: what the datasheet law (site rate
    one) takes from each channel in a year, priced with the operator's own model in the survey year.
    A share of the as-new quote a year, for the asset the home starts with."""
    r, b0, q = hm["row"], hm["b0"], hm["survey"]
    Vc = hm["chan"]["metered"][q, b0]                           # the survey year is metered in every view
    S = hm["view"]["metered"]["sq"][q, b0]
    if name == "battery":
        f = facts[name]
        r_cap = 0.40 * f["efc"][r, b0] / f["n60"][r]
        if VARIANT_SPEC.get("law"):                              # E8 (WORLD_SPEC.md 12.2): ten years' loss at site rate one, spread evenly
            r_cap = 0.40 * (10.0 * f["efc"][r, b0] / f["n60"][r]) ** E8_LAW[VARIANT_SPEC["law"]] / 10.0
        r_eff = 1.0 - np.sqrt((RTE_NEW - 0.015) / RTE_NEW)       # each one-way efficiency, first year (injected law)
        rate = np.array([r_cap, r_cap, r_eff])                   # power is tied to capacity
    else:
        h = facts[name]["hours"][r, b0]
        rf = (FADE_EL * h[0] + H2_FADE_FC[name] * h[1]) / 1e5    # share of the round trip lost a year
        rate = np.array([0.0, 0.0, 1.0 - np.sqrt(1.0 - rf)])
    return float(Vc @ rate / S), Vc / S


# ------------------------------------------------------------------ records and fits
def record_of(hm, regime):
    """A home's settlements holding the asset it started with: rows (year, S, age, shortfall, V_capacity, V_power, V_efficiency)."""
    b0, inst = hm["b0"], hm["inst"]
    rows = [(s,) + E.settlement(regime, hm, s, b0, s - inst) + tuple(hm["chan"][regime][s, b0]) for s in range(inst, T_YEARS)]
    return np.array(rows, dtype=float).reshape(-1, 7)


def fit_line(rec):
    """Least squares of the shortfall on [S, S a] -> (level, slope), shares of the quote."""
    S, a, D = rec[:, 1], rec[:, 2], rec[:, 3]
    g, b = np.linalg.lstsq(np.column_stack([S, S * a]), D, rcond=None)[0]
    return float(g), float(b)


def level(rec, slope_term):
    """The level that goes with a given slope: least squares of (shortfall - slope term) on S."""
    S, D = rec[:, 1], rec[:, 3]
    return float(np.clip((S * (D - slope_term)).sum() / (S * S).sum(), -1.0, 1.0))


def fit_prior(rec, beta0, lam):
    """The line with its slope pulled towards beta0: minimise sum (D - g S - b S a)^2 + lam s2 (b - beta0)^2."""
    if len(rec) < MIN_LEVEL:
        return 0.0, float(beta0)
    S, a, D = rec[:, 1], rec[:, 2], rec[:, 3]
    if not np.isfinite(lam):
        return level(rec, beta0 * S * a), float(beta0)
    x1, x2 = S, S * a
    s2 = float((S * S).mean())
    M = np.array([[x1 @ x1, x1 @ x2], [x1 @ x2, x2 @ x2 + lam * s2]])
    g, b = np.linalg.lstsq(M, np.array([x1 @ D, x2 @ D + lam * s2 * beta0]), rcond=None)[0]
    return float(g), float(b)


def adaptive(rec, t, beta0, min_ages=0):
    """(level, slope, weight of the prior) for decision year t. The weight is the one that would have
    predicted the settlements of year t-1 best from those before; the prior alone if there is too little to ask.
    `min_ages`: the earlier settlements must also span that many distinct ages before the fleet is asked
    (xq; zero for xp, which asks as soon as there are enough settlements)."""
    lam = np.inf
    train, test = rec[rec[:, 0] <= t - 2], rec[rec[:, 0] == t - 1]
    if len(train) >= MIN_ASK and len(test) >= MIN_ASK and len(np.unique(train[:, 2])) >= min_ages:
        best = np.inf
        for cand in LAMS[::-1]:                                  # ties go to the larger weight
            g, b = fit_prior(train, beta0, cand)
            err = float(((test[:, 3] - test[:, 1] * (g + b * test[:, 2])) ** 2).sum())
            if err < best:
                best, lam = err, cand
    g, b = fit_prior(rec, beta0, lam)
    return g, b, float(lam)


def fit_chan(rec, tau=TAU, use=None):
    """Shortfall ~ c0 S + age * (V @ r): a level and a yearly loss for each channel, the losses shrunk
    towards zero with prior spread tau. `use` (three booleans) keeps only some channels in the fit; the
    others are given no loss."""
    S, a, D, Vc = rec[:, 1], rec[:, 2], rec[:, 3], rec[:, 4:7]
    use = np.ones(3, bool) if use is None else np.asarray(use, bool)
    X = np.column_stack([S, a[:, None] * Vc[:, use]])
    th = np.linalg.lstsq(X, D, rcond=None)[0]
    s2 = float(((D - X @ th) ** 2).sum() / max(len(D) - X.shape[1], 1))
    P = np.diag([0.0] + [1.0] * int(use.sum())) * s2 / tau ** 2
    th = np.linalg.lstsq(X.T @ X + P, X.T @ D, rcond=None)[0]
    r = np.zeros(3)
    r[use] = th[1:]
    return float(th[0]), r


def channel_shares(rec):
    """What each channel is worth in this fleet, as a share of the as-new saving: sum of V over sum of S."""
    return rec[:, 4:7].sum(axis=0) / rec[:, 1].sum()


def source_knowledge(homes_s, rows, regime, upto=None):
    """What a source fleet hands over, in the three representations. `upto`: only years up to it."""
    rec = np.concatenate([record_of(homes_s[r], regime) for r in rows])
    if upto is not None:
        rec = rec[rec[:, 0] <= upto]
    if len(rec) < MIN_REC or np.ptp(rec[:, 2]) == 0:
        return None
    g, b = fit_line(rec)
    c0, r = fit_chan(rec)
    share = channel_shares(rec)
    _, re = fit_chan(rec, use=share >= EXERCISED)                # only the channels this fleet exercises
    model = dict(w=E.ridge(E.phi(rec[:, 1], rec[:, 2]), rec[:, 3]), amax=float(rec[:, 2].max()))
    return dict(g=g, beta=b, c0=c0, r=r, re=re, share=share, model=model, n=int(len(rec)))


def build_know(homes_t, rows, regimes, src, ref):
    """Everything a rule may read at each decision year: {regime: {t: K}}.
    src[regime][source][t] is the source's knowledge (the same at every t for a mature source);
    ref[regime] is the slope of the target pool's whole record, read by the probe only."""
    out = {}
    for regime in regimes:
        recs = [record_of(homes_t[r], regime) for r in rows]
        models = E.fit_fleet({regime: [[tuple(x[:4]) for x in rec] for rec in recs]})[regime]
        allrec = np.concatenate(recs)
        kt = {}
        for t in range(1, T_YEARS):
            rec = allrec[allrec[:, 0] <= t - 1]
            k = dict(fleet=models.get(t), n=int(len(rec)), line=None, chan=None, lvl={}, lvlc={}, lvle={}, prior={}, priorq={}, src={},
                     ref=ref[regime])
            if len(rec) >= MIN_REC and np.ptp(rec[:, 2]) > 0:
                k["line"], k["chan"] = fit_line(rec), fit_chan(rec)
            for s, by_t in src[regime].items():
                K = by_t[t]
                k["src"][s] = K
                if K is None:
                    continue
                few = len(rec) < MIN_LEVEL
                k["lvl"][s] = 0.0 if few else level(rec, K["beta"] * rec[:, 1] * rec[:, 2])
                k["lvlc"][s] = 0.0 if few else level(rec, rec[:, 2] * (rec[:, 4:7] @ K["r"]))
                k["lvle"][s] = 0.0 if few else level(rec, rec[:, 2] * (rec[:, 4:7] @ K["re"]))
                k["prior"][s] = adaptive(rec, t, K["beta"])
                k["priorq"][s] = adaptive(rec, t, K["beta"], MIN_AGES_Q)
            kt[t] = k
        out[regime] = kt
    return out


# ------------------------------------------------------------------ beliefs
def own_level(own, beta):
    """This home's level under a borrowed slope: least squares over its own settlements."""
    if not own:
        return 0.0
    S = np.array([r[0] for r in own])
    a = np.array([r[1] for r in own], dtype=float)
    D = np.array([r[2] for r in own])
    return float(np.clip((S * (D - beta * S * a)).sum() / (S * S).sum(), -1.0, 1.0))


def beliefs(rule, regime, hm, t, b, a0, own, K):
    """What `rule` believes an asset will save: Rn[size, age] for one bought from now on, Rk[k] for the one held."""
    if rule in LADDER_RULES:
        return E.beliefs(rule, regime, hm, t, b, a0, own, K["fleet"])
    n = T_YEARS - t
    v = hm["view"][regime]
    q = t - 1
    Sq = v["sq"][q]
    ages = np.arange(n, dtype=float)
    held = None if b is None else a0 + ages
    name, _, s = rule.partition("@")
    lin = chn = curve = None
    if name == "line":
        lin = K["line"] or (0.0, 0.0)
    elif name == "chan":
        chn = K["chan"] or (0.0, np.zeros(3))
    elif name == "sc":
        lin = (0.0, float(s) * K["ref"])
    else:
        Ks = K["src"][s]
        if Ks is None:                                           # a source with nothing to hand over yet
            lin = (0.0, 0.0)
        elif name == "xs":
            lin = (0.0, Ks["beta"])
        elif name == "xsl":
            lin = (Ks["g"], Ks["beta"])
        elif name == "xso":
            lin = (own_level(own, Ks["beta"]), Ks["beta"])
        elif name == "xsf":
            lin = (K["lvl"][s], Ks["beta"])
        elif name == "xp":
            lin = K["prior"][s][:2]
        elif name == "xq":
            lin = K["priorq"][s][:2]
        elif name == "xm":
            curve = lambda S, a: E.fleet_curve(Ks["model"], S, a)
        elif name == "xc":
            chn = (0.0, Ks["r"])
        elif name == "xcf":
            chn = (K["lvlc"][s], Ks["r"])
        elif name == "xe":
            chn = (0.0, Ks["re"])
        elif name == "xef":
            chn = (K["lvle"][s], Ks["re"])
        else:
            raise KeyError(rule)
    if lin is not None:
        g, be = lin
        Rn = Sq[:, None] * (1.0 - np.clip(g + be * ages[None, :], -1.0, 1.0))
        Rk = None if b is None else Sq[b] * (1.0 - np.clip(g + be * held, -1.0, 1.0))
    elif chn is not None:
        lvl, r = chn
        slope = hm["chan"][regime][q] @ r                        # A$ a year of age, by size
        Rn = Sq[:, None] * (1.0 - lvl) - slope[:, None] * ages[None, :]
        Rk = None if b is None else Sq[b] * (1.0 - lvl) - slope[b] * held
    else:
        Rn = Sq[:, None] - curve(Sq[:, None], ages[None, :])
        Rk = None if b is None else Sq[b] - curve(Sq[b], held)
    Rn = np.maximum(np.asarray(Rn, dtype=float), 0.0)
    Rk = None if Rk is None else np.maximum(np.asarray(Rk, dtype=float), 0.0)
    if not np.isfinite(Rn).all() or (Rk is not None and not np.isfinite(Rk).all()):
        raise FloatingPointError(f"belief of {rule} in the {regime} view is not finite (home row {hm['row']}, year {t})")
    return Rn, Rk


# ------------------------------------------------------------------ scoring one home
def score_home(hm, know, prices, regimes, rules, steps=True, windows=WINDOWS):
    """x08's two scores, and the launch windows. A window's entry is the value lost by following the rule
    from the year after installation to calendar year m, the oracle acting afterwards (a purchase is
    charged in full when it is made, as the oracle's tables charge it)."""
    inst, b0 = hm["inst"], hm["b0"]
    cap, crf = hm["cap"], hm["crf"]
    years = T_YEARS - inst - 1
    step, loop = [], []
    if years <= 0:
        return step, loop
    tabs = {p: E.oracle(hm, p) for p in prices}
    for regime in regimes:
        kn = know[regime]
        if steps:
            own = [E.settlement(regime, hm, inst, b0, 0)]
            for t in range(inst + 1, T_YEARS):
                a0 = t - inst
                bel = {rule: beliefs(rule, regime, hm, t, b0, a0, own, kn[t]) for rule in rules}
                for p in prices:
                    tab = tabs[p]
                    vbest = float(tab[1][t][b0, a0])
                    rec = dict(h=hm["row"], t=t, age=a0, price=p, regime=regime)
                    for rule in rules:
                        rec[rule] = vbest - E.q_star(tab, t, b0, a0, E.plan(*bel[rule], p, hm), p, hm)
                    step.append(rec)
                own.append(E.settlement(regime, hm, t, b0, a0))
        for p in prices:
            _, Vn, V0 = tabs[p]
            start = float(Vn[inst + 1][b0, 1])
            rec = dict(h=hm["row"], price=p, regime=regime, years=years, inst=inst, oracle=start / years)
            for rule in rules:
                b, tb = b0, inst
                own = [E.settlement(regime, hm, inst, b0, 0)]
                net, got, buys, nbuy = 0.0, 0.0, [], 0
                for t in range(inst + 1, T_YEARS):
                    a0 = None if b is None else t - tb
                    act = E.plan(*beliefs(rule, regime, hm, t, b, a0, own, kn[t]), p, hm)
                    if act == RETIRE:
                        b = None
                    elif act != KEEP:
                        b, tb = int(act), t
                        buys.append((t, cap[b]))
                        nbuy += 1
                        got -= p * crf * cap[b] * min(ANNUITY_YEARS, T_YEARS - t)
                    if b is not None:
                        age = t - tb
                        net += hm["j0"][t] - hm["jc"][t, b, age]
                        got += hm["j0"][t] - hm["jc"][t, b, age]
                        own.append(E.settlement(regime, hm, t, b, age))
                    net -= sum(p * crf * kwh for tj, kwh in buys if t - tj < ANNUITY_YEARS)
                    if t in windows:
                        ahead = float(V0[t + 1]) if b is None else float(Vn[t + 1][b, t + 1 - tb])
                        rec[f"w{t}_{rule}"] = start - (got + ahead)
                rec[rule] = net / years
                rec["n_" + rule] = nbuy
                rec["end_" + rule] = start - got                 # must equal years * (oracle - net): checked in summarise
            loop.append(rec)
    return step, loop


# ------------------------------------------------------------------ summaries
def keyed(*names):
    return np.random.default_rng([20261114, zlib.crc32("|".join(str(n) for n in names).encode())])


def whole_life(rows, rules, tag):
    hid = np.array([r["h"] for r in rows])
    w = np.array([r["years"] for r in rows], dtype=float)
    tru = np.array([r["truth"] for r in rows])
    out = dict(n=len(rows), oracle_net=float(np.average([r["oracle"] for r in rows], weights=w)),
               truth_to_oracle=float(np.average(np.array([r["oracle"] for r in rows]) - tru, weights=w)))
    for rule in rules:
        m, ci = ladder.clustered(tru - np.array([r[rule] for r in rows]), w, hid, keyed(tag, "life", rule))
        out[rule] = dict(lost_to_truth=m, ci95=ci)
        if "n_" + rule in rows[0]:
            out[rule]["buys"] = float(np.mean([r["n_" + rule] for r in rows]))
    base = out["base"]["lost_to_truth"]
    for rule in rules:
        out[rule]["removed"] = 1.0 - out[rule]["lost_to_truth"] / base
    return out


def whole_life_pairs(rows, pairs, tag):
    hid = np.array([r["h"] for r in rows])
    w = np.array([r["years"] for r in rows], dtype=float)
    out = {}
    for a_, b_ in pairs:
        if a_ in rows[0] and b_ in rows[0]:
            m, ci = ladder.clustered(np.array([r[a_] - r[b_] for r in rows]), w, hid, keyed(tag, "pair", a_, b_))
            out[f"{a_}_minus_{b_}"] = dict(gain=m, ci95=ci)
    return out


def window(rows, m, rules, pairs, tag):
    """Launch window to calendar year m: value lost to `truth`, per decision year in the window."""
    sel = [r for r in rows if r["inst"] + 1 <= m]
    if not sel:
        return dict(n=0)
    hid = np.array([r["h"] for r in sel])
    nd = np.array([m - r["inst"] for r in sel], dtype=float)
    tru = np.array([r[f"w{m}_truth"] for r in sel])
    out = dict(n=len(sel), homes=int(len(np.unique(hid))), decisions=float(nd.sum() / len(np.unique([r["price"] for r in sel]))))
    for rule in rules:
        v, ci = ladder.clustered((np.array([r[f"w{m}_{rule}"] for r in sel]) - tru) / nd, nd, hid, keyed(tag, "win", m, rule))
        out[rule] = dict(lost_to_truth=v, ci95=ci)
    base = out["base"]["lost_to_truth"]
    for rule in rules:
        out[rule]["removed"] = (1.0 - out[rule]["lost_to_truth"] / base) if base > 1e-9 else None
    con = {}
    for a_, b_ in pairs:
        if f"w{m}_{a_}" in sel[0] and f"w{m}_{b_}" in sel[0]:
            d = np.array([r[f"w{m}_{b_}"] - r[f"w{m}_{a_}"] for r in sel]) / nd      # positive: the first loses less
            v, ci = ladder.clustered(d, nd, hid, keyed(tag, "winpair", m, a_, b_))
            con[f"{a_}_minus_{b_}"] = dict(gain=v, ci95=ci)
    out["contrasts"] = con
    return out


def one_step(step, rules, tag):
    out = dict(by_year={}, bins={}, bands={})
    for t in range(1, T_YEARS):
        sel = [r for r in step if r["t"] == t]
        if sel:
            out["by_year"][str(t)] = dict(n=len(sel), **{rule: float(np.mean([r[rule] for r in sel])) for rule in rules})
    for group, key, table in (("bins", "t", YEAR_BINS), ("bands", "age", E.BANDS)):
        for name, lo, hi in table:
            sel = [r for r in step if lo <= r[key] <= hi]
            if not sel:
                continue
            hid = np.array([r["h"] for r in sel])
            one = np.ones(len(sel))
            d = dict(n=len(sel))
            for rule in rules:
                d[rule] = dict(regret=float(np.mean([r[rule] for r in sel])))
                if rule != "base":
                    m, ci = ladder.clustered(np.array([r["base"] - r[rule] for r in sel]), one, hid, keyed(tag, group, name, rule))
                    d[rule].update(less_than_base=m, ci95=ci)
            out[group][name] = d
    return out


def summarise_view(step, loop, rules, pairs, tag, windows=WINDOWS):
    worst = max(abs(r["end_" + rule] - r["years"] * (r["oracle"] - r[rule])) for r in loop for rule in rules)
    out = dict(closed_loop=whole_life(loop, rules, tag), contrasts=whole_life_pairs(loop, pairs, tag), by_price={},
               windows={str(m): window(loop, m, rules, pairs, tag) for m in windows},
               one_step=one_step(step, rules, tag) if step else {}, window_identity_worst=float(worst))
    for p in sorted({r["price"] for r in loop}):
        sel = [r for r in loop if r["price"] == p]
        w = np.array([r["years"] for r in sel], dtype=float)
        tru = np.array([r["truth"] for r in sel])
        out["by_price"][str(p)] = {rule: float(np.average(tru - np.array([r[rule] for r in sel]), weights=w)) for rule in rules}
    return out


def spread(v):
    v = np.asarray(v, dtype=float)
    q = np.percentile(v, [5, 25, 50, 75, 95])
    return dict(mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                p5=float(q[0]), p25=float(q[1]), p50=float(q[2]), p75=float(q[3]), p95=float(q[4]))


def replicates(rp, main_rows, summary, dep, pairs, windows):
    """How much the cold-start scores move with WHICH homes form the small fleet (E8, WORLD_SPEC.md 12.3).

    Draw d in each of the folds gives one fleet per fold; together they score every home once, which is one
    replicate. For the rules that read the target fleet, each replicate's value lost to `truth` is formed
    exactly as whole_life() and window() form it from the draw-averaged rows, so the mean over replicates
    is the figure reported there. Returned: the spread across replicates of the value lost, of the share of
    base's loss removed, and of the paired differences between two such rules."""
    done = sorted(d for d, s in rp.items() if s["rows"] == len(main_rows))
    out = dict(n=len(done))
    if not done:
        return out
    w = sum(r["years"] for r in main_rows)
    tru = sum(r["years"] * r["truth"] for r in main_rows)
    lost = {"life": {rule: np.array([(tru - rp[d]["life", rule]) / w for d in done]) for rule in dep}}
    base = {"life": summary["closed_loop"]["base"]["lost_to_truth"]}
    for m in windows:
        sel = [r for r in main_rows if r["inst"] + 1 <= m]
        if not sel:
            continue
        nd = sum(m - r["inst"] for r in sel)
        t_m = sum(r[f"w{m}_truth"] for r in sel)
        lost[str(m)] = {rule: np.array([(rp[d][m, rule] - t_m) / nd for d in done]) for rule in dep}
        base[str(m)] = summary["windows"][str(m)]["base"]["lost_to_truth"]
    for key, by_rule in lost.items():
        b = base[key]
        d_ = dict(base=b)
        for rule, v in by_rule.items():
            d_[rule] = dict(lost=spread(v), removed=spread(1.0 - v / b) if b > 1e-9 else None)
        con = {}
        for a_, b_ in pairs:
            if a_ in by_rule and b_ in by_rule:              # positive: the first loses less
                g = by_rule[b_] - by_rule[a_]
                con[f"{a_}_minus_{b_}"] = dict(spread(g), share_positive=float((g > 0).mean()))
        d_["contrasts"] = con
        if key in ("3", "life"):                               # the values themselves, for a figure
            d_["values"] = {rule: v.tolist() for rule, v in by_rule.items()}
        out[key] = d_
    return out


def mean_of(xs):
    return float(np.mean(xs)) if len(xs) else None


def spearman(x, y):
    """Rank correlation with ties given their mean rank."""
    from scipy.stats import spearmanr
    return float(spearmanr(np.asarray(x, dtype=float), np.asarray(y, dtype=float))[0]) if len(x) > 2 else None


def report(out):
    L = []
    P = L.append
    pct = lambda x: "   n/a" if x is None else f"{100 * x:+5.0f}%"
    num = lambda x: "n/a" if x is None else f"{x:.2f}"
    P(f"E4-E6: transfer between embodiments ({out.get('variant', 'base')} world). {out['folds']} folds, {out['homes']} homes; A$ per home per year; "
      f"source {'concurrent' if out['concurrent'] else 'mature (whole record)'}")
    for target, T in out["targets"].items():
        src = T["sources"]
        P(f"\n{'=' * 30} TARGET {target} (sources {', '.join(src)}) {'=' * 30}")
        for regime in out["views"]:
            K = T["knowledge"][regime]
            P(f"\n----- {regime} -----")
            P("what each fleet's whole record says (mean over folds): level and slope as shares of the quote; "
              "channel losses a year (capacity, power, efficiency)")
            for w_ in (target,) + tuple(src):
                k = K["fleets"][w_]
                P(f"   {w_:>8}: level {100 * k['g']:5.1f}%  slope {100 * k['beta']:5.2f}% a year   channels "
                  + " ".join(f"{100 * x:6.2f}%" for x in k["r"]) + "   exercised only " + " ".join(f"{100 * x:6.2f}%" for x in k["re"])
                  + "   worth, of the saving " + " ".join(f"{x:5.2f}" for x in k["share"]) + f"   n {k['n']:.0f}")
            for s in src:
                e = K["effective"][s]
                P(f"   borrowed from {s}: slope ratio {e['scalar_ratio']:.2f}; channel rates priced on the target come to "
                  f"{100 * e['channel_slope']:.2f}% a year, ratio {e['channel_ratio']:.2f}; exercised channels only "
                  f"{100 * e['exercised_slope']:.2f}%, ratio {e['exercised_ratio']:.2f}")
            V = T["views"][regime]
            c = V["closed_loop"]
            P(f"CLOSED LOOP, whole life: value lost to `truth` (share of base's loss removed); oracle nets {c['oracle_net']:.0f}, "
              f"truth loses {c['truth_to_oracle']:.2f} to it")
            for rule in T["rules"]:
                if rule == "truth":
                    continue
                d = c[rule]
                P(f"   {rule:>14} {d['lost_to_truth']:7.2f} [{d['ci95'][0]:6.2f},{d['ci95'][1]:6.2f}]  {pct(d['removed'])}"
                  + (f"   buys {d['buys']:.2f}" if "buys" in d else ""))
            P("   paired, how much more the first nets than the second:")
            for k_, v_ in V["contrasts"].items():
                P(f"      {k_.replace('_minus_', ' - '):>34} {v_['gain']:+6.2f} [{v_['ci95'][0]:+6.2f},{v_['ci95'][1]:+6.2f}]")
            P("LAUNCH WINDOWS: value lost to `truth` per decision year, decisions up to calendar year m (share of base's removed)")
            show = [r for r in ["base", "fleet", "line", "nom90", "sensor_law"] if r in T["rules"]] + [
                at(n, s) for s in src for n in ("xs", "xsl", "xso", "xsf", "xp", "xq", "xm", "xe")]
            P(f"   {'m':>3}{'homes':>6}" + "".join(f"{r:>16}" for r in show))
            for m in out["settings"]["windows"]:
                w_ = V["windows"][str(m)]
                if not w_.get("n"):
                    continue
                P(f"   {m:>3}{w_['homes']:>6}" + "".join(f"{w_[r]['lost_to_truth']:>8.2f} {pct(w_[r]['removed']):>7}" for r in show))
            if V["one_step"]:
                P("ONE STEP by decision year (the fleet's record is that many years long): regret, A$ per decision")
                P(f"   {'years':>6}{'n':>7}" + "".join(f"{r:>16}" for r in show + ["truth"]))
                for name, d in V["one_step"]["bins"].items():
                    P(f"   {name:>6}{d['n']:>7}" + "".join(f"{d[r]['regret']:>16.2f}" for r in show + ["truth"]))
        if T.get("cold"):
            P("\n----- COLD START (monthly): the target fleet's size against the launch window -----")
            show = ["fleet", "line"] + [at(n, s) for s in src for n in ("xsf", "xp", "xq")] + [at("xs", s) for s in src]
            P("share of base's loss removed; windows are decisions up to calendar year m, `life` the whole life")
            P(f"   {'homes':>6}{'m':>6}" + "".join(f"{r:>14}" for r in show))
            for n_, C in T["cold"].items():
                for m in [str(x) for x in out["settings"]["windows"]] + ["life"]:
                    d = C["closed_loop"] if m == "life" else C["windows"][m]
                    if m != "life" and not d.get("n"):
                        continue
                    P(f"   {n_:>6}{m:>6}" + "".join(f"{pct(d[r]['removed']):>14}" for r in show))
            P("paired, how much less the first loses than the second (windows) or more it nets (life):")
            for n_, C in T["cold"].items():
                for m in ("3", "5", "life"):
                    con = C["contrasts"] if m == "life" else C["windows"][m].get("contrasts", {})
                    P(f"   {n_} homes, {m}: " + "  ".join(
                        f"{k_.replace('_minus_', ' - ')} {v_['gain']:+.2f} [{v_['ci95'][0]:+.2f},{v_['ci95'][1]:+.2f}]"
                        for k_, v_ in con.items() if k_.split("_minus_")[1] in ("fleet", "line", "base") and k_.startswith(("xsf", "xp"))))
    X = out["across"]
    for regime in out["views"]:
        P(f"\n{'=' * 30} THE MATRIX ({regime}; whole life; share of base's loss removed) {'=' * 30}")
        P(f"   {'source -> target':>22}{'ratio':>7}" + "".join(f"{n:>8}" for n in BORROWED) + f"{'fleet':>8}{'line':>8}{'chan':>8}")
        for row in X[regime]["matrix"]:
            P(f"   {row['source'] + ' -> ' + row['target']:>22}{row['scalar_ratio']:>7.2f}" + "".join(f"{pct(row[n]):>8}" for n in BORROWED)
              + f"{pct(row['fleet']):>8}{pct(row['line']):>8}{pct(row['chan']):>8}")
        S = X[regime]["scan"]
        P("the probe: a slope rho times the target's own; share of base's loss removed (in brackets rho(2-rho) times the share at rho = 1)")
        P(f"   {'target':>8}" + "".join(f"{r:>16g}" for r in SCAN) + f"{'rank corr':>11}")
        for target, d in S["by_target"].items():
            P(f"   {target:>8}" + "".join(f"{pct(d['measured'][f'{r:g}']):>8} ({pct(d['law'][f'{r:g}'])})" for r in SCAN)
              + f"{num(d['rank_corr']):>11}")
        P(f"   rank correlation over all targets and ratios: {num(S['rank_corr_all'])} ({S['n_all']} points)")
        A = X[regime]["foreseen"]
        P("could it be foreseen? the datasheet slope of each world (share of the quote a year) against the fleet's:")
        for w_, d in A["worlds"].items():
            P(f"   {w_:>8}: datasheet {100 * d['datasheet']:.2f}%, fleet {100 * d['fleet']:.2f}%")
        P("   pair by pair: ratio foreseen, ratio learned, share removed foreseen by rho(2-rho), measured (xs)")
        for row in A["pairs"]:
            P(f"   {row['source'] + ' -> ' + row['target']:>22}  {row['ratio_foreseen']:.2f}  {row['ratio_learned']:.2f}  "
              f"{pct(row['removed_foreseen'])}  {pct(row['removed_measured'])}")
        P(f"   rank correlation, foreseen against measured: {num(A['rank_corr'])} over {len(A['pairs'])} pairs "
          f"(with the learned ratio in place of the foreseen one: {num(A['rank_corr_by_learned_ratio'])})")
        for key, label in (("xc_minus_xs", "channel against scalar (xc - xs)"), ("xe_minus_xs", "exercised channels against scalar (xe - xs)"),
                           ("xm_minus_xs", "verbatim against scalar (xm - xs)")):
            P(f"{label}, pair by pair, paired: " + "  ".join(
                f"{row['source']}->{row['target']} {row[key]['gain']:+.2f} [{row[key]['ci95'][0]:+.2f},{row[key]['ci95'][1]:+.2f}]"
                for row in X[regime]["matrix"]))
        P("   slope ratios the three carry (scalar, channel, exercised): " + "  ".join(
            f"{row['source']}->{row['target']} {row['scalar_ratio']:.2f}/{row['channel_ratio']:.2f}/{row['exercised_ratio']:.2f}"
            for row in X[regime]["matrix"]))
        Cl = X[regime]["collapse"]
        P(f"one number (exploratory, added after the results were seen): the share a transfer removes against the share the target's "
          f"probe removes at the slope ratio it carries; {Cl['n']} transfers inside the ratios probed, {Cl['outside_the_probe']} outside. "
          f"Rank correlation {num(Cl['rank_corr'])}; difference in share removed, median {100 * Cl['median_abs_difference']:.0f} points, "
          f"worst {100 * Cl['worst_abs_difference']:.0f}")
        P("   " + "  ".join(f"{c_['rule']} {c_['source']}->{c_['target']} {c_['ratio']:.2f}: {pct(c_['removed'])} / {pct(c_['probe_at_ratio'])}"
                            for c_ in Cl["points"]))
    if out.get("agrees_with_ladder"):
        P("\nthe ladder's rules scored here against the ladder's own runs (largest difference in value lost to truth): "
          + "  ".join(f"{k_} {v_:.1e}" for k_, v_ in out["agrees_with_ladder"].items()))
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--targets", nargs="+", default=list(WORLDS), choices=WORLDS)
    ap.add_argument("--views", nargs="+", default=list(VIEWS), choices=VIEWS)
    ap.add_argument("--concurrent", action="store_true", help="the source holds only the years before each decision")
    ap.add_argument("--no-cold", action="store_true", help="skip the cold-start fleets")
    ap.add_argument("--limit", type=int, default=0, help="score only the first N homes of each fold (for testing)")
    ap.add_argument("--variant", default="", help="a changed world of x23_variants.py (read by xcommon before anything else)")
    ap.add_argument("--no-told", action="store_true", help="leave out the rules that are told something (a variant has no quote grids)")
    ap.add_argument("--run", default=None)
    ap.add_argument("--cold", nargs="+", default=None, metavar="HOMES:DRAWS",
                    help="the cold-start fleets, e.g. 10:200 30:200 (default 10:5 30:5 100:3, WORLD_SPEC.md 10.4; changed in 12.3)")
    ap.add_argument("--windows", nargs="+", type=int, default=None,
                    help="launch windows, calendar years (default 1 2 3 5; 5 must be among them)")
    ap.add_argument("--checkpoint", action="store_true",
                    help="keep each finished block of cold-start fleets (one size, one fold) in the run folder and reuse it on a restart")
    a = ap.parse_args()
    from joblib import Parallel, delayed
    t0 = time.perf_counter()
    cold_spec = tuple(tuple(int(v) for v in c.split(":")) for c in a.cold) if a.cold else COLD
    windows = tuple(sorted(set(a.windows))) if a.windows else WINDOWS
    assert 5 in windows and all(1 <= m < T_YEARS for m in windows), "launch windows are calendar years 1 to 15 and include 5"
    regimes = tuple(a.views)
    run = a.run or ("x21_transfer_concurrent" if a.concurrent else "x21_transfer")
    worlds, facts, idx = load_worlds(tuple(dict.fromkeys(regimes + ("metered",))))   # the datasheet slope reads the metered survey year
    W = World()
    row = {int(hi): k for k, hi in enumerate(idx)}
    ev_i, pool_i = W.split()
    splits = E.splits_of([row[int(i)] for i in W.order], [row[int(i)] for i in ev_i], [row[int(i)] for i in pool_i], FOLDS, a.limit)
    print(f"[x21] worlds loaded, {time.perf_counter() - t0:.0f} s; {len(idx)} homes, {len(splits)} folds", flush=True)

    assert not a.variant or a.variant == VARIANT, "the variant on the command line was not picked up by xcommon"
    out = dict(run=run, variant=VARIANT or "base", told=not a.no_told, folds=len(splits), homes=len(idx), views=list(regimes),
               concurrent=bool(a.concurrent), prices=list(PRICES),
               settings=dict(min_rec=MIN_REC, min_level=MIN_LEVEL, min_ask=MIN_ASK, lams=[None if not np.isfinite(x) else x for x in LAMS],
                             tau=TAU, scan=list(SCAN), cold=[list(c) for c in cold_spec], windows=list(windows)),
               targets={}, across={})
    t_know = t_score = 0.0                                       # seconds spent on the cold-start fleets: fitting them, scoring under them
    datasheet = {w_: float(np.mean([datasheet_slope(w_, worlds[w_][r], facts)[0] for r in range(len(idx))])) for w_ in WORLDS}
    elastic = {w_: np.mean([datasheet_slope(w_, worlds[w_][r], facts)[1] for r in range(len(idx))], axis=0).tolist() for w_ in WORLDS}
    out["datasheet_slope"], out["channel_share_of_saving"] = datasheet, elastic
    full = {}                                                    # world -> regime -> per fold: knowledge from the whole record
    for w_ in WORLDS:
        full[w_] = {g: [source_knowledge(worlds[w_], pool, g) for _, pool in splits] for g in regimes}

    with Parallel(n_jobs=a.jobs, backend="loky") as par:
        for target in a.targets:
            sources = tuple(w_ for w_ in WORLDS if w_ != target)
            rules, pairs = rules_for(sources, not a.no_told), pairs_for(sources)
            dep = fleet_rules(sources)
            homes_t = worlds[target]
            step, loop = [], []
            cold = {n_: {} for n_, _ in cold_spec}               # n -> (h, price) -> [draws, sums over the draws of that home's row]
            reps = {n_: {} for n_, _ in cold_spec}               # n -> draw -> sums over homes and prices: one replicate of the three folds
            avg_keys = [k_ + rule for rule in dep for k_ in ("", "n_") + tuple(f"w{m}_" for m in windows)]
            blocks = {}                                          # (fold, size) -> a finished block of cold-start fleets
            signature = dict(variant=VARIANT or "base", target=target, cold=[list(c) for c in cold_spec], windows=list(windows),
                             rules=list(dep), homes=len(idx), folds=len(splits), limit=a.limit, concurrent=bool(a.concurrent))
            ck_path, ck_tmp = RUNS / run / f"cold_{target}.ckpt", RUNS / run / f"cold_{target}.ckpt.tmp"
            if a.checkpoint:
                (RUNS / run).mkdir(parents=True, exist_ok=True)
                if ck_path.exists():
                    with open(ck_path, "rb") as fh:
                        saved = pickle.load(fh)
                    if saved["signature"] == signature:
                        blocks = saved["blocks"]
                        print(f"[x21] {target}: {len(blocks)} blocks of cold-start fleets found in the checkpoint", flush=True)
                    else:
                        print(f"[x21] {target}: the checkpoint is of another run and is not used", flush=True)
            eff = {g: {s: [] for s in sources} for g in regimes}
            eff_e = {g: {s: [] for s in sources} for g in regimes}
            trust = {g: {s: [] for s in sources} for g in regimes}
            trust_q = {g: {s: [] for s in sources} for g in regimes}
            for k, (ev, pool) in enumerate(splits):
                src = {}
                for g in regimes:
                    src[g] = {}
                    for s in sources:
                        if a.concurrent:
                            src[g][s] = {t: source_knowledge(worlds[s], pool, g, upto=t - 1) for t in range(1, T_YEARS)}
                        else:
                            src[g][s] = {t: full[s][g][k] for t in range(1, T_YEARS)}
                ref = {g: full[target][g][k]["beta"] for g in regimes}
                know = build_know(homes_t, pool, regimes, src, ref)
                for g in regimes:                                # what the borrowed channel rates come to on this target
                    rec = np.concatenate([record_of(homes_t[r], g) for r in pool])
                    for s in sources:
                        Ks = full[s][g][k]
                        eff[g][s].append(float(((rec[:, 4:7] @ Ks["r"]) * rec[:, 1]).sum() / (rec[:, 1] ** 2).sum()))
                        eff_e[g][s].append(float(((rec[:, 4:7] @ Ks["re"]) * rec[:, 1]).sum() / (rec[:, 1] ** 2).sum()))
                        trust[g][s].append({str(t): (None if not np.isfinite(know[g][t]["prior"][s][2]) else know[g][t]["prior"][s][2])
                                            for t in range(1, T_YEARS) if s in know[g][t]["prior"]})   # None: the prior alone
                        trust_q[g][s].append({str(t): (None if not np.isfinite(know[g][t]["priorq"][s][2]) else know[g][t]["priorq"][s][2])
                                              for t in range(1, T_YEARS) if s in know[g][t]["priorq"]})
                res = par(delayed(score_home)(homes_t[r], know, PRICES, regimes, rules, True, windows) for r in ev)
                step += [x for s_, _ in res for x in s_]
                loop += [x for _, l_ in res for x in l_]
                print(f"[x21] {target}: fold {k + 1} scored, {time.perf_counter() - t0:.0f} s", flush=True)
                if a.no_cold or "monthly" not in regimes:
                    continue
                for n_, draws in cold_spec:
                    # One block: the fleets of one size in one fold. With --checkpoint a finished block is kept on
                    # disk, so that a job cancelled on the cluster picks up at the block it was in. The sums are
                    # formed block by block either way, so a run that was resumed returns what an unbroken one does.
                    if (k, n_) in blocks:
                        bc, br = blocks[k, n_]
                        note = "read from the checkpoint"
                    else:
                        bc, br = {}, {}                              # (h, price) -> [draws, sums];  draw -> sums over homes and prices
                        for d in range(draws):
                            t1 = time.perf_counter()
                            sub = np.random.default_rng([20261114, k, n_, d]).choice(pool, n_, replace=False).tolist()
                            kc = build_know(homes_t, sub, ("monthly",), {"monthly": src["monthly"]}, {"monthly": ref["monthly"]})
                            t2 = time.perf_counter()
                            res = par(delayed(score_home)(homes_t[r], kc, PRICES, ("monthly",), dep, False, windows) for r in ev)
                            t_know, t_score = t_know + t2 - t1, t_score + time.perf_counter() - t2
                            rp = br.setdefault(d, {"rows": 0})
                            for _, l_ in res:
                                for x in l_:                         # a running sum in the order the draws come: the mean of the list it replaces
                                    acc = bc.setdefault((x["h"], x["price"]), [0, {}])
                                    acc[0] += 1
                                    for key in avg_keys:
                                        if key in x:
                                            acc[1][key] = acc[1].get(key, 0.0) + x[key]
                                    rp["rows"] += 1
                                    for rule in dep:
                                        rp["life", rule] = rp.get(("life", rule), 0.0) + x["years"] * x[rule]
                                        for m in windows:
                                            if f"w{m}_{rule}" in x:
                                                rp[m, rule] = rp.get((m, rule), 0.0) + x[f"w{m}_{rule}"]
                        note = "scored"
                        if a.checkpoint:
                            blocks[k, n_] = (bc, br)
                            with open(ck_tmp, "wb") as fh:
                                pickle.dump(dict(signature=signature, blocks=blocks), fh, protocol=pickle.HIGHEST_PROTOCOL)
                            os.replace(ck_tmp, ck_path)
                    cold[n_].update(bc)                              # the folds score different homes: no key is met twice
                    for d, part in br.items():
                        rp = reps[n_].setdefault(d, {})
                        for key, v_ in part.items():
                            rp[key] = rp.get(key, 0) + v_
                    print(f"[x21] {target}: fold {k + 1}, fleets of {n_} {note}, {time.perf_counter() - t0:.0f} s", flush=True)

            T = dict(sources=list(sources), rules=list(rules), knowledge={}, views={}, cold={})
            for g in regimes:
                fl = {}
                for w_ in (target,) + sources:
                    ks = full[w_][g]
                    fl[w_] = dict(g=mean_of([k_["g"] for k_ in ks]), beta=mean_of([k_["beta"] for k_ in ks]), c0=mean_of([k_["c0"] for k_ in ks]),
                                  r=np.mean([k_["r"] for k_ in ks], axis=0).tolist(), n=mean_of([k_["n"] for k_ in ks]),
                                  re=np.mean([k_["re"] for k_ in ks], axis=0).tolist(),
                                  share=np.mean([k_["share"] for k_ in ks], axis=0).tolist(),
                                  by_fold=[dict(g=k_["g"], beta=k_["beta"], c0=k_["c0"], r=k_["r"].tolist(), re=k_["re"].tolist()) for k_ in ks])
                T["knowledge"][g] = dict(
                    fleets=fl,
                    effective={s: dict(scalar_ratio=fl[s]["beta"] / fl[target]["beta"], channel_slope=mean_of(eff[g][s]),
                                       channel_ratio=mean_of(eff[g][s]) / fl[target]["beta"], exercised_slope=mean_of(eff_e[g][s]),
                                       exercised_ratio=mean_of(eff_e[g][s]) / fl[target]["beta"]) for s in sources},
                    weight_of_the_prior_by_year={s: trust[g][s][0] for s in sources},
                    weight_of_the_prior_by_year_xq={s: trust_q[g][s][0] for s in sources})
                T["views"][g] = summarise_view([r for r in step if r["regime"] == g], [r for r in loop if r["regime"] == g],
                                               rules, pairs, f"{target}|{g}", windows)
            if cold_spec and cold[cold_spec[0][0]]:
                main_rows = {(r["h"], r["price"]): r for r in loop if r["regime"] == "monthly"}
                for n_, _ in cold_spec:
                    rows = []
                    for key, (count, sums) in cold[n_].items():
                        merged = dict(main_rows[key])            # base, truth and the rules that do not read the target fleet
                        for k_, v_ in sums.items():
                            merged[k_] = float(v_ / count)
                        rows.append(merged)
                    cp = cold_pairs(sources)
                    show = ("base", "truth") + dep + tuple(at("xs", s) for s in sources)
                    T["cold"][str(n_)] = dict(draws=next(iter(cold[n_].values()))[0],
                                              closed_loop=whole_life(rows, show, f"{target}|cold{n_}"),
                                              contrasts=whole_life_pairs(rows, cp, f"{target}|cold{n_}"),
                                              windows={str(m): window(rows, m, show, cp, f"{target}|cold{n_}") for m in windows})
                    T["cold"][str(n_)]["replicates"] = replicates(reps[n_], list(main_rows.values()), T["cold"][str(n_)], dep, cp, windows)
                V = T["views"]["monthly"]
                show = ("base", "truth") + dep + tuple(at("xs", s) for s in sources)
                T["cold"]["pool"] = dict(draws=1, closed_loop={k_: V["closed_loop"][k_] for k_ in show},
                                         contrasts={k_: v_ for k_, v_ in V["contrasts"].items()},
                                         windows={str(m): V["windows"][str(m)] for m in windows})
            out["targets"][target] = T

    # ---- across targets: the matrix, the probe, and what could have been foreseen
    for g in regimes:
        matrix, scan, pts_law, pts_meas = [], {}, [], []
        fore_pairs = []
        for target, T in out["targets"].items():
            c = T["views"][g]["closed_loop"]
            for s in T["sources"]:
                e = T["knowledge"][g]["effective"][s]
                matrix.append(dict(source=s, target=target, scalar_ratio=e["scalar_ratio"], channel_ratio=e["channel_ratio"],
                                   exercised_ratio=e["exercised_ratio"],
                                   **{n: c[at(n, s)]["removed"] for n in BORROWED}, fleet=c["fleet"]["removed"],
                                   line=c["line"]["removed"], chan=c["chan"]["removed"], base_loss=c["base"]["lost_to_truth"],
                                   xc_minus_xs=T["views"][g]["contrasts"][f"{at('xc', s)}_minus_{at('xs', s)}"],
                                   xe_minus_xs=T["views"][g]["contrasts"][f"{at('xe', s)}_minus_{at('xs', s)}"],
                                   xe_minus_xm=T["views"][g]["contrasts"][f"{at('xe', s)}_minus_{at('xm', s)}"],
                                   xm_minus_xs=T["views"][g]["contrasts"][f"{at('xm', s)}_minus_{at('xs', s)}"],
                                   xs_minus_base=T["views"][g]["contrasts"][f"{at('xs', s)}_minus_base"]))
                rho = datasheet[s] / datasheet[target]
                g1 = c[at("sc", "1")]["removed"]
                fore_pairs.append(dict(source=s, target=target, ratio_foreseen=rho, ratio_learned=e["scalar_ratio"],
                                       removed_foreseen=g1 * rho * (2 - rho), removed_measured=c[at("xs", s)]["removed"],
                                       removed_by_learned_ratio=g1 * e["scalar_ratio"] * (2 - e["scalar_ratio"])))
            g1 = c[at("sc", "1")]["removed"]
            meas = {f"{r:g}": c[at("sc", f"{r:g}")]["removed"] for r in SCAN}
            law = {f"{r:g}": g1 * r * (2 - r) for r in SCAN}
            young = T["views"][g]["windows"]["5"]
            scan[target] = dict(measured=meas, law=law, share_at_one=g1,
                                rank_corr=spearman(list(law.values()), list(meas.values())),
                                window_5={f"{r:g}": young[at("sc", f"{r:g}")]["removed"] for r in SCAN})
            pts_law += [x / g1 for x in law.values()]
            pts_meas += [x / g1 for x in meas.values()]
        # ADDED AFTER THE RESULTS WERE SEEN (exploratory): does one number say what a transfer is worth,
        # whatever coordinates carried it? For the scalar slope and the two channel forms, the slope each
        # carries as a multiple of the target's own, and the share the target's probe removes at that
        # multiple (read off the probe by straight lines; nothing outside the multiples probed).
        collapse = []
        for row in matrix:
            probe = scan[row["target"]]["measured"]
            xs_, ys_ = [0.0] + list(SCAN), [0.0] + [probe[f"{r:g}"] for r in SCAN]
            for name, key in (("xs", "scalar_ratio"), ("xc", "channel_ratio"), ("xe", "exercised_ratio")):
                rho = row[key]
                inside = 0.0 <= rho <= SCAN[-1]
                collapse.append(dict(source=row["source"], target=row["target"], rule=name, ratio=rho, removed=row[name],
                                     probe_at_ratio=float(np.interp(rho, xs_, ys_)) if inside else None))
        inside = [c_ for c_ in collapse if c_["probe_at_ratio"] is not None]
        out["across"][g] = dict(
            collapse=dict(points=collapse, n=len(inside), outside_the_probe=len(collapse) - len(inside),
                          rank_corr=spearman([c_["probe_at_ratio"] for c_ in inside], [c_["removed"] for c_ in inside]),
                          median_abs_difference=float(np.median([abs(c_["probe_at_ratio"] - c_["removed"]) for c_ in inside])),
                          worst_abs_difference=float(np.max([abs(c_["probe_at_ratio"] - c_["removed"]) for c_ in inside]))),
            matrix=matrix,
            scan=dict(by_target=scan, n_all=len(pts_law), rank_corr_all=spearman(pts_law, pts_meas)),
            foreseen=dict(worlds={w_: dict(datasheet=datasheet[w_], fleet=mean_of([k_["beta"] for k_ in full[w_][g]])) for w_ in WORLDS},
                          pairs=fore_pairs,
                          rank_corr=spearman([p_["removed_foreseen"] for p_ in fore_pairs], [p_["removed_measured"] for p_ in fore_pairs]),
                          rank_corr_by_learned_ratio=spearman([p_["removed_by_learned_ratio"] for p_ in fore_pairs],
                                                              [p_["removed_measured"] for p_ in fore_pairs])))

    # ---- the ladder's rules scored here against the ladder's own runs
    agree = {}
    if not a.limit:
        for target, T in out["targets"].items():
            p = RUNS / LADDER_RUN[target] / "summary.json"
            if not p.exists():
                continue
            ref_ = json.loads(p.read_text())
            for g in regimes:
                if f"{g}_all" in ref_["closed_loop"]:
                    agree[f"{target}/{g}"] = max(abs(T["views"][g]["closed_loop"][r]["lost_to_truth"] - ref_["closed_loop"][f"{g}_all"][r]["lost_to_truth"])
                                                 for r in LADDER_RULES if r in T["rules"])
    out["agrees_with_ladder"] = agree
    out["seconds"] = time.perf_counter() - t0
    out["seconds_cold"] = dict(fitting_the_fleets=t_know, scoring=t_score)
    d = RUNS / run
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.json").write_text(json.dumps(out, indent=2))
    text = report(out)
    (d / "report.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"\n[x21] {out['seconds']:.0f} s, written to {d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
