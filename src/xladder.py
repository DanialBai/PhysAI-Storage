"""Planning and scoring shared by every embodiment.

A rule, whatever the technology, ends in the same act: each year keep the asset
held, buy one from a menu, or (where the world allows it) hold nothing. What
differs between rules is what they BELIEVE each choice will be worth; what
differs between technologies is where those beliefs come from. This module
holds the part that does not differ:

    plan      the first action of the plan that maximises believed value to the
              horizon, by dynamic programming over (size, age)
    oracle    the same recursion on true values with the whole future known,
              as tables, for the evaluator only
    q_star    the true value of one action followed by the oracle
    first_asset   the oracle's tables for an asset that is not on the menu: the
              one a site starts with, when it differs from what can be bought
    clustered a bootstrap interval that resamples sites, not site-years

VALUES are per year and may be savings (the battery: a bill avoided, with
"hold nothing" worth zero) or costs with their sign changed (the tank: hot
water has to be supplied, so there is no "hold nothing"; pass retire=False).
A purchase commits the annuity of its price for ten years, or for the years
that remain if fewer.

The functions were lifted out of x08_evaluate.py without changing the order of
any arithmetic: x08 run through this module returns its earlier record digit
for digit.
"""
from __future__ import annotations

import numpy as np

ANNUITY_YEARS = 10
KEEP, RETIRE = "keep", "retire"


def plan(Rn, Rk, price, cap, crf, retire=True):
    """First action of the plan that maximises believed net value to the horizon.

    Rn[size, age]  believed value a year of an asset bought from now on
    Rk[k]          believed value a year of the asset held, k years ahead (None if none is held)
    cap[size]      what the price is charged on (kWh)
    Returns KEEP, RETIRE or a size index."""
    NS, K = Rn.shape
    left = np.minimum(ANNUITY_YEARS, K - np.arange(K))
    Vn = np.zeros((NS, K + 1))             # value holding a bought asset of (size, age), before acting
    V0 = 0.0                               # value holding nothing
    Vo = 0.0                               # value holding the present asset
    for k in range(K - 1, -1, -1):
        buy = Rn[:, 0] - price * crf * cap * left[k] + Vn[:, 1]
        if k == 0:
            options = ([(V0, RETIRE)] if retire else []) + [(float(buy[i]), i) for i in range(NS)]
            if Rk is not None:
                options.insert(0, (float(Rk[0] + Vo), KEEP))          # ties go to keeping
            return max(options, key=lambda o: o[0])[1]
        V0n = max(V0, float(buy.max())) if retire else float(buy.max())
        nxt = np.zeros((NS, K + 1))
        nxt[:, :K] = np.maximum(Rn + Vn[:, 1:], V0n)
        if Rk is not None:
            Vo = max(float(Rk[k] + Vo), V0n)
        Vn, V0 = nxt, V0n


def oracle(r, price, cap, crf, retire=True):
    """Full information, whole future known. r[year, size, age] is the true value a year.
    Returns (r, Vn, V0): Vn[t, size, age] is the value before acting in year t holding that asset;
    V0[t] is the value before acting with nothing held (or, without retirement, the value of the
    best purchase)."""
    T, NS, A = r.shape
    Vn = np.zeros((T + 1, NS, A + 1))
    V0 = np.zeros(T + 1)
    for t in range(T - 1, -1, -1):
        buy = r[t][:, 0] - price * crf * cap * min(ANNUITY_YEARS, T - t) + Vn[t + 1][:, 1]
        V0[t] = max(V0[t + 1], float(buy.max())) if retire else float(buy.max())
        Vn[t][:, :A] = np.maximum(r[t] + Vn[t + 1][:, 1:], V0[t])
    return r, Vn, V0


def q_star(tab, t, b, a0, action, price, cap, crf):
    """True value of `action` in year t holding (size b, age a0), the oracle acting afterwards."""
    r, Vn, V0 = tab
    T = r.shape[0]
    if action == KEEP:
        return float(r[t][b, a0] + Vn[t + 1][b, a0 + 1])
    if action == RETIRE:
        return float(V0[t + 1])
    return float(r[t][action, 0] - price * crf * cap[action] * min(ANNUITY_YEARS, T - t)
                 + Vn[t + 1][action, 1])


def first_asset(rf, tab, retire=True):
    """Tables for the asset a site starts with, when it is not one of the menu's.
    rf[year, age] is its true value a year. Returns Vf[year, age], its value before acting.
    Giving it up means the best purchase of that year (or nothing, if the world allows)."""
    r, Vn, V0 = tab
    T, A = rf.shape
    Vf = np.zeros((T + 1, A + 1))
    for t in range(T - 1, -1, -1):
        Vf[t, :A] = np.maximum(rf[t] + Vf[t + 1, 1:], V0[t])
    return Vf


def q_first(rf, Vf, tab, t, a0, action, price, cap, crf):
    """True value of `action` in year t holding the first asset at age a0."""
    if action == KEEP:
        return float(rf[t, a0] + Vf[t + 1, a0 + 1])
    return q_star(tab, t, None, None, action, price, cap, crf)


def clustered(values, weights, clusters, rng, B=2000):
    """Weighted mean and a 95% interval from resampling clusters."""
    ids, inv = np.unique(clusters, return_inverse=True)
    num = np.bincount(inv, weights=values * weights, minlength=len(ids))
    den = np.bincount(inv, weights=weights, minlength=len(ids))
    pick = rng.integers(0, len(ids), size=(B, len(ids)))
    bs = num[pick].sum(axis=1) / den[pick].sum(axis=1)
    return float((values * weights).sum() / weights.sum()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def rank_corr(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])
