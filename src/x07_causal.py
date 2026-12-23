#!/usr/bin/env python3
"""X07 --- what a pack actually earns: dispatch by a controller that cannot see ahead.

WHY
    In version 1 of the battery world a pack's realised bill was the optimum of
    the dispatch programme, with the whole year known in advance. The shortfall
    an operator saw was then an exact function of age, and a home's own two or
    three settlements were enough to learn it. Real controllers do not know
    tomorrow. This module replaces the realised bill by that of a causal
    controller, run on the same real profiles. The operator's quote is still
    the programme's optimum for an as-new pack, as before. The difference
    between the two is no longer injected: it is computed, it is there from the
    day a pack is installed, and it moves from year to year with how
    predictable that year's days were.

THE CONTROLLER (chosen; every quantity it reads is known to it at the time)
    always         charge from photovoltaic surplus
    outside the peak months (April, May, September, October: one price all day)
                   discharge to any deficit
    in the peak months
      target       before the evening peak, hold enough to cover the largest
                   peak-window deficit of the past seven days, or the whole
                   pack if that is smaller
      top-up       in the two hours before the peak, charge from the grid up
                   to the target
      peak hours   discharge to any deficit
      other hours  discharge only what the pack holds above a reserve. The
                   reserve is the next peak's target, unless yesterday's
                   surplus before the peak would by itself have refilled it,
                   in which case there is no reserve.
    It runs on the pack as it really is: true capacity, power and efficiency.

    The structure is that of the programme's own optimum for a two-price day
    (store surplus; cover the peak; spend the rest only if it will come back),
    with yesterday and the past week standing in for knowledge of today.

WHAT THIS WRITES
    data/runs/x07_causal/labels.npz
        jc[home, year, size, age]   realised bill, every age 0..15 whether or
                                    not a pack of that age can exist that year
        cyc[home, year, size, age]  equivalent full cycles
    Ages beyond those a pack can reach are needed by the planning rules, which
    ask what a pack of a given age would earn on the last metered year.

Capacity fade still counts cycles from the as-new pack's planned dispatch
(version 1's definition), so the two versions share one fade for every pack.

Run:  conda run --no-capture-output -n fleet python src/x07_causal.py [--check] [--jobs 12]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from x05_world import C_RATE, SIZES, T_YEARS, World, eta_one_way  # noqa: E402
from xcommon import RUNS, TARIFF, DEFAULT_TARIFF, month_of_hour  # noqa: E402

RUN = "x07_causal"
OUT = RUNS / RUN
V1 = RUNS / "x05_battery" / "labels.npz"
PEAK0, PEAK1 = TARIFF[DEFAULT_TARIFF]["peak_hours"]          # 15, 21
TOPUP = (PEAK0 - 2, PEAK0 - 1)                               # the two hours before the peak
LOOKBACK = 7                                                 # days of peak deficit remembered
A = T_YEARS                                                  # ages 0..15
_W = _L = None


def world():
    global _W, _L
    if _W is None:
        _W = World()
        L = np.load(V1, allow_pickle=False)
        _L = {int(hi): L["efc"][k] for k, hi in enumerate(L["home_index"])}
    return _W, _L


def forecasts(net):
    """What the controller remembers. net: (years, 8760) -> two (years, 365) arrays.

    bhat[d]  the largest peak-window deficit of the previous LOOKBACK days
    ahat[d]  the surplus before the peak on the previous day
    The world's years follow one another, so memory carries across the year
    boundary. On the very first day there is nothing to remember: the target is
    then the whole pack and no surplus is assumed.
    """
    Y = net.shape[0]
    d = net.reshape(Y, 365, 24)
    B = np.clip(d[:, :, PEAK0:PEAK1], 0, None).sum(axis=2).ravel()
    S = np.clip(-d[:, :, :PEAK0], 0, None).sum(axis=2).ravel()
    bhat = np.full(B.size, np.inf)
    for k in range(1, B.size):
        bhat[k] = B[max(0, k - LOOKBACK):k].max()
    ahat = np.concatenate([[0.0], S[:-1]])
    return bhat.reshape(Y, 365), ahat.reshape(Y, 365)


def simulate(net, E, P, eta, p_imp, p_exp, peak_day):
    """Run the controller. net: (Y, 8760). E, P, eta: (Y, I) packs per year.
    Returns the year's bill and the energy drawn from the store, both (Y, I)."""
    Y, I = E.shape
    bhat, ahat = forecasts(net)
    target = np.minimum(E[:, None, :], bhat[:, :, None] / eta[:, None, :])        # (Y, 365, I)
    refilled = eta[:, None, :] * ahat[:, :, None] >= target                       # surplus alone would do
    reserve_all = np.where(refilled, 0.0, target)
    x = np.zeros((Y, I))
    bill = np.zeros((Y, I))
    out = np.zeros((Y, I))
    zero = np.zeros((Y, I))
    for d in range(365):
        pk = bool(peak_day[d])
        nd = min(d + 1, 364)
        pk_next = bool(peak_day[nd])
        tgt = target[:, d]
        res_before = reserve_all[:, d] if pk else zero
        res_after = reserve_all[:, nd] if pk_next else zero
        for hod in range(24):
            h = d * 24 + hod
            n = net[:, h][:, None]
            sur = np.maximum(-n, 0.0)
            dfc = np.maximum(n, 0.0)
            c = np.minimum(np.minimum(sur, P), (E - x) / eta)                     # from surplus, always
            x = x + eta * c
            imp = dfc
            if pk and hod in TOPUP:
                g = np.minimum(np.maximum(tgt - x, 0.0) / eta / (PEAK0 - hod), P - c)
                g = np.maximum(g, 0.0)
                x = x + eta * g
                imp = imp + g
                reserve = tgt                                                     # do not spend what was just bought
            elif pk and PEAK0 <= hod < PEAK1:
                reserve = zero
            elif hod >= PEAK1:
                reserve = res_after
            else:
                reserve = res_before
            dis = np.minimum(np.minimum(dfc, P), np.maximum(x - reserve, 0.0) * eta)
            x = x - dis / eta
            bill += p_imp[h] * (imp - dis) - p_exp[h] * (sur - c)
            out += dis / eta
    return bill, out


def packs(W, efc, i):
    """True capacity, power and efficiency of every size at every age, for home i."""
    E = np.array([[s * W.soh(i, efc[si], a) for a in range(A)] for si, s in enumerate(SIZES)])
    eta = np.array([eta_one_way(a) for a in range(A)])
    return E, E * C_RATE, np.broadcast_to(eta, E.shape).copy()


def solve_home(i):
    W, L = world()
    E, P, eta = packs(W, L[int(i)], i)                                            # (S, A)
    I = E.size
    net = np.stack([W.net(i, t) for t in range(T_YEARS)])
    peak_day = np.isin(month_of_hour()[::24], TARIFF[DEFAULT_TARIFF]["peak_months"])
    rep = lambda v: np.broadcast_to(v.reshape(1, I), (T_YEARS, I)).copy()
    bill, out = simulate(net, rep(E), rep(P), rep(eta), W.p_imp, W.p_exp, peak_day)
    shape = (T_YEARS, len(SIZES), A)
    return int(i), bill.reshape(shape), (out / rep(E)).reshape(shape)


def check(n=6):
    """Is the controller sane, and how far is it from the programme's optimum?"""
    W, L = world()
    V = np.load(V1, allow_pickle=False)
    row = {int(hi): k for k, hi in enumerate(V["home_index"])}
    rng = np.random.default_rng(3)
    fails = []
    gaps, neg = [], 0
    t0 = time.perf_counter()
    for i in rng.choice(W.n, n, replace=False):
        _, bill, cyc = solve_home(int(i))
        r = row[int(i)]
        j0, jb = V["j0"][r], V["jb"][r]                                           # (T,), (T, S)
        # the programme's optimum is a lower bound on any controller's bill
        if np.any(bill[:, :, 0] < jb - 1e-6):
            fails.append(f"home {i}: controller beats the optimum")
        lp_save = j0[:, None] - jb
        real_save = j0[:, None] - bill[:, :, 0]
        gaps.append(1.0 - real_save / lp_save)                                    # share of the quote not earned, as new
        neg += int((j0[:, None, None] - bill < 0).sum())
        # an aged pack must not earn more than the same pack younger, on the same year, by much
        if np.any(np.diff(bill, axis=2) < -25.0):
            fails.append(f"home {i}: an older pack earns notably more than a younger one")
    g = np.array(gaps)                                                            # (n, T, S)
    sec = (time.perf_counter() - t0) / n
    print(f"{n} homes, {sec:.2f} s per home")
    print("share of the as-new quote the controller does not earn, by size (median, p10-p90 over home-years):")
    for si, s in enumerate(SIZES):
        v = g[:, :, si].ravel()
        print(f"   {s:>5} kWh   {100 * np.median(v):5.1f}%   ({100 * np.percentile(v, 10):.1f} - {100 * np.percentile(v, 90):.1f})")
    yr = g[:, :, 1]
    print(f"7 kWh: spread between homes of the mean gap {100 * yr.mean(axis=1).std():.1f} points; "
          f"year-to-year spread within a home {100 * yr.std(axis=1).mean():.1f} points")
    print(f"home-year-pack cases where holding the pack costs money: {neg}")
    print(f"{len(fails)} failures", *fails, sep="\n   " if fails else "")
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    if a.check:
        return check()
    W, L = world()
    OUT.mkdir(parents=True, exist_ok=True)
    from joblib import Parallel, delayed
    t0 = time.perf_counter()
    res = Parallel(n_jobs=a.jobs, backend="loky")(delayed(solve_home)(i) for i in sorted(L))
    idx = np.array([r[0] for r in res])
    jc = np.stack([r[1] for r in res])
    cyc = np.stack([r[2] for r in res])
    np.savez_compressed(OUT / "labels.npz", home_index=idx, jc=jc, cyc=cyc, sizes=np.array(SIZES))
    V = np.load(V1, allow_pickle=False)
    assert np.array_equal(V["home_index"], idx)
    j0, jb = V["j0"], V["jb"]
    gap = 1.0 - (j0[:, :, None] - jc[:, :, :, 0]) / (j0[:, :, None] - jb)
    summary = dict(
        run=RUN, homes=int(len(idx)), packs_simulated=int(jc.size), seconds=time.perf_counter() - t0,
        controller=dict(lookback_days=LOOKBACK, topup_hours=list(TOPUP), peak_hours=[PEAK0, PEAK1]),
        beats_optimum=int((jc[:, :, :, 0] < jb - 1e-6).sum()),
        share_of_quote_not_earned_as_new={f"{s:g}": dict(median=float(np.median(gap[:, :, k])),
                                                         p10=float(np.percentile(gap[:, :, k], 10)),
                                                         p90=float(np.percentile(gap[:, :, k], 90)),
                                                         sd_between_homes=float(gap[:, :, k].mean(axis=1).std()),
                                                         sd_within_home=float(gap[:, :, k].std(axis=1).mean()))
                                          for k, s in enumerate(SIZES)},
        holding_costs_money=int((j0[:, :, None, None] - jc < 0).sum()))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
