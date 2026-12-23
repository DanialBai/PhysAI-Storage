#!/usr/bin/env python3
"""X17 --- labels of the hydrogen world: what the operator's model quotes, and what a unit really earns.

THE CLOCK AND THE CONDITION
    hours[home, size, 2]         hours a year the electrolyser and the fuel cell
                                 run above a tenth of their rating: the as-new
                                 unit, under the controller below, on the home's
                                 three metered years at their base level
    retained[home, size, age]    F, the share of the as-new round trip a unit of
                                 that size keeps at that age at this home
                                 (x16_h2_world.retained)

THE QUOTE (the operator's model, priced for any condition it may believe)
    jg[home, year, size, F]      the dispatch programme's optimum for a unit of
                                 that size keeping the share F, on the year's
                                 profile, for every F on x16's grid. The last
                                 grid point, F = 1, is the as-new quote. Solved
                                 from the survey year (the year before the unit
                                 goes in) on; earlier years are left empty.
    dj[home, year, size, 5]      as new: the derivative of that bill with
                                 respect to store, electrolyser rating, fuel-
                                 cell rating and the two efficiencies. The
                                 ladder does not read them; they are the
                                 channel coordinates of the transfer experiments.

WHAT A UNIT REALLY EARNS (a controller that cannot see ahead, on the unit as it is)
    jc[home, year, size, age]    the realised bill, every age 0..15 in every
                                 year, whether or not a unit of that age can
                                 exist then: the planning rules ask what a unit
                                 of a given age would earn on the last year seen
    j0[home, year]               the bill with no unit

THE SAME ON THE YEAR AN OPERATOR REBUILDS FROM MONTHLY TOTALS (x10_views, unchanged)
    j0_monthly, jg_monthly, jc_monthly, from the installation year on. jc_monthly
    is read only by the evaluation's `truth` rule, which has to forecast from
    the same profile as every other rule of the view.

THE CONTROLLER (chosen; it reads nothing it could not know at the time)
    always       send photovoltaic surplus to the electrolyser while the store
                 has room
    never        buy electricity to make hydrogen: at a round trip of a third
                 even the peak price does not pay for off-peak electricity
    peak hours   run the fuel cell against any deficit
    other hours  run it only on hydrogen held above a reserve. In the peak
                 months the reserve is what the largest peak-window deficit of
                 the past seven days would need, unless yesterday's surplus
                 before the peak would by itself have made that much, in which
                 case there is none; outside the peak months there is none.
                 And only while it pays: a kWh of surplus exported earns the
                 feed-in price, and returned through hydrogen off-peak it saves
                 the round trip times the off-peak price. A unit whose round
                 trip has fallen below their ratio keeps its hydrogen for the
                 peak.
    It runs on the unit as it really is and knows its own efficiencies, as the
    battery's controller (x07) knows its pack. The structure is x07's, without
    the top-up from the grid.

Run:  conda run --no-capture-output -n fleet python src/x17_h2_labels.py --check
      conda run --no-capture-output -n fleet python src/x17_h2_labels.py --jobs 12 [--homes N] [--merge]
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

from x02_dispatch import bill_without_storage, dispatch  # noqa: E402
from x10_views import clean, view_net  # noqa: E402
from x16_h2_world import (CRF, ETA_EL, ETA_FC, F_GRID, FADE_EL, FADE_FC, ON, PATTERN, PRICES, REF_PRICE, RUN, SIZES,  # noqa: E402
                          STORE_PER_KW, T_YEARS, VERSION, H2World, retained, unit)
from xcommon import DEFAULT_TARIFF, RUNS, TARIFF, month_of_hour  # noqa: E402

OUT = RUNS / RUN
HOMES = OUT / "homes"
VIEWS = ("monthly",)
PEAK0, PEAK1 = TARIFF[DEFAULT_TARIFF]["peak_hours"]          # 15, 21
P_OFF, P_EXP = TARIFF[DEFAULT_TARIFF]["off_peak"], TARIFF[DEFAULT_TARIFF]["feed_in"]
LOOKBACK = 7                                                 # days of peak deficit remembered
A = T_YEARS                                                  # ages 0..15
NS, NF = len(SIZES), len(F_GRID)
_S = None


def setup():
    """Per-worker state. Never call it in the parent: the solver cannot be sent to a worker."""
    global _S
    if _S is None:
        from x02_fast import HotDispatch
        W = H2World()
        peak_day = np.isin(month_of_hour()[::24], TARIFF[DEFAULT_TARIFF]["peak_months"])
        _S = (W, HotDispatch(len(W.p_imp)), peak_day)
    return _S


def simulate(net, E, Pc, Pd, ec, ed, p_imp, p_exp, peak_day):
    """Run the controller. net: (Y, 8760), years that follow one another. E, Pc, Pd, ec, ed: (Y, I),
    the store, the two ratings and the two efficiencies of I units in each year.
    -> the year's bill, hours the electrolyser ran, hours the fuel cell ran, electricity the fuel
    cell delivered; all (Y, I). Every year starts with an empty store."""
    Y, I = E.shape
    d3 = net.reshape(Y, 365, 24)
    B = np.clip(d3[:, :, PEAK0:PEAK1], 0, None).sum(axis=2).ravel()
    bhat = np.full(B.size, np.inf)                           # nothing to remember on the very first day
    for k in range(1, B.size):
        bhat[k] = B[max(0, k - LOOKBACK):k].max()
    bhat = bhat.reshape(Y, 365)
    # what yesterday's surplus before the peak would have put through this electrolyser
    pre = np.clip(-d3[:, :, :PEAK0], 0, None)                                           # (Y, 365, 15)
    took = np.minimum(pre[:, :, :, None], Pc[:, None, None, :]).sum(axis=2)             # (Y, 365, I)
    took = np.concatenate([np.zeros((1, I)), took.reshape(Y * 365, I)[:-1]]).reshape(Y, 365, I)
    target = np.minimum(E[:, None, :], bhat[:, :, None] / ed[:, None, :])               # hydrogen wanted before the peak
    reserve_all = np.where(ec[:, None, :] * took >= target, 0.0, target)
    pays = ec * ed * P_OFF > P_EXP                                                      # does cycling outside the peak pay?
    x = np.zeros((Y, I))
    bill = np.zeros((Y, I))
    h_el, h_fc, out = np.zeros((Y, I)), np.zeros((Y, I)), np.zeros((Y, I))
    zero = np.zeros((Y, I))
    for d in range(365):
        pk = bool(peak_day[d])
        nd = min(d + 1, 364)
        res_before = reserve_all[:, d] if pk else zero
        res_after = reserve_all[:, nd] if bool(peak_day[nd]) else zero
        for hod in range(24):
            h = d * 24 + hod
            n = net[:, h][:, None]
            sur = np.maximum(-n, 0.0)
            dfc = np.maximum(n, 0.0)
            c = np.minimum(np.minimum(sur, Pc), (E - x) / ec)                           # from surplus, always
            x = x + ec * c
            if pk and PEAK0 <= hod < PEAK1:
                dis = np.minimum(np.minimum(dfc, Pd), x * ed)
            else:
                reserve = res_after if hod >= PEAK1 else res_before
                dis = np.where(pays, np.minimum(np.minimum(dfc, Pd), np.maximum(x - reserve, 0.0) * ed), 0.0)
            x = x - dis / ed
            bill += p_imp[h] * (dfc - dis) - p_exp[h] * (sur - c)
            h_el += c > ON * Pc
            h_fc += dis > ON * Pd
            out += dis
    return bill, h_el, h_fc, out


def clock(W, i, peak_day):
    """Hours a year each stack of the as-new unit runs, by size -> (S, 2)."""
    net = np.stack([W.base_net(i, y) for y in range(3)])
    size = np.tile(np.array(SIZES), (3, 1))
    one = np.ones_like(size)
    _, h_el, h_fc, _ = simulate(net, STORE_PER_KW * size, size, size, ETA_EL * one, ETA_FC * one, W.p_imp, W.p_exp, peak_day)
    return np.column_stack([h_el.mean(axis=0), h_fc.mean(axis=0)])


def units(W, i, hours):
    """The true store, ratings and efficiencies of every size at every age at home i: five (S, A) arrays, and F."""
    F = np.array([[float(retained(W.kappa_h2[i], a, hours[si, 0], hours[si, 1])) for a in range(A)] for si in range(NS)])
    r = np.sqrt(F)
    size = np.array(SIZES)[:, None] * np.ones((1, A))
    return STORE_PER_KW * size, size, size.copy(), ETA_EL * r, ETA_FC * r, F


def quotes(hot, W, net, sens=False):
    """jg[size, F] on one profile, each solve started from the one before it (the grid is walked down
    for one size and up for the next); dj[size, 5] as new, if asked."""
    jg = np.full((NS, NF), np.nan)
    dj = np.full((NS, 5), np.nan)
    down = True
    for si, s in enumerate(SIZES):
        for fi in (range(NF - 1, -1, -1) if down else range(NF)):
            want = sens and fi == NF - 1
            J, _, dJ = hot.solve(net, W.p_imp, W.p_exp, unit(s, F_GRID[fi]), sensitivities=want)
            jg[si, fi] = J
            if want and dJ is not None:
                dj[si] = (dJ["e_kwh"], dJ["p_c_kw"], dJ["p_d_kw"], dJ["eta_c"], dJ["eta_d"])
        down = not down
    return jg, dj


def solve_home(i):
    W, hot, peak_day = setup()
    c = int(W.customers[i])
    path = HOMES / f"h{c:03d}.npz"
    if path.exists():
        return c, 0, 0.0
    t0 = time.perf_counter()
    hours = clock(W, i, peak_day)
    E, Pc, Pd, ec, ed, F = units(W, i, hours)
    I = E.size
    rep = lambda v, n: np.broadcast_to(v.reshape(1, I), (n, I)).copy()
    inst = int(W.install[i])
    survey = max(inst - 1, 0)
    solves = 0

    # ---- the true profile: the controller in every world year, the quote from the survey year on
    nets = np.stack([W.net(i, t) for t in range(T_YEARS)])
    j0 = np.array([bill_without_storage(nets[t], W.p_imp, W.p_exp) for t in range(T_YEARS)])
    jg = np.full((T_YEARS, NS, NF), np.nan)
    dj = np.full((T_YEARS, NS, 5), np.nan)
    for t in range(survey, T_YEARS):                             # nothing reads a quote from before the survey year
        jg[t], dj[t] = quotes(hot, W, nets[t], sens=True)
        solves += NS * NF
    T = T_YEARS
    bill, _, _, out = simulate(nets, rep(E, T), rep(Pc, T), rep(Pd, T), rep(ec, T), rep(ed, T), W.p_imp, W.p_exp, peak_day)
    res = dict(customer=c, install=inst, survey=survey, hours=hours, retained=F, j0=j0, jg=jg, dj=dj,
               jc=bill.reshape(T, NS, A), fc_out=out.reshape(T, NS, A))

    # ---- the year the operator rebuilds from totals, from the installation year on
    shape_l, off_l = clean(W.load(i, survey))
    shape_p, off_p = clean(W.pv(i, survey))
    res["cleaned"] = np.array([off_l, off_p])
    years = list(range(inst, T_YEARS))
    n = len(years)
    for view in VIEWS:
        vj0 = np.full(T_YEARS, np.nan)
        vjg = np.full((T_YEARS, NS, NF), np.nan)
        vjc = np.full((T_YEARS, NS, A), np.nan)
        vnets = []
        for s in years:
            net = view_net(W, i, s, survey, (shape_l, shape_p), view)
            vnets.append(net)
            vj0[s] = bill_without_storage(net, W.p_imp, W.p_exp)
            vjg[s], _ = quotes(hot, W, net)
            solves += NS * NF
        bill, _, _, _ = simulate(np.stack(vnets), rep(E, n), rep(Pc, n), rep(Pd, n), rep(ec, n), rep(ed, n),
                                 W.p_imp, W.p_exp, peak_day)
        vjc[inst:] = bill.reshape(n, NS, A)
        res[f"j0_{view}"], res[f"jg_{view}"], res[f"jc_{view}"] = vj0, vjg, vjc
    sec = time.perf_counter() - t0
    HOMES.mkdir(parents=True, exist_ok=True)
    tmp = HOMES / f"h{c:03d}.tmp.npz"
    np.savez_compressed(tmp, solves=solves, seconds=sec, **res)
    os.replace(tmp, path)
    return c, solves, sec


def check(n=6):
    """Is the controller sane, how far is it from the programme's optimum on the unit as it is, and
    is reading the quote between grid points good enough? Exact solves on a few homes."""
    W, hot, peak_day = setup()
    rng = np.random.default_rng(3)
    fails, gaps, interp, ref_worst = [], [], [], 0.0
    t0 = time.perf_counter()
    for i in rng.choice(W.n, n, replace=False):
        i = int(i)
        hours = clock(W, i, peak_day)
        E, Pc, Pd, ec, ed, F = units(W, i, hours)
        I = E.size
        T = T_YEARS
        rep = lambda v: np.broadcast_to(v.reshape(1, I), (T, I)).copy()
        nets = np.stack([W.net(i, t) for t in range(T)])
        bill, h_el, h_fc, _ = simulate(nets, rep(E), rep(Pc), rep(Pd), rep(ec), rep(ed), W.p_imp, W.p_exp, peak_day)
        bill = bill.reshape(T, NS, A)
        if np.any(np.diff(F, axis=1) > 1e-12) or F.min() < 0.5 - 1e-12 or not np.allclose(F[:, 0], 1.0):
            fails.append(f"home {i}: the condition is not a non-increasing share starting at one")
        inst = int(W.install[i])
        for t in (inst, min(inst + 5, T - 1), T - 1):
            j0 = bill_without_storage(nets[t], W.p_imp, W.p_exp)
            grids, _ = quotes(hot, W, nets[t])
            if np.any(grids[1:] > grids[:-1] + 1e-6):
                fails.append(f"home {i} year {t}: a bigger unit costs more in the same condition")
            for si, s in enumerate(SIZES):
                grid = grids[si]
                if np.any(np.diff(grid) > 1e-6):
                    fails.append(f"home {i} year {t} size {s}: the quote rises as the round trip falls")
                for age in sorted({0, t - inst, min(t - inst + 6, A - 1)}):
                    st = unit(s, F[si, age])
                    exact = hot.solve(nets[t], W.p_imp, W.p_exp, st)[0]
                    real = bill[t, si, age]
                    if real < exact - 1e-6:
                        fails.append(f"home {i} year {t} size {s} age {age}: the controller beats the optimum ({real:.2f} < {exact:.2f})")
                    if real > j0 + 1e-6:
                        fails.append(f"home {i} year {t} size {s} age {age}: holding the unit costs money")
                    gaps.append((real - exact, j0 - exact, F[si, age]))
                    interp.append(abs(float(np.interp(F[si, age], F_GRID, grid)) - exact))
            # the reference solver on one programme
            st = unit(SIZES[1], F[1, min(t - inst + 6, A - 1)])
            ref = dispatch(nets[t], W.p_imp, W.p_exp, st, sensitivities=False).J
            got = hot.solve(nets[t], W.p_imp, W.p_exp, st)[0]
            ref_worst = max(ref_worst, abs(ref - got) / max(abs(ref), 1.0))
    G = np.array(gaps)
    share = G[:, 0] / np.maximum(G[:, 1], 1e-9)
    print(f"{n} homes, three years each, {time.perf_counter() - t0:.0f} s")
    print(f"the controller above the optimum on the unit as it is: median A$ {np.median(G[:, 0]):.1f} a year "
          f"(p10 {np.percentile(G[:, 0], 10):.1f}, p90 {np.percentile(G[:, 0], 90):.1f}); as a share of the optimum's saving "
          f"{100 * np.median(share):.1f}% (p90 {100 * np.percentile(share, 90):.1f}%)")
    print(f"reading the quote between grid points: worst error A$ {np.max(interp):.2f}, median {np.median(interp):.2f}")
    print(f"hot-started solver against the reference: worst relative difference in the bill {ref_worst:.2e}")
    if ref_worst > 1e-7:
        fails.append("the hot-started solver disagrees with the reference")
    print(f"{len(fails)} failures", *fails, sep="\n   " if fails else "")
    return 1 if fails else 0


def spread(x):
    x = np.asarray(x, dtype=float)
    q = np.percentile(x, [10, 50, 90])
    return dict(n=int(x.size), p10=float(q[0]), median=float(q[1]), p90=float(q[2]), mean=float(x.mean()))


def decision_profile(inst, j0, jc, first_quote, cap, prices, ref):
    """What the truth alone says about the decision, before any rule is scored: the size the first
    asset gets at the reference price, and at each price how often the full-information optimum keeps
    that asset and what it buys instead. inst[home], j0[home, year], jc[home, year, size, age],
    first_quote[home, size] (the as-new quoted saving in the survey year)."""
    import xladder as ladder
    cap = np.asarray(cap, dtype=float)
    b0 = np.argmax(first_quote - ref * CRF * cap, axis=1)
    out = dict(first_size={f"{c:g}": int((b0 == k).sum()) for k, c in enumerate(cap)}, by_price={})
    for p in prices:
        keep = n = 0
        bought = np.zeros(len(cap), int)
        for h in range(len(inst)):
            t0 = int(inst[h])
            if T_YEARS - t0 - 1 <= 0:
                continue
            tab = ladder.oracle(j0[h][:, None, None] - jc[h], p, cap, CRF)
            for t in range(t0 + 1, T_YEARS):                         # one step, holding the first asset
                a0 = t - t0
                keep += abs(ladder.q_star(tab, t, int(b0[h]), a0, ladder.KEEP, p, cap, CRF) - float(tab[1][t][b0[h], a0])) < 1e-9
                n += 1
            b, tb = int(b0[h]), t0                                   # closed loop: what the optimum does
            for t in range(t0 + 1, T_YEARS):
                opts = [(ladder.q_star(tab, t, b, t - tb, ladder.KEEP, p, cap, CRF), ladder.KEEP)] if b is not None else []
                opts += [(ladder.q_star(tab, t, None, None, ladder.RETIRE, p, cap, CRF), ladder.RETIRE)]
                opts += [(ladder.q_star(tab, t, None, None, k, p, cap, CRF), k) for k in range(len(cap))]
                act = max(opts, key=lambda o: o[0])[1]               # ties go to keeping, then to holding nothing
                if act == ladder.RETIRE:
                    b = None
                elif act != ladder.KEEP:
                    b, tb = int(act), t
                    bought[b] += 1
        out["by_price"][str(p)] = dict(optimum_keeps_first_asset=float(keep / n), buys_per_home=float(bought.sum() / len(inst)),
                                       buys_by_size=bought.tolist())
    return out


def merge():
    W = H2World()
    have = [i for i in range(W.n) if (HOMES / f"h{int(W.customers[i]):03d}.npz").exists()]
    if not have:
        print("[x17] nothing to merge")
        return 1
    parts = [np.load(HOMES / f"h{int(W.customers[i]):03d}.npz") for i in have]
    stack = lambda k: np.stack([p[k] for p in parts])
    idx = np.array(have)
    keys = ["hours", "retained", "j0", "jg", "dj", "jc", "fc_out", "cleaned"] + [f"{a}_{v}" for v in VIEWS for a in ("j0", "jg", "jc")]
    arr = {k: stack(k) for k in keys}
    inst, survey = stack("install"), stack("survey")
    ev, pool = W.split()
    reserved = np.isin(idx, ev)
    np.savez_compressed(OUT / "labels.npz", home_index=idx, customer=W.customers[idx], install=inst, survey=survey,
                        kappa=W.kappa_h2[idx], reserved=reserved, sizes=np.array(SIZES), f_grid=np.array(F_GRID),
                        version=np.array(VERSION), **arr)

    j0, jg, jc, F, hours = arr["j0"], arr["jg"], arr["jc"], arr["retained"], arr["hours"]
    pat = np.array(PATTERN)
    yy = np.arange(T_YEARS)[None, :]
    quoted = yy >= survey[:, None]                                            # the years a quote was solved for
    live = (yy >= inst[:, None]) & (yy != survey[:, None])
    same = pat[None, :] == pat[survey][:, None]
    intact = (arr["cleaned"].sum(axis=1) == 0)[:, None] & np.ones((1, T_YEARS), bool)
    new = j0[:, :, None] - jg[:, :, :, -1]                                    # as-new quoted saving (home, year, size)
    real_new = j0[:, :, None] - jc[:, :, :, 0]
    gap = 1.0 - real_new / new                                                # empty before the survey year
    kept = (j0[:, :, None, None] - jg) / new[:, :, :, None]
    rate = W.kappa_h2[idx][:, None] * (FADE_EL * hours[:, :, 0] + FADE_FC * hours[:, :, 1]) / 1000.0     # % of round trip a year
    k1 = SIZES.index(1.0)
    summary = dict(
        run=RUN, world=VERSION, homes=len(have), homes_in_world=int(W.n),
        solves=int(sum(int(p["solves"]) for p in parts)), core_seconds=float(sum(float(p["seconds"]) for p in parts)),
        failed_solves=int(np.isnan(jg[quoted]).sum() + sum(int(np.isnan(arr[f"jg_{v}"][live]).sum()) for v in VIEWS)),
        sizes=list(SIZES), f_grid=list(F_GRID), home_years_quoted=int(quoted.sum()),
        as_new_saving_by_size={f"{s:g}": spread(new[:, :, k][quoted]) for k, s in enumerate(SIZES)},
        saving_kept_by_round_trip_retained={f"{F_:g}": float(np.median(kept[:, :, :, fi][quoted]))
                                            for fi, F_ in enumerate(F_GRID)},
        controller=dict(
            lookback_days=LOOKBACK, peak_hours=[PEAK0, PEAK1],
            beats_optimum_as_new=int((jc[:, :, :, 0] < jg[:, :, :, -1] - 1e-6).sum()),
            holding_costs_money=int((j0[:, :, None, None] - jc < -1e-6).sum()),
            share_of_quote_not_earned_as_new={f"{s:g}": dict(median=float(np.median(gap[:, :, k][quoted])),
                                                              p10=float(np.percentile(gap[:, :, k][quoted], 10)),
                                                              p90=float(np.percentile(gap[:, :, k][quoted], 90)),
                                                              sd_between_homes=float(np.nanmean(gap[:, :, k], axis=1).std()),
                                                              sd_within_home=float(np.nanstd(gap[:, :, k], axis=1).mean()))
                                              for k, s in enumerate(SIZES)}),
        clock=dict(electrolyser_hours_a_year={f"{s:g}": spread(hours[:, k, 0]) for k, s in enumerate(SIZES)},
                   fuel_cell_hours_a_year={f"{s:g}": spread(hours[:, k, 1]) for k, s in enumerate(SIZES)}),
        condition=dict(
            round_trip_lost_per_year_percent={f"{s:g}": spread(rate[:, k]) for k, s in enumerate(SIZES)},
            retained_at_age_10={f"{s:g}": spread(F[:, k, 10]) for k, s in enumerate(SIZES)},
            retained_at_age_15={f"{s:g}": spread(F[:, k, 15]) for k, s in enumerate(SIZES)},
            units_at_the_floor_at_age_15=float((F[:, :, 15] <= 0.5 + 1e-9).mean()),
            kappa=dict(all=spread(W.kappa_h2[idx]), reserved_mean=float(W.kappa_h2[idx][reserved].mean()),
                       pool_mean=float(W.kappa_h2[idx][~reserved].mean())),
            lost_per_year_1kw=dict(reserved_mean=float(rate[reserved, k1].mean()), pool_mean=float(rate[~reserved, k1].mean()))),
        checks=dict(
            quote_rises_as_round_trip_falls=int((np.diff(jg, axis=3) > 1e-6).sum()),
            bigger_unit_costs_more_at_same_condition=int((jg[:, :, 1:, :] > jg[:, :, :-1, :] + 1e-6).sum())),
        views={})
    # the decision as the truth alone shows it, beside the battery world's
    rows = np.arange(len(idx))
    summary["decision_profile"] = decision_profile(inst, j0, jc, new[rows, survey], SIZES, PRICES, REF_PRICE)
    try:
        from x05_world import PRICES as B_PRICES, SIZES as B_SIZES
        V = np.load(RUNS / "x05_battery" / "labels.npz", allow_pickle=False)
        C = np.load(RUNS / "x07_causal" / "labels.npz", allow_pickle=False)
        bi = V["install"].astype(int)
        bs = np.maximum(bi - 1, 0)
        bq = (V["j0"][:, :, None] - V["jb"])[np.arange(len(bi)), bs]
        summary["decision_profile_battery_world"] = decision_profile(bi, V["j0"], C["jc"], bq, B_SIZES, B_PRICES, REF_PRICE)
    except FileNotFoundError:
        pass
    for v in VIEWS:
        vj0, vjg = arr[f"j0_{v}"], arr[f"jg_{v}"]
        err = (vj0[:, :, None] - vjg[:, :, :, -1]) - new                     # error of the as-new quoted saving
        r = err[:, :, k1] / new[:, :, k1]
        m = live & same & intact
        summary["views"][v] = dict(
            quote_error_share_1kw=dict(all=spread(r[live]), replay_of_survey_year=spread(r[live & same]),
                                       other_metered_year=spread(r[live & ~same]),
                                       sd_other_metered_year=float(r[live & ~same].std())),
            exact_replay_cells=int(m.sum()),
            max_abs_quote_difference_on_exact_replay=float(np.abs(vjg - jg)[m].max()) if m.any() else None,
            max_abs_no_unit_difference_on_exact_replay=float(np.abs(vj0 - j0)[m].max()) if m.any() else None)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    worst = max((s_["max_abs_quote_difference_on_exact_replay"] or 0.0) for s_ in summary["views"].values())
    bad = (summary["failed_solves"] or summary["checks"]["quote_rises_as_round_trip_falls"]
           or summary["checks"]["bigger_unit_costs_more_at_same_condition"] or summary["controller"]["beats_optimum_as_new"])
    print(f"[x17] exact-replay check: worst difference {worst:.2e} A$; failed solves {summary['failed_solves']}")
    return 0 if worst < 1e-6 and not bad else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--homes", type=int, default=0, help="only the first N homes of the fixed order")
    ap.add_argument("--merge", action="store_true", help="merge what exists and stop")
    ap.add_argument("--check", action="store_true", help="compare the controller and the grid with exact solves and stop")
    a = ap.parse_args()
    if a.check:
        return check()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.merge:
        return merge()
    ev, pool = H2World().split()
    order = [int(x) for pair in zip(pool, ev) for x in pair] + [int(x) for x in ev[len(pool):]]
    todo = order[: a.homes] if a.homes else order
    t0 = time.perf_counter()
    from joblib import Parallel, delayed
    done = solves = 0
    with Parallel(n_jobs=a.jobs, backend="loky", return_as="generator_unordered") as par:
        for c, s, sec in par(delayed(solve_home)(i) for i in todo):
            done += 1
            solves += s
            if done % 10 == 0 or done == len(todo):
                el = time.perf_counter() - t0
                print(f"[x17] {done}/{len(todo)} homes, {solves:,} solves, {el / 60:.1f} min, "
                      f"{solves / max(el, 1e-9):.1f} solves/s", flush=True)
    return merge()


if __name__ == "__main__":
    sys.exit(main())
