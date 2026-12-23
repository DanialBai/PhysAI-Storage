#!/usr/bin/env python3
"""X13 --- labels of the thermal world: what the operator's model quotes, and what a tank really costs.

THE QUOTE (the operator's model, priced for any leak it may believe)
    jq[home, year, size, leak]   the dispatch programme's optimum for a tank of
                                 that size leaking that much, on the year's true
                                 profile and true draw, for every leak on
                                 x12's grid. A rule that believes a leak reads
                                 the bill between two grid points; the bill is
                                 convex in the leak and on this grid a straight
                                 line is within 0.6 dollars of it.

WHAT A TANK REALLY COSTS (a controller that cannot see ahead, on the tank as it is)
    jf[home, year, age]          the tank the home starts with, at every age
    jn[home, year, size, age]    a restored tank of every size, at every age
    hf, hn                       the heat each took in the year, which is what
                                 the heater's own meter shows
    Every age 0..15 is run in every year, whether or not a tank of that age can
    exist then: the planning rules ask what a tank of a given age would cost on
    the last year they have seen.

    j0[home, year]               the bill if hot water were heated as it is
                                 drawn, with no tank at all. A reference only:
                                 the thermal world has no such option.

THE CONTROLLER (chosen; it reads nothing it could not know at the time)
    always          send photovoltaic surplus to the element while there is room
    on a peak day   in the two hours before the evening peak, top up from the
                    grid to what the peak hours took at most in the past seven
                    days, draw and leak together, or to a full tank if smaller
    otherwise       take nothing from the grid until the tank is empty; then the
                    draw is met at the port, at that hour's price
    Off-peak electricity costs the same at every hour, so outside the peak
    nothing is gained by heating early. The structure is the battery
    controller's (x07): store surplus, cover the peak, and wait otherwise.

Run:  conda run --no-capture-output -n fleet python src/x13_tank_labels.py --check
      conda run --no-capture-output -n fleet python src/x13_tank_labels.py --jobs 12 [--homes N] [--merge]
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

from x02_dispatch import Storage, bill_without_storage, dispatch  # noqa: E402
from x05_world import T_YEARS  # noqa: E402
from x12_tank_world import (ELEMENT_KW, LEAK_GRID, SIZES, TankWorld, _SEASON_HOUR, capacity_kwh, leak)  # noqa: E402
from xcommon import DEFAULT_TARIFF, RUNS, TARIFF, month_of_hour  # noqa: E402

RUN = "x13_tank"
OUT = RUNS / RUN
HOMES = OUT / "homes"
PEAK0, PEAK1 = TARIFF[DEFAULT_TARIFF]["peak_hours"]          # 15, 21
TOPUP = (PEAK0 - 2, PEAK0 - 1)
LOOKBACK = 7
A = T_YEARS
NS, NL = len(SIZES), len(LEAK_GRID)
PEAK_DAY = np.isin(month_of_hour()[::24], TARIFF[DEFAULT_TARIFF]["peak_months"])
_S = None


def setup():
    """Per-worker state. Never call it in the parent: the solver cannot be sent to a worker."""
    global _S
    if _S is None:
        from x02_fast import HotService
        T = TankWorld()
        _S = (T, HotService(len(T.p_imp), T.p_imp, T.p_exp))
    return _S


def simulate(net, srv, E, P, leak_day, p_imp, p_exp):
    """Run the controller. net, srv: (Y, 8760). E, P, leak_day: (I,) tanks, the same in every year.
    Returns the year's bill and the heat put in, both (Y, I)."""
    Y, I = net.shape[0], len(E)
    E, P = E[None, :], P[None, :]
    leak_h = leak_day[None, :] / 24.0
    # what the peak hours took, day by day, and the most they took in the week before
    took = (srv.reshape(Y, 365, 24)[:, :, PEAK0:PEAK1].sum(axis=2)[:, :, None]
            + _SEASON_HOUR.reshape(365, 24)[:, PEAK0:PEAK1].sum(axis=1)[None, :, None] * leak_h[None])
    flat = took.reshape(Y * 365, I)
    most = np.full_like(flat, np.inf)                         # the first day has nothing to remember: a full tank
    for k in range(1, Y * 365):
        most[k] = flat[max(0, k - LOOKBACK):k].max(axis=0)
    target = np.minimum(E[None], most.reshape(Y, 365, I))
    x = np.zeros((Y, I))
    bill = np.zeros((Y, I))
    heat = np.zeros((Y, I))
    for d in range(365):
        pk = bool(PEAK_DAY[d])
        for hod in range(24):
            h = d * 24 + hod
            n = net[:, h][:, None]
            need = srv[:, h][:, None] + leak_h * _SEASON_HOUR[h]
            room = np.maximum(E - x + need, 0.0)
            c = np.minimum(np.minimum(np.maximum(-n, 0.0), P), room)          # from surplus, always
            if pk and hod in TOPUP:
                short = np.maximum(target[:, d] - (x + c - need), 0.0)
                g = np.minimum(np.minimum(short / (PEAK0 - hod), P - c), room - c)
                c = c + np.maximum(g, 0.0)
            xn = x + c - need
            b = np.maximum(-xn, 0.0)                                           # empty: met at the port
            x = np.maximum(xn, 0.0)
            flow = n + c + b
            bill += p_imp[h] * np.maximum(flow, 0.0) - p_exp[h] * np.maximum(-flow, 0.0)
            heat += c + b
    return bill, heat


def tanks(T, a):
    """Every tank the labels need for home a: the first one at each age, then each size restored at each age.
    -> capacity, element, true leak a day, each (A + NS * A,)."""
    s0 = int(T.size0[a])
    E = [capacity_kwh(s0)] * A
    P = [ELEMENT_KW[s0]] * A
    L = [T.loss(a, s0, age, first=True) for age in range(A)]
    for size in SIZES:
        E += [capacity_kwh(size)] * A
        P += [ELEMENT_KW[size]] * A
        L += [T.loss(a, size, age, first=False) for age in range(A)]
    return np.array(E), np.array(P), np.array(L)


def solve_home(a):
    T, hot = setup()
    c = int(T.customers[a])
    path = HOMES / f"h{c:03d}.npz"
    if path.exists():
        return c, 0, 0.0
    t0 = time.perf_counter()
    j0 = np.zeros(T_YEARS)
    jq = np.full((T_YEARS, NS, NL), np.nan)
    nets, srvs = [], []
    solves = 0
    for t in range(T_YEARS):
        net, srv = T.net(a, t), T.service(a, t)
        nets.append(net)
        srvs.append(srv)
        j0[t] = bill_without_storage(net, T.p_imp, T.p_exp, srv)
        for si, size in enumerate(SIZES):
            e, p = capacity_kwh(size), ELEMENT_KW[size]
            for k, ell in enumerate(LEAK_GRID):
                jq[t, si, k] = hot.solve(net, e, p, srv + leak(ell))[0]
                solves += 1
    E, P, L = tanks(T, a)
    bill, heat = simulate(np.stack(nets), np.stack(srvs), E, P, L, T.p_imp, T.p_exp)
    sec = time.perf_counter() - t0
    HOMES.mkdir(parents=True, exist_ok=True)
    tmp = HOMES / f"h{c:03d}.tmp.npz"
    np.savez_compressed(tmp, customer=c, j0=j0, jq=jq, jf=bill[:, :A], jn=bill[:, A:].reshape(T_YEARS, NS, A),
                        hf=heat[:, :A], hn=heat[:, A:].reshape(T_YEARS, NS, A), solves=solves, seconds=sec)
    os.replace(tmp, path)
    return c, solves, sec


def check(n=6):
    """Is the controller sane, how far is it from the programme's optimum, and is reading the quote
    between grid points good enough? Exact solves on a few homes."""
    from x02_fast import HotService

    T = TankWorld()
    hot = HotService(len(T.p_imp), T.p_imp, T.p_exp)
    rng = np.random.default_rng(3)
    fails, gaps, interp, balance = [], [], [], []
    t0 = time.perf_counter()
    for a in rng.choice(T.n, n, replace=False):
        a = int(a)
        s0 = int(T.size0[a])
        e, p = capacity_kwh(s0), ELEMENT_KW[s0]
        years = [int(T.install[a]), min(int(T.install[a]) + 5, T_YEARS - 1), T_YEARS - 1]
        net = np.stack([T.net(a, t) for t in years])
        srv = np.stack([T.service(a, t) for t in years])
        E, P, L = tanks(T, a)
        bill, heat = simulate(net, srv, E, P, L, T.p_imp, T.p_exp)
        for k, t in enumerate(years):
            age = t - int(T.install[a])
            ell = T.loss(a, s0, age, first=True)
            exact = hot.solve(net[k], e, p, srv[k] + leak(ell))[0]
            j0 = bill_without_storage(net[k], T.p_imp, T.p_exp, srv[k])
            real = bill[k, age]
            if real < exact - 1e-6:
                fails.append(f"home {a} year {t}: the controller beats the optimum ({real:.2f} < {exact:.2f})")
            gaps.append((real - exact, exact, j0 - exact))
            # the reference solver on the same programme
            if k == 0:
                ref = dispatch(net[k], T.p_imp, T.p_exp, Storage(e_kwh=e, p_c_kw=p, p_d_kw=0.0),
                               service=srv[k] + leak(ell), sensitivities=False).J
                if abs(ref - exact) > 1e-6 * max(abs(ref), 1.0):
                    fails.append(f"home {a} year {t}: hot solver {exact:.6f} against reference {ref:.6f}")
            # reading the quote between grid points
            grid = np.array([hot.solve(net[k], e, p, srv[k] + leak(x))[0] for x in LEAK_GRID])
            if np.any(np.diff(grid) < -1e-6):
                fails.append(f"home {a} year {t}: the quote falls as the leak grows")
            interp.append(abs(float(np.interp(ell, LEAK_GRID, grid)) - exact))
            # the heat taken is the draw plus the leak, to within what the tank can hold
            want = srv[k].sum() + leak(ell).sum()
            balance.append(abs(heat[k, age] - want) / want)
            if abs(heat[k, age] - want) > e + 1e-6:
                fails.append(f"home {a} year {t}: heat taken {heat[k, age]:.1f} against draw plus leak {want:.1f}")
        # a bigger tank never costs more at the same leak; a leakier tank never costs less
        g = np.array([[hot.solve(net[0], capacity_kwh(s), ELEMENT_KW[s], srv[0] + leak(x))[0] for x in (1.0, 3.0)] for s in (250, 400)])
        if g[1, 0] > g[0, 0] + 1e-6 or np.any(g[:, 1] < g[:, 0] - 1e-6):
            fails.append(f"home {a}: monotonicity in capacity or leak")
    G = np.array(gaps)
    print(f"{n} homes, three years each, {time.perf_counter() - t0:.0f} s")
    print(f"the controller above the optimum: median A$ {np.median(G[:, 0]):.1f} a year "
          f"(p10 {np.percentile(G[:, 0], 10):.1f}, p90 {np.percentile(G[:, 0], 90):.1f}); "
          f"as a share of the bill {100 * np.median(G[:, 0] / G[:, 1]):.1f}%")
    print(f"reading the quote between grid points: worst error A$ {np.max(interp):.2f}, median {np.median(interp):.2f}")
    print(f"heat taken against draw plus leak: worst relative difference {100 * np.max(balance):.2f}%")
    print(f"{len(fails)} failures", *fails, sep="\n   " if fails else "")
    return 1 if fails else 0


def merge():
    T = TankWorld()
    have = [a for a in range(T.n) if (HOMES / f"h{int(T.customers[a]):03d}.npz").exists()]
    if not have:
        print("[x13] nothing to merge")
        return 1
    parts = [np.load(HOMES / f"h{int(T.customers[a]):03d}.npz") for a in have]
    stack = lambda k: np.stack([p[k] for p in parts])
    idx = np.array(have)
    j0, jq, jf, jn, hf, hn = (stack(k) for k in ("j0", "jq", "jf", "jn", "hf", "hn"))
    np.savez_compressed(OUT / "labels.npz", tank_index=idx, customer=T.customers[idx], site=T.site[idx],
                        j0=j0, jq=jq, jf=jf, jn=jn, hf=hf, hn=hn, sizes=np.array(SIZES), leak_grid=LEAK_GRID,
                        install=T.install[idx], size0=T.size0[idx], factor=T.factor[idx], kappa=T.kappa[idx],
                        measured=T.measured[idx], reserved=T.reserved[idx], log_level=T.log_level[idx])
    # the quote at the true leak of the first tank, in the years it exists, against what the controller got
    s0i = np.array([SIZES.index(int(s)) for s in T.size0[idx]])
    gap, share, own_leak = [], [], []
    for r, a in enumerate(idx):
        for t in range(int(T.install[a]), T_YEARS):
            age = t - int(T.install[a])
            ell = T.loss(a, int(T.size0[a]), age, first=True)
            q = float(np.interp(ell, LEAK_GRID, jq[r, t, s0i[r]]))
            gap.append(jf[r, t, age] - q)
            share.append((jf[r, t, age] - q) / q)
            own_leak.append(ell)
    gap, share = np.array(gap), np.array(share)
    slope = (jq[:, :, :, 6] - jq[:, :, :, 4])                 # A$ a year for one more kWh a day, between 2 and 3
    summary = dict(
        run=RUN, homes=len(have), homes_in_world=int(T.n), solves=int(sum(int(p["solves"]) for p in parts)),
        core_seconds=float(sum(float(p["seconds"]) for p in parts)), failed_solves=int(np.isnan(jq).sum()),
        leak_grid=[float(x) for x in LEAK_GRID], sizes=list(SIZES),
        controller=dict(lookback_days=LOOKBACK, topup_hours=list(TOPUP), peak_hours=[PEAK0, PEAK1]),
        controller_above_quote=dict(home_years=int(gap.size), median_dollars=float(np.median(gap)),
                                    p10=float(np.percentile(gap, 10)), p90=float(np.percentile(gap, 90)),
                                    median_share_of_bill=float(np.median(share)),
                                    below_quote=int((gap < -0.6).sum())),
        one_more_kwh_a_day_costs=dict(median=float(np.median(slope)), p10=float(np.percentile(slope, 10)),
                                      p90=float(np.percentile(slope, 90))),
        true_leak_of_first_tank=dict(median=float(np.median(own_leak)), p10=float(np.percentile(own_leak, 10)),
                                     p90=float(np.percentile(own_leak, 90)), max=float(np.max(own_leak))),
        bill_no_tank_median=float(np.median(j0)),
        quote_falls_with_leak=int((np.diff(jq, axis=3) < -1e-6).sum()),
        bigger_tank_costs_more_at_same_leak=int((np.diff(jq, axis=2) > 1e-6).sum()))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    bad = summary["failed_solves"] + summary["quote_falls_with_leak"] + summary["controller_above_quote"]["below_quote"]
    print(f"[x13] failed solves {summary['failed_solves']}; quotes falling with the leak {summary['quote_falls_with_leak']}; "
          f"controller below the quote {summary['controller_above_quote']['below_quote']}")
    return 0 if bad == 0 else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--homes", type=int, default=0, help="only the first N homes (pool and reserved interleaved)")
    ap.add_argument("--merge", action="store_true", help="merge what exists and stop")
    ap.add_argument("--check", action="store_true", help="exact checks on a few homes and stop")
    a = ap.parse_args()
    if a.check:
        return check()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.merge:
        return merge()
    T = TankWorld()
    pool, ev = np.where(~T.reserved)[0], np.where(T.reserved)[0]
    order = [int(x) for pair in zip(pool, ev) for x in pair] + [int(x) for x in ev[len(pool):]]
    todo = order[: a.homes] if a.homes else order
    del T
    t0 = time.perf_counter()
    from joblib import Parallel, delayed
    done = solves = 0
    with Parallel(n_jobs=a.jobs, backend="loky", return_as="generator_unordered") as par:
        for c, s, sec in par(delayed(solve_home)(i) for i in todo):
            done += 1
            solves += s
            if done % 10 == 0 or done == len(todo):
                el = time.perf_counter() - t0
                print(f"[x13] {done}/{len(todo)} homes, {solves:,} solves, {el / 60:.1f} min, "
                      f"{solves / max(el, 1e-9):.1f} solves/s", flush=True)
    return merge()


if __name__ == "__main__":
    sys.exit(main())
