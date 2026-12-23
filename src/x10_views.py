#!/usr/bin/env python3
"""X10 --- the year an operator can rebuild when it is told only that year's totals.

WHY
    x08 scored the ladder under two extremes of what an operator sees of a site
    once a pack is in: the metered profile of every year, or nothing but the
    bill. Most operators sit between. An inverter or a portal reports energy
    counters, so a year's consumption and generation are known as totals, by
    year or by month, but not hour by hour. The real fleet record analysed in
    E1 is of this kind: monthly consumption and monthly generation. This module
    builds the profile such an operator would reconstruct for each year, and
    prices it three ways:

        the bill without a pack                              closed form
        the as-new quote, on the capacity grid of x09        the dispatch programme
        what a pack in its true condition would earn on it   the causal controller of x07

    The last is read only by the evaluation's `truth` rule, which has to
    forecast from the same profile as every other rule in the same view.
    What a pack REALLY earned is unchanged: x07's bill on the true profile.

THE TWO VIEWS
    monthly   twelve totals of consumption and twelve of generation a year
    annual    one total of each a year

THE RECONSTRUCTION (chosen)
    The operator holds one metered year of the site: the survey year, the year
    before the pack went in. For a later year it takes that year's hourly
    consumption and hourly generation and scales each, period by period (the
    month, or the whole year), to the period's known total. The result has the
    right energy in every period and the survey year's weather and habits
    inside it.

    Days on which the survey year recorded essentially nothing are not used as
    shape: the array was off, or the house was empty. A day whose total is
    below 2% of that year's median recorded day is replaced by the recorded
    days next to it, mirrored outwards, before any scaling. In the metered
    years this separates cleanly: 1.2% of home-days of generation fall below
    0.5% of the median day and almost none between 0.5% and 3%. Without it a
    month in which the survey array was down would have to carry another
    year's generation on its few working days.

    The totals are taken as exact. With a pack behind the retailer's meter,
    gross consumption follows from that meter only up to the pack's own
    losses; an inverter's counters give it directly, and that is what is
    assumed here.

A CHECK THAT COMES FREE
    The world replays three metered years. When a year replays the survey
    year's own metered year, and the survey year needed no repair, the
    reconstruction is the true profile and the quotes must equal x09's. That is
    verified below. It is also a property of the world to keep in mind: one
    year in three is rebuilt exactly, which no real operator enjoys.

WRITES  data/runs/x10_views/labels.npz
    j0_<view>[home, year]              bill without a pack, on the reconstruction
    jg_<view>[home, year, capacity]    as-new bill on it, capacities as in x09
    jc_<view>[home, year, size, age]   causal controller on it, true pack condition
    Years before the pack is installed are not needed and are left empty.

Run:  conda run --no-capture-output -n fleet python src/x10_views.py --jobs 12 [--homes N] [--merge]
      conda run --no-capture-output -n fleet python src/x10_views.py --check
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

from x02_dispatch import bill_without_storage  # noqa: E402
from x05_world import PATTERN, SIZES, T_YEARS, World, as_new  # noqa: E402
from x07_causal import packs, simulate  # noqa: E402
from x09_quote_grid import GRID  # noqa: E402
from xcommon import DEFAULT_TARIFF, RUNS, TARIFF, month_of_hour  # noqa: E402

RUN = "x10_views"
OUT = RUNS / RUN
HOMES = OUT / "homes"
VIEWS = ("monthly", "annual")
OFF_DAY = 0.02                                   # a day below this share of the median recorded day is not shape
A = T_YEARS
NS = len(SIZES)
_month = month_of_hour()
PERIOD = {"annual": np.zeros(len(_month), dtype=int),
          "monthly": np.searchsorted(np.sort(np.unique(_month)), _month)}      # 0..11, by calendar month
_S = None


def setup():
    """Per-worker state. Never call it in the parent: the solver cannot be sent to a worker."""
    global _S
    if _S is None:
        from x02_fast import HotDispatch
        W = World()
        V = np.load(RUNS / "x05_battery" / "labels.npz", allow_pickle=False)
        efc = {int(hi): V["efc"][k] for k, hi in enumerate(V["home_index"])}
        peak_day = np.isin(_month[::24], TARIFF[DEFAULT_TARIFF]["peak_months"])
        _S = (W, HotDispatch(len(W.p_imp)), efc, peak_day)
    return _S


def clean(profile):
    """Replace days that recorded essentially nothing by the recorded days around them, mirrored.
    -> (hourly profile, number of days replaced)."""
    d = profile.reshape(365, 24)
    tot = d.sum(axis=1)
    rec = tot[tot > 0]
    if rec.size == 0:
        return profile.copy(), 0
    off = tot < OFF_DAY * np.median(rec)
    if not off.any():
        return profile.copy(), 0
    good = np.where(~off)[0]
    out = d.copy()
    for day in np.where(off)[0]:
        j = int(np.searchsorted(good, day))                     # good[j-1] < day < good[j]
        left = day - good[j - 1] if j > 0 else np.inf
        right = good[j] - day if j < len(good) else np.inf
        if left <= right:
            src = good[max(j - int(left), 0)]                   # walk back through recorded days
        else:
            src = good[min(j + int(right) - 1, len(good) - 1)]  # or forward
        out[day] = d[src]
    return out.ravel(), int(off.sum())


def rebuild(shape, true_profile, pid):
    """The survey shape scaled, period by period, to the totals of `true_profile`."""
    n = int(pid.max()) + 1
    want = np.bincount(pid, weights=true_profile, minlength=n)
    have = np.bincount(pid, weights=shape, minlength=n)
    if np.any(have <= 0):
        raise ValueError("a period of the survey shape is empty after repair")
    return shape * (want / have)[pid]


def view_net(W, i, s, survey, shapes, view):
    """Net load of year s as the operator of `view` reconstructs it."""
    if s == survey:                                             # the metered year itself
        return W.net(i, s)
    pid = PERIOD[view]
    return rebuild(shapes[0], W.load(i, s), pid) - rebuild(shapes[1], W.pv(i, s), pid)


def solve_home(i):
    W, hot, efc, peak_day = setup()
    c = int(W.customers[i])
    path = HOMES / f"h{c:03d}.npz"
    if path.exists():
        return c, 0, 0.0
    t0 = time.perf_counter()
    inst = int(W.install[i])
    survey = max(inst - 1, 0)
    shape_l, off_l = clean(W.load(i, survey))
    shape_p, off_p = clean(W.pv(i, survey))
    E, P, eta = packs(W, efc[int(i)], i)
    I = E.size
    years = list(range(inst, T_YEARS))
    rep = lambda v: np.broadcast_to(v.reshape(1, I), (len(years), I)).copy()
    res = dict(customer=c, cleaned=np.array([off_l, off_p]), survey=survey, install=inst)
    solves = 0
    for view in VIEWS:
        j0 = np.full(T_YEARS, np.nan)
        jg = np.full((T_YEARS, len(GRID)), np.nan)
        jc = np.full((T_YEARS, NS, A), np.nan)
        nets = []
        for s in years:
            net = view_net(W, i, s, survey, (shape_l, shape_p), view)
            nets.append(net)
            j0[s] = bill_without_storage(net, W.p_imp, W.p_exp)
            for k, cap in enumerate(GRID):
                jg[s, k] = hot.solve(net, W.p_imp, W.p_exp, as_new(float(cap)))[0]
                solves += 1
        bill, _ = simulate(np.stack(nets), rep(E), rep(P), rep(eta), W.p_imp, W.p_exp, peak_day)
        jc[inst:] = bill.reshape(len(years), NS, A)
        res[f"j0_{view}"], res[f"jg_{view}"], res[f"jc_{view}"] = j0, jg, jc
    sec = time.perf_counter() - t0
    HOMES.mkdir(parents=True, exist_ok=True)
    tmp = HOMES / f"h{c:03d}.tmp.npz"
    np.savez_compressed(tmp, solves=solves, seconds=sec, **res)
    os.replace(tmp, path)
    return c, solves, sec


def check():
    """The repair and the rescaling, on constructed profiles. Each day carries its own index in
    hour 0, so the day a repaired day was copied from can be read back."""
    rng = np.random.default_rng(1)
    fails = []

    def marked(off):
        d = np.ones((365, 24))
        d[:, 0] = np.arange(365) + 1.0
        d[off] = 0.0
        q, n = clean(d.ravel())
        return (q.reshape(365, 24)[:, 0] - 1.0).astype(int), n

    p = rng.uniform(0.5, 1.5, 8760)
    q, n = clean(p)
    if n or not np.array_equal(p, q):
        fails.append("an intact profile was altered")
    src, n = marked(slice(100, 107))                              # a week off in mid-year: mirrored outwards
    if n != 7 or list(src[100:107]) != [99, 98, 97, 96, 109, 108, 107]:
        fails.append(f"mid-year repair: {list(src[100:107])}")
    src, n = marked(slice(0, 5))                                  # nothing recorded before it
    if n != 5 or list(src[:5]) != [9, 8, 7, 6, 5]:
        fails.append(f"start-of-year repair: {list(src[:5])}")
    src, n = marked(slice(361, 365))                              # nothing recorded after it
    if n != 4 or list(src[361:]) != [360, 359, 358, 357]:
        fails.append(f"end-of-year repair: {list(src[361:])}")
    d = np.ones((365, 24))
    d[50] *= 0.05                                                 # a dim day stays, a dead day goes
    d[60] *= 0.01
    q, n = clean(d.ravel())
    tot = q.reshape(365, 24).sum(axis=1)
    if n != 1 or not np.isclose(tot[50], 1.2) or not np.isclose(tot[60], 24.0):
        fails.append("the threshold for a day that recorded nothing")
    for view in VIEWS:
        pid = PERIOD[view]
        shape, target = rng.uniform(0.2, 2.0, 8760), rng.uniform(0.6, 6.0, 8760)
        out = rebuild(shape, target, pid)
        n_p = int(pid.max()) + 1
        if not np.allclose(np.bincount(pid, weights=out, minlength=n_p),
                           np.bincount(pid, weights=target, minlength=n_p), rtol=1e-12):
            fails.append(f"{view}: period totals are not those asked for")
        if not np.allclose(rebuild(shape, shape, pid), shape, rtol=1e-12):
            fails.append(f"{view}: rebuilding a profile from itself changed it")
    print("periods a year:", {v: int(PERIOD[v].max()) + 1 for v in VIEWS})
    print(f"{len(fails)} failures", *fails, sep="\n   " if fails else "")
    return 1 if fails else 0


def spread(x):
    """Percentiles and two measures of spread of a sample."""
    x = np.asarray(x, dtype=float)
    q = np.percentile(x, [10, 50, 90])
    return dict(n=int(x.size), p10=float(q[0]), median=float(q[1]), p90=float(q[2]), sd=float(x.std()),
                robust_sd=float(1.4826 * np.median(np.abs(x - q[1]))))


def merge():
    W = World()
    V = np.load(RUNS / "x05_battery" / "labels.npz", allow_pickle=False)
    Q = np.load(RUNS / "x09_quote_grid" / "labels.npz", allow_pickle=False)
    have = [(k, int(hi)) for k, hi in enumerate(V["home_index"])
            if (HOMES / f"h{int(W.customers[int(hi)]):03d}.npz").exists()]
    if not have:
        print("[x10] nothing to merge")
        return 1
    rows = np.array([k for k, _ in have])
    idx = np.array([hi for _, hi in have])
    parts = [np.load(HOMES / f"h{int(W.customers[i]):03d}.npz") for i in idx]
    stack = lambda key: np.stack([p[key] for p in parts])
    arrays = {f"{a}_{v}": stack(f"{a}_{v}") for v in VIEWS for a in ("j0", "jg", "jc")}
    cleaned = stack("cleaned")
    inst = stack("install")
    survey = stack("survey")
    np.savez_compressed(OUT / "labels.npz", home_index=idx, grid=GRID, sizes=np.array(SIZES),
                        install=inst, survey=survey, cleaned=cleaned, **arrays)

    # ---- how far is each view's quote from the quote on the true profile?
    pat = np.array(PATTERN)
    j0, jb, jgt = V["j0"][rows], V["jb"][rows], Q["jg"][rows]
    menu = [int(np.where(np.isclose(GRID, s))[0][0]) for s in SIZES]
    k7 = SIZES.index(7.0)
    yy = np.arange(T_YEARS)[None, :]
    live = (yy >= inst[:, None]) & (yy != survey[:, None])                    # years a settlement can come from
    same = pat[None, :] == pat[survey][:, None]                               # replay of the survey's metered year
    intact = (cleaned.sum(axis=1) == 0)[:, None] & np.ones((1, T_YEARS), bool)
    lag = yy - survey[:, None]
    S_true = j0 - jb[:, :, k7]                                                # as-new saving, 7 kWh, true profile
    summary = dict(run=RUN, homes=len(idx), homes_in_world=int(W.n), views=list(VIEWS), off_day=OFF_DAY,
                   solves=int(sum(int(p["solves"]) for p in parts)),
                   core_seconds=float(sum(float(p["seconds"]) for p in parts)),
                   failed_solves=int(sum(int(np.isnan(arrays[f"jg_{v}"][live]).sum()) for v in VIEWS)),
                   survey_year_repair=dict(
                       homes_with_load_days_replaced=int((cleaned[:, 0] > 0).sum()),
                       homes_with_generation_days_replaced=int((cleaned[:, 1] > 0).sum()),
                       homes_with_30_or_more_generation_days_replaced=int((cleaned[:, 1] >= 30).sum()),
                       load_days_replaced=int(cleaned[:, 0].sum()), generation_days_replaced=int(cleaned[:, 1].sum())),
                   quote_error={}, check={})
    # the frozen quote of the billed view, for comparison: the survey year's own bill with a pack
    frozen = jb[np.arange(len(idx)), survey][:, None, :] - jb                  # (home, year, size)
    errs = {v: arrays[f"jg_{v}"][:, :, menu] - jb for v in VIEWS}
    errs["billed"] = frozen
    for v, e in errs.items():
        r = e[:, :, k7] / S_true                                              # share of the as-new saving
        d = dict(all=spread(r[live]), replay_of_survey_year=spread(r[live & same]),
                 other_metered_year=spread(r[live & ~same]),
                 dollars_7kwh=spread(e[:, :, k7][live]),
                 exact_share=float(np.mean(np.abs(e[:, :, k7][live]) < 1e-6)),
                 robust_sd_by_years_since_survey={str(L): float(spread(r[live & (lag == L)])["robust_sd"])
                                                  for L in range(1, T_YEARS) if (live & (lag == L)).sum() >= 20},
                 sd_by_years_since_survey={str(L): float(r[live & (lag == L)].std())
                                           for L in range(1, T_YEARS) if (live & (lag == L)).sum() >= 20})
        if v in VIEWS:                                                        # the no-pack bill, too
            d["no_pack_bill_error_share"] = spread(((arrays[f"j0_{v}"] - j0) / j0)[live])
        summary["quote_error"][v] = d
    # ---- the free check: an intact survey year replayed is rebuilt exactly
    for v in VIEWS:
        m = live & same & intact
        summary["check"][v] = dict(
            cells=int(m.sum()),
            max_abs_quote_difference=float(np.abs(arrays[f"jg_{v}"] - jgt)[m].max()) if m.any() else None,
            max_abs_no_pack_difference=float(np.abs(arrays[f"j0_{v}"] - j0)[m].max()) if m.any() else None)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    worst = max((c["max_abs_quote_difference"] or 0.0) for c in summary["check"].values())
    print(f"[x10] exact-replay check: worst difference {worst:.2e} A$; failed solves {summary['failed_solves']}")
    return 0 if worst < 1e-6 and summary["failed_solves"] == 0 else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--homes", type=int, default=0, help="only the first N homes of the fixed order")
    ap.add_argument("--merge", action="store_true", help="merge what exists and stop")
    ap.add_argument("--check", action="store_true", help="test the repair and the rescaling and stop")
    a = ap.parse_args()
    if a.check:
        return check()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.merge:
        return merge()
    ev, pool = World().split()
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
                print(f"[x10] {done}/{len(todo)} homes, {solves:,} solves, {el / 60:.1f} min, "
                      f"{solves / max(el, 1e-9):.1f} solves/s", flush=True)
    return merge()


if __name__ == "__main__":
    sys.exit(main())
