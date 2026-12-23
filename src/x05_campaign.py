#!/usr/bin/env python3
"""X05 campaign --- solve every label the battery world needs, in parallel.

One task per home. A task writes data/runs/x05_battery/homes/h<customer>.npz
and is skipped when that file exists, so the campaign can be stopped and
resumed. `--merge` (run automatically at the end) stacks the homes into
labels.npz and writes summary.json.

PER HOME
    stage 1   as-new packs on the three metered years at the base level:
              equivalent full cycles a year, by size             (12 solves)
    stage 2   for every world year t:
                bill with no store                                (closed form)
                as-new pack of every size                         (4 solves)
                aged pack of every size, every age it can have    (4 x (t - install))
              the as-new bill is also the truth at age zero.

STORED PER SOLVE
    the bill; equivalent full cycles; the dual derivatives of the bill with
    respect to capacity and the two efficiencies (as-new solves only). The
    derivatives are not used by the ladder; they are what the channel-resolved
    correction of the transfer experiments will read.

Run:  conda run --no-capture-output -n fleet python src/x05_campaign.py --jobs 12 [--homes N]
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
from x05_world import (RUN, SIZES, T_YEARS, World, aged, ages_needed, as_new)  # noqa: E402
from xcommon import RUNS  # noqa: E402

OUT = RUNS / RUN
HOMES = OUT / "homes"
_W = None


def world():
    global _W
    if _W is None:
        _W = World()
    return _W


BACKEND = os.environ.get("X05_BACKEND", "hot")     # "hot" (highspy, warm-started) or "scipy" (reference)
_HOT = None


def solver():
    """-> f(net, storage, sensitivities) -> (bill, cycles a year, derivatives or None)."""
    W = world()
    if BACKEND == "scipy":
        def ref(net, st, sensitivities=False):
            r = dispatch(net, W.p_imp, W.p_exp, st, sensitivities=sensitivities)
            return r.J, float(r.d.sum() / st.eta_d / st.e_kwh), r.dJ
        return ref
    global _HOT
    if _HOT is None:
        from x02_fast import HotDispatch
        _HOT = HotDispatch(len(W.p_imp))
    return lambda net, st, sensitivities=False: _HOT.solve(net, W.p_imp, W.p_exp, st, sensitivities)


def solve_home(i):
    """All labels for home index i. Returns (customer, solves, seconds).

    With the hot backend every solve starts from the basis of the one before
    it; the loops are ordered so that the one before is as close as possible
    (the same site-year and size, one year younger).
    """
    W = world()
    c = int(W.customers[i])
    path = HOMES / f"h{c:03d}.npz"
    if path.exists():
        return c, 0, 0.0
    t0 = time.perf_counter()
    nS = len(SIZES)
    solve = solver()
    solves = 0

    # stage 1: cycling of the as-new asset at the base level
    efc = np.zeros(nS)
    for si, size in enumerate(SIZES):
        cyc = []
        for y in range(3):
            cyc.append(solve(W.base_net(i, y), as_new(size))[1])
            solves += 1
        efc[si] = float(np.mean(cyc))

    j0 = np.zeros(T_YEARS)
    jb = np.full((T_YEARS, nS), np.nan)                   # as-new bill
    cyc_b = np.full((T_YEARS, nS), np.nan)
    dj_b = np.full((T_YEARS, nS, 3), np.nan)              # d bill / d (capacity, eta_c, eta_d)
    jt = np.full((T_YEARS, nS, T_YEARS), np.nan)          # aged bill, by age
    inst = int(W.install[i])
    for t in range(T_YEARS):
        net = W.net(i, t)
        j0[t] = bill_without_storage(net, W.p_imp, W.p_exp)
        for si, size in enumerate(SIZES):
            J, cyc, dJ = solve(net, as_new(size), sensitivities=True)
            solves += 1
            jb[t, si] = J
            cyc_b[t, si] = cyc
            dj_b[t, si] = (dJ["e_kwh"], dJ["eta_c"], dJ["eta_d"])
            jt[t, si, 0] = J
            for a in ages_needed(inst, t):
                jt[t, si, a] = solve(net, aged(size, W.soh(i, efc[si], a), a))[0]
                solves += 1
    sec = time.perf_counter() - t0
    HOMES.mkdir(parents=True, exist_ok=True)
    tmp = HOMES / f"h{c:03d}.tmp.npz"
    np.savez_compressed(tmp, customer=c, efc=efc, j0=j0, jb=jb, cyc_b=cyc_b, dj_b=dj_b, jt=jt,
                        solves=solves, seconds=sec, backend=BACKEND)
    os.replace(tmp, path)
    return c, solves, sec


def merge():
    W = world()
    have = [i for i in range(W.n) if (HOMES / f"h{int(W.customers[i]):03d}.npz").exists()]
    if not have:
        print("[x05] nothing to merge")
        return 1
    parts = [np.load(HOMES / f"h{int(W.customers[i]):03d}.npz") for i in have]
    stack = lambda k: np.stack([p[k] for p in parts])
    idx = np.array(have)
    np.savez_compressed(
        OUT / "labels.npz", home_index=idx, customer=W.customers[idx],
        efc=stack("efc"), j0=stack("j0"), jb=stack("jb"), cyc_b=stack("cyc_b"),
        dj_b=stack("dj_b"), jt=stack("jt"),
        install=W.install[idx], kappa=W.kappa[idx], pv_kw=W.pv_kw[idx],
        log_level=W.log_level[idx], pack=np.array([W.pack[i] for i in have]),
        sizes=np.array(SIZES))
    solves = int(sum(int(p["solves"]) for p in parts))
    secs = float(sum(float(p["seconds"]) for p in parts))
    jb, j0 = stack("jb"), stack("j0")
    save = j0[:, :, None] - jb                                   # as-new saving, A$ a year
    summary = dict(
        run=RUN, homes=len(have), homes_in_world=int(W.n), solves=solves,
        core_seconds=secs, seconds_per_solve=secs / max(solves, 1),
        as_new_saving_by_size={f"{s:g}": dict(median=float(np.median(save[:, :, k])),
                                              p10=float(np.percentile(save[:, :, k], 10)),
                                              p90=float(np.percentile(save[:, :, k], 90)))
                               for k, s in enumerate(SIZES)},
        cycles_per_year_by_size={f"{s:g}": float(np.median(stack("efc")[:, k]))
                                 for k, s in enumerate(SIZES)},
        failed_solves=int(np.isnan(jb).sum()))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--homes", type=int, default=0, help="only the first N homes of the fixed order")
    ap.add_argument("--merge", action="store_true", help="merge what exists and stop")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.merge:
        return merge()
    W = world()
    ev, pool = W.split()
    # interleave reserved and pool homes so a partial run is usable for both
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
                print(f"[x05] {done}/{len(todo)} homes, {solves:,} solves, {el / 60:.1f} min, "
                      f"{solves / max(el, 1e-9):.1f} solves/s", flush=True)
    return merge()


if __name__ == "__main__":
    sys.exit(main())
