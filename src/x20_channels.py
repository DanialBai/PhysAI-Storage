#!/usr/bin/env python3
"""X20 --- what the operator's own model says each channel is worth, in the views the transfer experiments use.

WHY
    A correction learned on one embodiment can be handed to another in several
    coordinates. One of them (hypothesis H2) is the channel: the
    fleet learns how fast each port-level parameter drifts, and a site of
    another technology prices that drift with its own model. What a channel is
    worth to a site is the derivative of the optimal bill with respect to the
    parameter, which one solve of the dispatch programme gives from its dual
    (x02_dispatch). The label campaigns stored those derivatives only in part:

        battery, metered     capacity and the two efficiencies (x05), not power
        battery, monthly     nothing (x10 solved the quote without them)
        hydrogen, metered    all five, from the survey year on (x17)
        hydrogen, monthly    nothing

    This module solves the as-new asset of every size once more, with the
    derivatives, on the profiles that are missing, and writes all five for
    each. Nothing here depends on a hidden condition: the asset is as new and
    the profile is the one the operator of that view holds. The hydrogen
    world's versions 4.0 and 4.1 share these numbers (they differ only in how
    fast a unit ages).

WRITES  data/runs/x20_channels/labels.npz
    battery_metered[home, year, size, 5]   d bill / d (e_kwh, p_c_kw, p_d_kw, eta_c, eta_d), every world year
    battery_monthly[home, year, size, 5]   the same on the year rebuilt from monthly totals, from installation on
    h2_monthly[home, year, size, 5]        the same for the hydrogen unit
    and the bills of the same solves (jb_metered, jb_monthly, jh_monthly), which must equal the
    campaigns' own: x05's jb, x10's quote at the menu's capacities, x17's as-new quote.

Run:  conda run --no-capture-output -n fleet python src/x20_channels.py --jobs 12 [--homes N]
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

from x05_world import SIZES as B_SIZES, T_YEARS, World, as_new  # noqa: E402
from x16_h2_world import SIZES as H_SIZES, unit  # noqa: E402
from xcommon import RUNS  # noqa: E402

RUN = "x20_channels"
OUT = RUNS / RUN
KEYS = ("e_kwh", "p_c_kw", "p_d_kw", "eta_c", "eta_d")
_S = None


def setup():
    global _S
    if _S is None:
        from x02_fast import HotDispatch
        W = World()
        _S = (W, HotDispatch(len(W.p_imp)))
    return _S


def solve_home(i):
    from x10_views import clean, view_net
    W, hot = setup()
    t0 = time.perf_counter()
    inst = int(W.install[i])
    survey = max(inst - 1, 0)
    nb, nh = len(B_SIZES), len(H_SIZES)
    bm = np.full((T_YEARS, nb, 5), np.nan)
    bv = np.full((T_YEARS, nb, 5), np.nan)
    hv = np.full((T_YEARS, nh, 5), np.nan)
    jbm, jbv, jhv = np.full((T_YEARS, nb), np.nan), np.full((T_YEARS, nb), np.nan), np.full((T_YEARS, nh), np.nan)
    solves = 0

    def one(net, st):
        J, _, dJ = hot.solve(net, W.p_imp, W.p_exp, st, sensitivities=True)
        return J, ([dJ[k] for k in KEYS] if dJ is not None else [np.nan] * 5)

    for t in range(T_YEARS):
        net = W.net(i, t)
        for si, s in enumerate(B_SIZES):
            jbm[t, si], bm[t, si] = one(net, as_new(s))
            solves += 1
    shapes = (clean(W.load(i, survey))[0], clean(W.pv(i, survey))[0])
    for t in range(inst, T_YEARS):
        net = view_net(W, i, t, survey, shapes, "monthly")
        for si, s in enumerate(B_SIZES):
            jbv[t, si], bv[t, si] = one(net, as_new(s))
        for si, s in enumerate(H_SIZES):
            jhv[t, si], hv[t, si] = one(net, unit(s, 1.0))
        solves += nb + nh
    return i, bm, bv, hv, jbm, jbv, jhv, solves, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--homes", type=int, default=0, help="only the first N homes (for testing; nothing is written)")
    a = ap.parse_args()
    from joblib import Parallel, delayed
    t0 = time.perf_counter()
    V = np.load(RUNS / "x05_battery" / "labels.npz", allow_pickle=False)
    X = np.load(RUNS / "x10_views" / "labels.npz", allow_pickle=False)
    L = np.load(RUNS / "x17_h2" / "labels.npz", allow_pickle=False)
    idx = V["home_index"]
    assert np.array_equal(idx, X["home_index"]) and np.array_equal(idx, L["home_index"])
    todo = [int(i) for i in idx][: a.homes or None]
    res, done = {}, 0
    with Parallel(n_jobs=a.jobs, backend="loky", return_as="generator_unordered") as par:
        for r in par(delayed(solve_home)(i) for i in todo):
            res[r[0]] = r
            done += 1
            if done % 30 == 0 or done == len(todo):
                print(f"[x20] {done}/{len(todo)} homes, {sum(x[7] for x in res.values()):,} solves, "
                      f"{(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    stack = lambda k: np.stack([res[i][k] for i in todo])
    bm, bv, hv, jbm, jbv, jhv = (stack(k) for k in range(1, 7))
    n = len(todo)
    # ---- the bills of these solves against the campaigns' own
    menu = [int(np.where(np.isclose(X["grid"], s))[0][0]) for s in B_SIZES]
    live = np.isfinite(jbv)
    d_metered = float(np.abs(jbm - V["jb"][:n]).max())
    d_monthly = float(np.abs(jbv - X["jg_monthly"][:n][:, :, menu])[live].max())
    d_h2 = float(np.abs(jhv - L["jg_monthly"][:n][:, :, :, -1])[np.isfinite(jhv)].max())
    old = V["dj_b"][:n]                                             # x05's (e_kwh, eta_c, eta_d), cold or hot-started differently
    rel = lambda new_, old_: np.abs(new_ - old_) / np.maximum(np.abs(old_), 1e-6)
    d_dual = {k: float(np.median(rel(bm[..., j], old[..., c]))) for k, j, c in (("e_kwh", 0, 0), ("eta_c", 3, 1), ("eta_d", 4, 2))}
    d_dual_p99 = {k: float(np.percentile(rel(bm[..., j], old[..., c]), 99)) for k, j, c in (("e_kwh", 0, 0), ("eta_c", 3, 1), ("eta_d", 4, 2))}
    # ---- what a channel is worth, as a share of the as-new saving (the channel's elasticity)
    def shares(dj, sizes, kind, save):
        s = np.array(sizes)[None, None, :]
        if kind == "battery":
            e, p, eta_c, eta_d = s, 0.5 * s, np.sqrt(0.90), np.sqrt(0.90)
        else:
            from x16_h2_world import ETA_EL, ETA_FC, STORE_PER_KW
            e, p, eta_c, eta_d = STORE_PER_KW * s, s, ETA_EL, ETA_FC
        cap = -e * dj[..., 0]
        pw = -p * (dj[..., 1] + dj[..., 2])
        ef = -(eta_c * dj[..., 3] + eta_d * dj[..., 4])
        m = np.isfinite(save) & (save > 1.0) & np.isfinite(cap)
        q = lambda v: dict(median=float(np.median((v / save)[m])), p10=float(np.percentile((v / save)[m], 10)),
                           p90=float(np.percentile((v / save)[m], 90)))
        return dict(capacity=q(cap), power=q(pw), efficiency=q(ef))
    j0 = V["j0"][:n]
    out = dict(run=RUN, homes=n, solves=int(sum(x[7] for x in res.values())), core_seconds=float(sum(x[8] for x in res.values())),
               seconds=time.perf_counter() - t0,
               failed_solves=int(np.isnan(jbm).sum() + np.isnan(jbv[live]).sum() + np.isnan(jhv[np.isfinite(L["j0_monthly"][:n])]).sum()),
               bills_against_the_campaigns=dict(battery_metered_vs_x05=d_metered, battery_monthly_vs_x10=d_monthly, h2_monthly_vs_x17=d_h2),
               derivatives_against_x05=dict(median_relative_difference=d_dual, p99_relative_difference=d_dual_p99),
               channel_value_as_share_of_saving=dict(
                   battery_metered=shares(bm, B_SIZES, "battery", j0[:, :, None] - jbm),
                   battery_monthly=shares(bv, B_SIZES, "battery", X["j0_monthly"][:n][:, :, None] - jbv),
                   h2_metered=shares(L["dj"][:n], H_SIZES, "h2", L["j0"][:n][:, :, None] - L["jg"][:n][:, :, :, -1]),
                   h2_monthly=shares(hv, H_SIZES, "h2", L["j0_monthly"][:n][:, :, None] - jhv)))
    print(json.dumps(out, indent=2))
    bad = out["failed_solves"] or max(d_metered, d_monthly, d_h2) > 1e-6
    if not a.homes:
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUT / "labels.npz", home_index=idx, keys=np.array(KEYS), battery_metered=bm, battery_monthly=bv,
                            h2_monthly=hv, jb_metered=jbm, jb_monthly=jbv, jh_monthly=jhv)
        (OUT / "summary.json").write_text(json.dumps(out, indent=2))
        print(f"[x20] written to {OUT}")
    print(f"[x20] bills against the campaigns: {d_metered:.1e} {d_monthly:.1e} {d_h2:.1e}; failed solves {out['failed_solves']}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
