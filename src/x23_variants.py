#!/usr/bin/env python3
"""X23 (E7) --- variants of the three law-type worlds, and the labels the transfer rules need in each.

WHY
    Everything up to E6 was scored in one world: one rotation of the three
    metered years, one feed-in price, one draw of the injected site rates. The
    robustness checks (analysis/WORLD_SPEC.md section 11) repeat the transfer
    matrix and the cold start in five changed worlds:

        rot1, rot2       world year t replays metered year (pattern + 1 or 2) mod 3
        fit034, fit065   the feed-in price at the two ends of the cited range
        kappa2           a fresh draw of the site ageing rates, battery and hydrogen

    and in a sixth, added after those five had been scored and specified before
    it was scored itself (section 11.7):

        walk2            a fresh draw of each home's random walk in its load level

    and, for the first batch on the cluster (E8, section 12, designed after E4
    to E7 had been seen and specified before any of them was scored):

        fcNNN            the fuel cell's rate in the faster hydrogen unit's place
                         (x19_h2), NNN hundredths of a per cent per 1,000 h
        law_sqrt, law_square   another form of the battery's capacity fade (ours)
        ensNNN           site rates, load walks, the deal of products and
                         installation years, and the rotation, all drawn afresh
        onekNN, onewNN, onedNN   one of the first three drawn afresh

    A variant is chosen with `--variant NAME`. xcommon reads it, moves the run
    directory to data/runs/variants/NAME/, turns the metered years and replaces
    the feed-in price; this module redraws the site rates. No frozen world
    module is edited, and with no variant every path is the base world's.

WHAT IS COMPUTED: only what the rules that learn from outcomes read
    A learning rule reads the as-new quote and nothing else of the operator's
    model, so a variant needs, for the battery and the hydrogen unit alike,

        the as-new quote of the four menu sizes on the year rebuilt from
        monthly totals, from installation on; and on the true profile in the
        survey year only (the first asset is sized there, and the datasheet
        slope is priced there). The channel derivatives come from the same
        solves.
        what an asset in its true condition really earns under its causal
        controller, every size and age, on the true year and on the rebuilt
        year; for both versions of the hydrogen unit.
        the battery's cycles and the hydrogen unit's running hours.

    Not computed: the quote against capacity or against round trip retained.
    Rules that are told something (nom90, sensor_law) are therefore not scored
    in a variant, nor is the metered view. About 36,000 solves a variant.

WHAT IS WRITTEN
    data/runs/variants/NAME/{x05_battery, x07_causal, x09_quote_grid, x10_views,
    x17_h2, x19_h2, x20_channels}/labels.npz with the entries x21_transfer.py
    reads, empty (NaN) where nothing was solved, and x23_labels/summary.json.
    Then:  python src/x21_transfer.py --variant NAME --views monthly --no-told

CHECK
    `--check` (no variant) runs this path on a few homes of the base world and
    compares everything it computes with the campaigns' own labels.

Run:  conda run --no-capture-output -n fleet python src/x23_variants.py --check
      conda run --no-capture-output -n fleet python src/x23_variants.py --variant rot1 --jobs 12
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

from xcommon import BASE_RUNS, DEFAULT_TARIFF, E8_LAW, RUNS, TARIFF, VARIANT, VARIANT_SPEC, month_of_hour  # noqa: E402  (first: it reads --variant)
from x02_dispatch import bill_without_storage  # noqa: E402
from x05_world import INSTALL_SPAN, KAPPA_SD, PACK_NAMES, RW_CLIP, RW_SD, SIZES as B_SIZES, SOH_FLOOR, T_YEARS, as_new  # noqa: E402
from x07_causal import packs, simulate as battery_controller  # noqa: E402
from x09_quote_grid import GRID  # noqa: E402
from x10_views import clean, view_net  # noqa: E402
from x16_h2_world import F_GRID, KAPPA_SD as H_KAPPA_SD, SIZES as H_SIZES, H2World, unit  # noqa: E402
from x17_h2_labels import clock, simulate as hydrogen_controller  # noqa: E402
from x19_h2_world import FADE_FC, FADE_FC_40, units  # noqa: E402

RUN = "x23_labels"
OUT = RUNS / RUN
HOMES = OUT / "homes"
KEYS = ("e_kwh", "p_c_kw", "p_d_kw", "eta_c", "eta_d")
FADES = (("x17_h2", "4.0", FADE_FC_40), ("x19_h2", "4.1", float(VARIANT_SPEC.get("fc", FADE_FC))))   # E8: `fc` replaces the faster unit's rate
A = T_YEARS
NB, NH, NG, NF = len(B_SIZES), len(H_SIZES), len(GRID), len(F_GRID)
MENU = [int(np.where(np.isclose(GRID, s))[0][0]) for s in B_SIZES]
_S = None


def variant_world():
    """The sites of this variant, with the site rates of both embodiments."""
    W = H2World()
    draw = VARIANT_SPEC.get("kappa")
    if draw:                                                     # a fresh draw; the load walks are untouched
        rate = lambda c, stream, sd: float(np.exp(np.random.default_rng([20261113, int(c), stream + draw]).normal(-0.5 * sd ** 2, sd)))
        W.kappa = np.array([rate(c, 1000, KAPPA_SD) for c in W.customers])
        W.kappa_h2 = np.array([rate(c, 2000, H_KAPPA_SD) for c in W.customers])
    draw = VARIANT_SPEC.get("walk")
    if draw:                                                     # a fresh walk of each home's load level; the site rates are untouched
        w = np.zeros((W.n, T_YEARS))
        for k, c in enumerate(W.customers):
            w[k, 1:] = np.cumsum(np.random.default_rng([20261113, int(c), 3000 + draw]).normal(0.0, RW_SD, T_YEARS - 1))
        W.log_level = np.clip(w, -RW_CLIP, RW_CLIP)
    # ---- E8 (WORLD_SPEC.md section 12)
    draw = VARIANT_SPEC.get("deal")
    if draw:                                                     # products and installation years dealt afresh, in equal groups as before
        order = np.random.default_rng([0xB77C, draw]).permutation(np.sort(W.customers))
        pack = {int(c): PACK_NAMES[k % len(PACK_NAMES)] for k, c in enumerate(order)}
        W.pack = [pack[int(c)] for c in W.customers]
        order = np.random.default_rng([0x1A57, draw]).permutation(np.sort(W.customers))
        inst = {int(c): k % INSTALL_SPAN for k, c in enumerate(order)}
        W.install = np.array([inst[int(c)] for c in W.customers])
    law = VARIANT_SPEC.get("law")
    if law:                                                      # OURS: another form of the capacity fade, 60% at n60 as before
        p = E8_LAW[law]
        W.soh = lambda i, efc, a: max(SOH_FLOOR, 1.0 - 0.40 * (W.kappa[i] * a * efc / W.n60(i)) ** p)
    return W


def setup():
    """Per-worker state. Not called in the parent of a campaign: the solver cannot be sent to a worker."""
    global _S
    if _S is None:
        from x02_fast import HotDispatch
        W = variant_world()
        peak_day = np.isin(month_of_hour()[::24], TARIFF[DEFAULT_TARIFF]["peak_months"])
        _S = (W, HotDispatch(len(W.p_imp)), peak_day)
    return _S


def compute(i):
    """Everything listed in the header for home index i, as a dict of arrays."""
    W, hot, peak_day = setup()
    t0 = time.perf_counter()
    inst = int(W.install[i])
    survey = max(inst - 1, 0)
    T = T_YEARS
    years = list(range(inst, T))
    n = len(years)
    solves = 0

    def one(net, st):
        J, cyc, dJ = hot.solve(net, W.p_imp, W.p_exp, st, sensitivities=True)
        return J, cyc, [dJ[k] for k in KEYS]

    nets = np.stack([W.net(i, t) for t in range(T)])
    shapes = (clean(W.load(i, survey))[0], clean(W.pv(i, survey))[0])
    vnets = np.stack([view_net(W, i, s, survey, shapes, "monthly") for s in years])
    j0 = np.array([bill_without_storage(nets[t], W.p_imp, W.p_exp) for t in range(T)])
    j0m = np.full(T, np.nan)
    j0m[inst:] = [bill_without_storage(v, W.p_imp, W.p_exp) for v in vnets]

    # ---- the battery
    efc = np.zeros(NB)
    for si, s in enumerate(B_SIZES):
        efc[si] = float(np.mean([hot.solve(W.base_net(i, y), W.p_imp, W.p_exp, as_new(s))[1] for y in range(3)]))
        solves += 3
    jb = np.full((T, NB), np.nan)
    bm = np.full((T, NB, 5), np.nan)
    jgm = np.full((T, NG), np.nan)
    bv = np.full((T, NB, 5), np.nan)
    for si, s in enumerate(B_SIZES):
        jb[survey, si], _, bm[survey, si] = one(nets[survey], as_new(s))
    for k, t in enumerate(years):
        for si, s in enumerate(B_SIZES):
            jgm[t, MENU[si]], _, bv[t, si] = one(vnets[k], as_new(s))
    solves += NB * (1 + n)
    E, P, eta = packs(W, efc, i)
    rep = lambda v, m: np.broadcast_to(v.reshape(1, v.size), (m, v.size)).copy()
    jc = battery_controller(nets, rep(E, T), rep(P, T), rep(eta, T), W.p_imp, W.p_exp, peak_day)[0].reshape(T, NB, A)
    jcm = np.full((T, NB, A), np.nan)
    jcm[inst:] = battery_controller(vnets, rep(E, n), rep(P, n), rep(eta, n), W.p_imp, W.p_exp, peak_day)[0].reshape(n, NB, A)

    # ---- the hydrogen unit
    hours = clock(W, i, peak_day)
    jg = np.full((T, NH, NF), np.nan)
    dj = np.full((T, NH, 5), np.nan)
    jgh = np.full((T, NH, NF), np.nan)
    hv = np.full((T, NH, 5), np.nan)
    for si, s in enumerate(H_SIZES):
        jg[survey, si, -1], _, dj[survey, si] = one(nets[survey], unit(s, 1.0))
    for k, t in enumerate(years):
        for si, s in enumerate(H_SIZES):
            jgh[t, si, -1], _, hv[t, si] = one(vnets[k], unit(s, 1.0))
    solves += NH * (1 + n)
    out = dict(install=inst, survey=survey, solves=solves, efc=efc, j0=j0, jb=jb, battery_metered=bm, j0_monthly=j0m,
               jg_monthly=jgm, battery_monthly=bv, jc=jc, jc_monthly=jcm, hours=hours, jg_h2=jg, dj_h2=dj, jg_h2_monthly=jgh,
               h2_monthly=hv)
    for run, _, fade in FADES:
        Eh, Pc, Pd, ec, ed, F = units(W, i, hours, fade)
        bill = hydrogen_controller(nets, rep(Eh, T), rep(Pc, T), rep(Pd, T), rep(ec, T), rep(ed, T), W.p_imp, W.p_exp, peak_day)[0]
        vbill = hydrogen_controller(vnets, rep(Eh, n), rep(Pc, n), rep(Pd, n), rep(ec, n), rep(ed, n), W.p_imp, W.p_exp, peak_day)[0]
        vjc = np.full((T, NH, A), np.nan)
        vjc[inst:] = vbill.reshape(n, NH, A)
        out.update({f"retained_{run}": F, f"jc_{run}": bill.reshape(T, NH, A), f"jc_monthly_{run}": vjc})
    out["seconds"] = time.perf_counter() - t0
    return out


def home(i):
    W, _, _ = setup()
    path = HOMES / f"h{int(W.customers[i]):03d}.npz"
    if path.exists():
        return i, 0, 0.0
    res = compute(i)
    HOMES.mkdir(parents=True, exist_ok=True)
    tmp = HOMES / f"h{int(W.customers[i]):03d}.tmp.npz"
    np.savez_compressed(tmp, **res)
    os.replace(tmp, path)
    return i, int(res["solves"]), float(res["seconds"])


def merge():
    W = variant_world()
    paths = [HOMES / f"h{int(c):03d}.npz" for c in W.customers]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        print(f"[x23] {len(missing)} homes are missing; nothing merged")
        return 1
    parts = [np.load(p) for p in paths]
    S = lambda k: np.stack([p[k] for p in parts])
    idx = np.arange(W.n)
    inst, survey = S("install").astype(int), S("survey").astype(int)
    assert np.array_equal(inst, W.install)

    def write(run, **arrays):
        d = RUNS / run
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / "labels.npz", home_index=idx, **arrays)

    j0, jb, jc = S("j0"), S("jb"), S("jc")
    write("x05_battery", customer=W.customers, efc=S("efc"), j0=j0, jb=jb, install=W.install, kappa=W.kappa,
          pack=np.array(W.pack), sizes=np.array(B_SIZES))
    write("x07_causal", jc=jc, sizes=np.array(B_SIZES))
    write("x09_quote_grid", jg=np.full((W.n, T_YEARS, NG), np.nan), grid=GRID)
    write("x10_views", grid=GRID, sizes=np.array(B_SIZES), install=inst, survey=survey, j0_monthly=S("j0_monthly"),
          jg_monthly=S("jg_monthly"), jc_monthly=S("jc_monthly"))
    write("x20_channels", keys=np.array(KEYS), battery_metered=S("battery_metered"), battery_monthly=S("battery_monthly"),
          h2_monthly=S("h2_monthly"))
    for run, version, _ in FADES:
        write(run, customer=W.customers, install=inst, survey=survey, kappa=W.kappa_h2, sizes=np.array(H_SIZES),
              f_grid=np.array(F_GRID), version=np.array(version), hours=S("hours"), retained=S(f"retained_{run}"), j0=j0,
              jg=S("jg_h2"), dj=S("dj_h2"), jc=S(f"jc_{run}"), j0_monthly=S("j0_monthly"), jg_monthly=S("jg_h2_monthly"),
              jc_monthly=S(f"jc_monthly_{run}"))

    rows = np.arange(W.n)
    med = lambda v: float(np.nanmedian(v))
    new_b = (j0[:, :, None] - jb)[rows, survey]                              # as-new quoted saving in the survey year, by size
    new_h = (j0[:, :, None] - S("jg_h2")[:, :, :, -1])[rows, survey]
    live = np.isfinite(S("j0_monthly"))
    jgm, jgh = S("jg_monthly")[:, :, MENU], S("jg_h2_monthly")[:, :, :, -1]
    summary = dict(
        run=RUN, variant=VARIANT or "base", spec=VARIANT_SPEC, homes=int(W.n), solves=int(sum(int(p["solves"]) for p in parts)),
        core_seconds=float(sum(float(p["seconds"]) for p in parts)), feed_in=TARIFF[DEFAULT_TARIFF]["feed_in"],
        failed_solves=int(np.isnan(new_b).sum() + np.isnan(new_h).sum() + np.isnan(jgm[live]).sum() + np.isnan(jgh[live]).sum()),
        as_new_saving_in_the_survey_year=dict(battery={f"{s:g}": med(new_b[:, k]) for k, s in enumerate(B_SIZES)},
                                              hydrogen={f"{s:g}": med(new_h[:, k]) for k, s in enumerate(H_SIZES)}),
        bill_without_an_asset=med(j0), kappa_mean=dict(battery=float(W.kappa.mean()), hydrogen=float(W.kappa_h2.mean())),
        checks=dict(
            battery_controller_beats_the_as_new_quote=int((jc[rows, survey][:, :, 0] < jb[rows, survey] - 1e-6).sum()),
            hydrogen_controller_beats_the_as_new_quote=int(sum(
                (S(f"jc_{run}")[rows, survey][:, :, 0] < S("jg_h2")[rows, survey][:, :, -1] - 1e-6).sum() for run, _, _ in FADES)),
            holding_costs_money=int((j0[:, :, None, None] - jc < -1e-6).sum()
                                    + sum((j0[:, :, None, None] - S(f"jc_{run}") < -1e-6).sum() for run, _, _ in FADES))))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    c = summary["checks"]
    return 1 if (summary["failed_solves"] or c["battery_controller_beats_the_as_new_quote"]
                 or c["hydrogen_controller_beats_the_as_new_quote"] or c["holding_costs_money"]) else 0


def check(n=6):
    """The base world through this path against the campaigns' own labels."""
    if VARIANT:
        print("[x23] --check compares with the base world's labels: run it without --variant")
        return 1
    L = {run: np.load(BASE_RUNS / run / "labels.npz", allow_pickle=False)
         for run in ("x05_battery", "x07_causal", "x10_views", "x20_channels", "x17_h2", "x19_h2")}
    W, _, _ = setup()
    rng = np.random.default_rng(23)
    homes = [int(x) for x in rng.choice(W.n, n, replace=False)]
    worst, duals = {}, {}
    t0 = time.perf_counter()

    def put(name, a, b):
        m = np.isfinite(a) & np.isfinite(b)
        worst[name] = max(worst.get(name, 0.0), float(np.abs(a[m] - b[m]).max()))

    def dual(name, a, b):
        m = np.isfinite(a) & np.isfinite(b)
        duals.setdefault(name, []).append(np.abs(a[m] - b[m]) / np.maximum(np.abs(b[m]), 1e-6))

    for i in homes:
        r = compute(i)
        s = r["survey"]
        V, C, X, CH, H0, H1 = (L[k] for k in ("x05_battery", "x07_causal", "x10_views", "x20_channels", "x17_h2", "x19_h2"))
        assert int(V["home_index"][i]) == i
        put("battery cycles", r["efc"], V["efc"][i])
        put("bill without an asset", r["j0"], V["j0"][i])
        put("battery quote, survey year", r["jb"][s], V["jb"][i, s])
        put("battery bill, controller", r["jc"], C["jc"][i])
        put("bill without an asset, monthly", r["j0_monthly"], X["j0_monthly"][i])
        put("battery quote, monthly", r["jg_monthly"][:, MENU], X["jg_monthly"][i][:, MENU])
        put("battery bill, controller, monthly", r["jc_monthly"], X["jc_monthly"][i])
        dual("battery derivatives, survey year", r["battery_metered"][s], CH["battery_metered"][i, s])
        dual("battery derivatives, monthly", r["battery_monthly"], CH["battery_monthly"][i])
        put("hydrogen hours", r["hours"], H0["hours"][i])
        put("hydrogen quote, survey year", r["jg_h2"][s, :, -1], H0["jg"][i, s, :, -1])
        put("hydrogen quote, monthly", r["jg_h2_monthly"][:, :, -1], H0["jg_monthly"][i][:, :, -1])
        dual("hydrogen derivatives, survey year", r["dj_h2"][s], H0["dj"][i, s])
        dual("hydrogen derivatives, monthly", r["h2_monthly"], CH["h2_monthly"][i])
        for run, H in (("x17_h2", H0), ("x19_h2", H1)):
            put(f"{run} condition", r[f"retained_{run}"], H["retained"][i])
            put(f"{run} bill, controller", r[f"jc_{run}"], H["jc"][i])
            put(f"{run} bill, controller, monthly", r[f"jc_monthly_{run}"], H["jc_monthly"][i])
    print(f"{n} homes of the base world through the reduced path, {time.perf_counter() - t0:.0f} s; largest difference from the campaigns' labels:")
    for k, v in worst.items():
        print(f"   {k:<36} {v:.1e}")
    print("derivatives (relative difference: median, 99th percentile; a degenerate optimum has more than one dual):")
    for k, v in duals.items():
        v = np.concatenate([x.ravel() for x in v])
        print(f"   {k:<36} {np.median(v):.1e}  {np.percentile(v, 99):.1e}")
    bad = [k for k, v in worst.items() if v > 1e-6]
    print(f"{len(bad)} failures", *bad, sep="\n   " if bad else "")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="", help="rot1, rot2, fit034, fit065, kappa2, walk2, or an E8 world (read by xcommon before anything else)")
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--homes", type=int, default=0, help="only the first N homes (for testing; nothing is merged)")
    ap.add_argument("--merge", action="store_true", help="merge what exists and stop")
    ap.add_argument("--check", action="store_true", help="the base world through this path against the campaigns' labels")
    a = ap.parse_args()
    assert not a.variant or a.variant == VARIANT, "the variant on the command line was not picked up by xcommon"
    if a.check:
        return check()
    if not VARIANT:
        print("[x23] give --variant NAME (or --check): the base world has its own campaigns")
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    if a.merge:
        return merge()
    W = variant_world()
    todo = list(range(W.n))[: a.homes or None]
    t0 = time.perf_counter()
    from joblib import Parallel, delayed
    done = solves = 0
    with Parallel(n_jobs=a.jobs, backend="loky", return_as="generator_unordered") as par:
        for _, s, _ in par(delayed(home)(i) for i in todo):
            done += 1
            solves += s
            if done % 50 == 0 or done == len(todo):
                print(f"[x23] {VARIANT}: {done}/{len(todo)} homes, {solves:,} solves, {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    return 0 if a.homes else merge()


if __name__ == "__main__":
    sys.exit(main())
