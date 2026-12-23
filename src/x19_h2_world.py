#!/usr/bin/env python3
"""X19 --- the hydrogen world, version 4.1: version 4.0 with one number changed.

WHY A SECOND HYDROGEN WORLD
    In version 4.0 the shortfall of a settlement grows with the unit's age by
    1.6 points of the quote a year, which happens to be what it does in the
    battery world. That equality owes something to the rate chosen for the
    fuel cell inside a cited range a factor of ten wide. A transfer of the
    fleet's slope from one embodiment to the other would then succeed for a
    reason nobody could tell from luck. Version 4.1 is the same embodiment at
    the other end of that range, so that the transfer experiments (E4 to E6)
    have a target whose drift is several times faster than the source's, and a
    source whose drift is several times faster than the target's.

WHAT 4.1 CHANGES (and nothing else)
    FADE_FC    2.0 instead of 0.5: per cent of its efficiency a fuel-cell stack
               loses per thousand hours run. The range cited in x16 runs from
               0.4 (constant current, steady state) through "below 2" with
               cycling (US DOE Multi-Year RD&D Plan, section 3.4, Table 3.4.13,
               2015 status) to about 0.6 to 3.4 for three home units started
               and stopped daily (KeePEMalive D5.2, Table 1; our conversion).
               Two is the bound the DOE table states for a stack that cycles.
               CHOSEN INSIDE THE SAME CITED RANGE, at its other end.
    The sites, the menu, the store, the electrolyser's rate, the clock, the
    floor, the prices, the controller and the injected site rate kappa (the
    same draw, home by home) are version 4.0's.

LABELS
    What the operator's model quotes does not depend on how fast a unit ages:
    the quote is solved for every share F of the round trip on x16's grid, on
    profiles that are the same in both versions. So x17's quotes (jg, dj, j0
    and their monthly-view counterparts) and the clock (hours) are 4.0's, taken
    over unchanged, and no programme is solved again. What changes is the true
    condition at each age (retained) and therefore what a unit really earns
    under the controller (jc, fc_out, jc_monthly). `--labels` reruns the
    controller for every home and writes data/runs/x19_h2/labels.npz with the
    entries of x17's labels.

CHECKS
    `--check` does two things on a few homes. It runs this module's path with
    FADE_FC put back to 0.5 and requires x17's own retained, jc, fc_out and
    jc_monthly to come back exactly: the path is then known to differ from
    x17's in the one number only. And it solves the dispatch programme on the
    unit as it is in 4.1, at several ages, to see that the controller never
    beats it and how far below it the controller sits.

Run:  conda run --no-capture-output -n fleet python src/x19_h2_world.py                 # the cohort and what the truth alone shows
      conda run --no-capture-output -n fleet python src/x19_h2_world.py --check
      conda run --no-capture-output -n fleet python src/x19_h2_world.py --labels --jobs 12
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

from x16_h2_world import (CRF, ETA_EL, ETA_FC, F_FLOOR, F_GRID, F_KINK, FADE_EL, PATTERN, PRICES, REF_PRICE, SIZES,  # noqa: E402,F401
                          STORE_PER_KW, T_YEARS, H2World, unit)
from xcommon import DEFAULT_TARIFF, RUNS, TARIFF, month_of_hour  # noqa: E402

VERSION = "4.1"
RUN = "x19_h2"
BASE_RUN = "x17_h2"              # version 4.0's labels: the quotes and the clock are taken from here
FADE_FC = 2.0                    # the one number that differs from x16 (0.5); see the header
FADE_FC_40 = 0.5

OUT = RUNS / RUN
A = T_YEARS
NS = len(SIZES)
_S = None


class H2World41(H2World):
    """Version 4.0's sites and its injected site rates, unchanged."""


def retained(kappa, age, h_el, h_fc, fade_fc=FADE_FC):
    """Share of the as-new round trip kept at `age`, for stacks that run h_el and h_fc hours a year."""
    return np.maximum(F_FLOOR, 1.0 - kappa * age * (FADE_EL * h_el + fade_fc * h_fc) / 1e5)


def units(W, i, hours, fade_fc=FADE_FC):
    """The true store, ratings and efficiencies of every size at every age at home i: five (S, A) arrays, and F.
    x17_h2_labels.units with the fuel cell's rate as an argument."""
    F = np.array([[float(retained(W.kappa_h2[i], a, hours[si, 0], hours[si, 1], fade_fc)) for a in range(A)] for si in range(NS)])
    r = np.sqrt(F)
    size = np.array(SIZES)[:, None] * np.ones((1, A))
    return STORE_PER_KW * size, size, size.copy(), ETA_EL * r, ETA_FC * r, F


def setup():
    """Per-worker state: the world, the peak days and version 4.0's labels."""
    global _S
    if _S is None:
        W = H2World41()
        peak_day = np.isin(month_of_hour()[::24], TARIFF[DEFAULT_TARIFF]["peak_months"])
        L = np.load(RUNS / BASE_RUN / "labels.npz", allow_pickle=False)
        _S = (W, peak_day, {k: L[k] for k in L.files})
    return _S


def run_home(k, fade_fc=FADE_FC):
    """The controller on the true units of label row k -> (k, F, jc, fc_out, jc_monthly)."""
    from x10_views import clean, view_net
    from x17_h2_labels import simulate
    W, peak_day, L = setup()
    i = int(L["home_index"][k])
    inst = int(L["install"][k])
    survey = max(inst - 1, 0)
    E, Pc, Pd, ec, ed, F = units(W, i, L["hours"][k], fade_fc)
    I = E.size
    rep = lambda v, n: np.broadcast_to(v.reshape(1, I), (n, I)).copy()
    T = T_YEARS
    nets = np.stack([W.net(i, t) for t in range(T)])
    bill, _, _, out = simulate(nets, rep(E, T), rep(Pc, T), rep(Pd, T), rep(ec, T), rep(ed, T), W.p_imp, W.p_exp, peak_day)
    shape_l, _ = clean(W.load(i, survey))
    shape_p, _ = clean(W.pv(i, survey))
    years = list(range(inst, T))
    n = len(years)
    vnets = np.stack([view_net(W, i, s, survey, (shape_l, shape_p), "monthly") for s in years])
    vbill, _, _, _ = simulate(vnets, rep(E, n), rep(Pc, n), rep(Pd, n), rep(ec, n), rep(ed, n), W.p_imp, W.p_exp, peak_day)
    vjc = np.full((T, NS, A), np.nan)
    vjc[inst:] = vbill.reshape(n, NS, A)
    return k, F, bill.reshape(T, NS, A), out.reshape(T, NS, A), vjc


def spread(x):
    x = np.asarray(x, dtype=float)
    q = np.percentile(x, [10, 50, 90])
    return dict(n=int(x.size), p10=float(q[0]), median=float(q[1]), p90=float(q[2]), mean=float(x.mean()))


def what_the_truth_shows(L, F, jc):
    """Before any rule is scored: how far the condition goes, and what the full-information optimum
    does with it. Only the controller's bills and the true condition are read."""
    import xladder as ladder
    from x17_h2_labels import decision_profile
    W = H2World41()
    idx = L["home_index"]
    inst, survey = L["install"].astype(int), L["survey"].astype(int)
    j0, jg, hours = L["j0"], L["jg"], L["hours"]
    cap = np.array(SIZES)
    new = j0[:, :, None] - jg[:, :, :, -1]
    rows = np.arange(len(idx))
    rate = lambda fade: W.kappa_h2[idx][:, None] * (FADE_EL * hours[:, :, 0] + fade * hours[:, :, 1]) / 1000.0
    out = dict(
        round_trip_lost_per_year_percent={f"{s:g}": spread(rate(FADE_FC)[:, k]) for k, s in enumerate(SIZES)},
        the_same_in_4_0={f"{s:g}": spread(rate(FADE_FC_40)[:, k]) for k, s in enumerate(SIZES)},
        retained_by_age={str(a): dict(median=float(np.median(F[:, :, a])), p10=float(np.percentile(F[:, :, a], 10)),
                                      at_the_floor=float((F[:, :, a] <= F_FLOOR + 1e-9).mean()),
                                      below_the_kink=float((F[:, :, a] < F_KINK).mean())) for a in (1, 3, 5, 8, 10, 12, 15)},
        years_to_the_floor=spread(((1.0 - F_FLOOR) / (rate(FADE_FC) / 100.0)).ravel()),
        decision_profile=decision_profile(inst, j0, jc, new[rows, survey], SIZES, PRICES, REF_PRICE))
    # how much of what the full-information optimum actually holds sits at the floor or below the kink
    b0 = np.argmax(new[rows, survey] - REF_PRICE * CRF * cap, axis=1)
    held = {}
    for p in PRICES:
        n = floor = kink = 0
        ages = []
        for h in range(len(idx)):
            t0 = int(inst[h])
            if T_YEARS - t0 - 1 <= 0:
                continue
            tab = ladder.oracle(j0[h][:, None, None] - jc[h], p, cap, CRF)
            b, tb = int(b0[h]), t0
            for t in range(t0 + 1, T_YEARS):
                opts = [(ladder.q_star(tab, t, b, t - tb, ladder.KEEP, p, cap, CRF), ladder.KEEP)] if b is not None else []
                opts += [(ladder.q_star(tab, t, None, None, ladder.RETIRE, p, cap, CRF), ladder.RETIRE)]
                opts += [(ladder.q_star(tab, t, None, None, k, p, cap, CRF), k) for k in range(NS)]
                act = max(opts, key=lambda o: o[0])[1]
                if act == ladder.RETIRE:
                    b = None
                elif act != ladder.KEEP:
                    ages.append(t - tb)                                  # the age at which the unit was given up
                    b, tb = int(act), t
                if b is not None:
                    n += 1
                    floor += F[h, b, t - tb] <= F_FLOOR + 1e-9
                    kink += F[h, b, t - tb] < F_KINK
        held[str(p)] = dict(unit_years_held=int(n), at_the_floor=float(floor / max(n, 1)), below_the_kink=float(kink / max(n, 1)),
                            median_age_given_up=(float(np.median(ages)) if ages else None), units_given_up=len(ages))
    out["what_the_optimum_holds"] = held
    return out


def labels(jobs, homes=0):
    from joblib import Parallel, delayed
    t0 = time.perf_counter()
    L = np.load(RUNS / BASE_RUN / "labels.npz", allow_pickle=False)
    L = {k: L[k] for k in L.files}
    assert str(L["version"]) == "4.0" and np.allclose(L["f_grid"], np.array(F_GRID)) and np.allclose(L["sizes"], np.array(SIZES))
    W = H2World41()
    assert np.allclose(L["kappa"], W.kappa_h2[L["home_index"]]) and np.array_equal(L["install"], W.install[L["home_index"]])
    rows = list(range(len(L["home_index"])))[: homes or None]
    res = sorted(Parallel(n_jobs=jobs, backend="loky")(delayed(run_home)(k) for k in rows))
    F = np.stack([r[1] for r in res])
    jc = np.stack([r[2] for r in res])
    fc_out = np.stack([r[3] for r in res])
    vjc = np.stack([r[4] for r in res])
    n = len(rows)
    old_jc, old_v = L["jc"][:n], L["jc_monthly"][:n]
    # a unit of age zero is as new in both versions: those bills must be x17's own
    new_same = float(np.abs(jc[:, :, :, 0] - old_jc[:, :, :, 0]).max())
    live = np.isfinite(old_v[:, :, :, 0])
    new_same_view = float(np.abs(vjc[:, :, :, 0][live] - old_v[:, :, :, 0][live]).max())
    assert np.array_equal(np.isfinite(vjc), np.isfinite(old_v))
    j0, jg = L["j0"][:n], L["jg"][:n]
    quoted = np.arange(T_YEARS)[None, :] >= L["survey"][:n, None]
    summary = dict(
        run=RUN, world=VERSION, base_run=BASE_RUN, homes=n, seconds=time.perf_counter() - t0,
        fade_fc_percent_per_1000_h=FADE_FC, fade_fc_in_4_0=FADE_FC_40, programmes_solved=0,
        taken_from_4_0=["j0", "jg", "dj", "hours", "cleaned", "j0_monthly", "jg_monthly"],
        recomputed=["retained", "jc", "fc_out", "jc_monthly"],
        checks=dict(
            as_new_bills_differ_from_4_0_by=new_same, as_new_bills_in_the_monthly_view_differ_by=new_same_view,
            older_unit_earns_more=int((np.diff(jc, axis=3) < -1e-6).sum()),
            holding_costs_money=int((j0[:, :, None, None] - jc < -1e-6).sum()),
            beats_the_as_new_quote=int((jc[quoted] < jg[:, :, :, -1][quoted][:, :, None] - 1e-6).sum()),
            earns_less_than_in_4_0_at_the_same_age=float((jc >= old_jc - 1e-6).mean())),
        truth=what_the_truth_shows({k: v[:n] if getattr(v, "ndim", 0) and v.shape[0] == len(L["home_index"]) else v
                                    for k, v in L.items()}, F, jc))
    if not homes:
        L.update(retained=F, jc=jc, fc_out=fc_out, jc_monthly=vjc, version=np.array(VERSION))
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUT / "labels.npz", **L)
        (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    c = summary["checks"]
    bad = (c["as_new_bills_differ_from_4_0_by"] > 1e-9 or c["as_new_bills_in_the_monthly_view_differ_by"] > 1e-9
           or c["holding_costs_money"] or c["beats_the_as_new_quote"])
    print(f"[x19] {n} homes, {summary['seconds']:.0f} s; as-new bills against 4.0: {new_same:.2e}; "
          + ("written to " + str(OUT) if not homes else "nothing written (a partial run)"))
    return 1 if bad else 0


def check(n=12, n_exact=4):
    from x02_fast import HotDispatch
    L = np.load(RUNS / BASE_RUN / "labels.npz", allow_pickle=False)
    L = {k: L[k] for k in L.files}
    rng = np.random.default_rng(19)
    rows = [int(x) for x in rng.choice(len(L["home_index"]), n, replace=False)]
    fails = []
    t0 = time.perf_counter()
    # ---- 1. this path with 4.0's rate must return 4.0's labels exactly
    worst = dict(retained=0.0, jc=0.0, fc_out=0.0, jc_monthly=0.0)
    for k in rows:
        _, F, jc, out, vjc = run_home(k, FADE_FC_40)
        worst["retained"] = max(worst["retained"], float(np.abs(F - L["retained"][k]).max()))
        worst["jc"] = max(worst["jc"], float(np.abs(jc - L["jc"][k]).max()))
        worst["fc_out"] = max(worst["fc_out"], float(np.abs(out - L["fc_out"][k]).max()))
        m = np.isfinite(L["jc_monthly"][k])
        if not np.array_equal(m, np.isfinite(vjc)):
            fails.append(f"row {k}: the monthly view covers other years than x17's")
        worst["jc_monthly"] = max(worst["jc_monthly"], float(np.abs(vjc[m] - L["jc_monthly"][k][m]).max()))
    print(f"{n} homes with the fuel cell's rate put back to {FADE_FC_40}: largest difference from x17's labels: "
          + "  ".join(f"{a} {b:.1e}" for a, b in worst.items()) + f"   ({time.perf_counter() - t0:.0f} s)")
    if max(worst.values()) > 0.0:
        fails.append("this path does not return version 4.0's labels exactly")
    # ---- 2. the controller against the programme's optimum on the unit as it is in 4.1
    W, peak_day, _ = setup()
    hot = HotDispatch(len(W.p_imp))
    gaps, interp = [], []
    for k in rows[:n_exact]:
        i = int(L["home_index"][k])
        inst = int(L["install"][k])
        _, F, jc, _, _ = run_home(k)
        if np.any(np.diff(F, axis=1) > 1e-12) or F.min() < F_FLOOR - 1e-12 or not np.allclose(F[:, 0], 1.0):
            fails.append(f"row {k}: the condition is not a non-increasing share starting at one")
        for t in (inst, min(inst + 5, T_YEARS - 1), T_YEARS - 1):
            net = W.net(i, t)
            for si, s in enumerate(SIZES):
                for age in sorted({t - inst, min(t - inst + 6, A - 1), A - 1}):
                    exact = hot.solve(net, W.p_imp, W.p_exp, unit(s, F[si, age]))[0]
                    real = jc[t, si, age]
                    if real < exact - 1e-6:
                        fails.append(f"row {k} year {t} size {s} age {age}: the controller beats the optimum")
                    gaps.append((real - exact, L["j0"][k, t] - exact))
                    interp.append(abs(float(np.interp(F[si, age], F_GRID, L["jg"][k, t, si])) - exact))
    G = np.array(gaps)
    print(f"{n_exact} homes, three years each, on the unit as it is in {VERSION}: the controller above the optimum, median A$ "
          f"{np.median(G[:, 0]):.1f} a year (p90 {np.percentile(G[:, 0], 90):.1f}); as a share of the optimum's saving "
          f"{100 * np.median(G[:, 0] / np.maximum(G[:, 1], 1e-9)):.1f}%")
    print(f"reading 4.0's quote grid at 4.1's conditions: worst error A$ {np.max(interp):.2f}, median {np.median(interp):.2f}")
    print(f"{len(fails)} failures", *fails, sep="\n   " if fails else "")
    return 1 if fails else 0


def cohort():
    W = H2World41()
    L = np.load(RUNS / BASE_RUN / "labels.npz", allow_pickle=False)
    hours, idx = L["hours"], L["home_index"]
    q = lambda v: "  ".join(f"{x:6.2f}" for x in np.percentile(v, [10, 25, 50, 75, 90]))
    print(f"hydrogen world {VERSION}: version 4.0 with the fuel cell losing {FADE_FC}% of its efficiency per thousand hours "
          f"instead of {FADE_FC_40}%; {len(idx)} homes")
    print("round trip lost a year, % (p10 p25 p50 p75 p90), by size")
    for k, s in enumerate(SIZES):
        r = lambda fade: W.kappa_h2[idx] * (FADE_EL * hours[:, k, 0] + fade * hours[:, k, 1]) / 1000.0
        print(f"   {s:>4} kW   4.1: {q(r(FADE_FC))}      4.0: {q(r(FADE_FC_40))}")
    p = OUT / "summary.json"
    if p.exists():
        T = json.loads(p.read_text())["truth"]
        print("share of the round trip kept, by age (median; at the floor; below the kink):")
        print("   " + "  ".join(f"{a}: {v['median']:.2f} ({100 * v['at_the_floor']:.0f}%, {100 * v['below_the_kink']:.0f}%)"
                                for a, v in T["retained_by_age"].items()))
        print("the full-information optimum, by price (keeps the first unit; purchases a home; of what it holds, at the floor):")
        for pr, v in T["decision_profile"]["by_price"].items():
            h = T["what_the_optimum_holds"][pr]
            print(f"   A$ {pr:>4}: {100 * v['optimum_keeps_first_asset']:5.1f}%   {v['buys_per_home']:.2f}   "
                  f"{100 * h['at_the_floor']:.1f}%   (median age given up {h['median_age_given_up']})")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", action="store_true", help="rerun the controller for every home and write the labels")
    ap.add_argument("--check", action="store_true", help="reproduce version 4.0 through this path, and compare with exact solves")
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--homes", type=int, default=0, help="with --labels: only the first N homes, and nothing is written")
    a = ap.parse_args()
    if a.check:
        return check()
    if a.labels:
        return labels(a.jobs, a.homes)
    return cohort()


if __name__ == "__main__":
    sys.exit(main())
