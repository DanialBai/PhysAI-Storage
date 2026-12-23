#!/usr/bin/env python3
"""X02 check --- is the generalised dispatch right, and how fast is it here?

Run on the real metered record, on a handful of homes, before any campaign:

    1. no store          the programme with zero capacity equals the closed form
    2. conservation      what enters the store leaves it or is lost, over the year
    3. monotonicity      more capacity never costs; worse efficiency or leakage never helps
    4. dual sensitivities  the envelope-theorem derivatives against finite differences
    5. one-way store     a thermal tank serving a draw is feasible and conserves
    6. timing            seconds per site-year solve, which sizes the campaign

Writes data/runs/x02_check/summary.json.
Run:  conda run --no-capture-output -n fleet python src/x02_check.py
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

from x02_dispatch import (Storage, battery, bill_without_storage, dispatch,
                          hot_water_tank, hydrogen)
from xcommon import DEFAULT_TARIFF, RUNS, load_hourly, prices

N_HOMES = 8
FD_REL = 0.01          # finite-difference step, relative


def fd(net, pi, pe, st, name, service=None):
    """Central finite difference of the optimal bill in one channel."""
    v = getattr(st, name)
    h = max(abs(v) * FD_REL, 1e-4)
    lo, hi = max(v - h, 0.0), v + h
    if name in ("eta_c", "eta_d"):
        hi = min(hi, 1.0)
    jl = dispatch(net, pi, pe, st.with_(**{name: lo}), service, sensitivities=False).J
    jh = dispatch(net, pi, pe, st.with_(**{name: hi}), service, sensitivities=False).J
    return (jh - jl) / (hi - lo)


def main():
    z = load_hourly()
    ok = np.where(z["qc_pass"])[0]
    rng = np.random.default_rng(20261113)
    homes = sorted(rng.choice(ok, size=N_HOMES, replace=False).tolist())
    pi, pe = prices()
    fails = []
    rows = []
    times = {"highs": [], "highs-ds": [], "highs-ipm": []}

    def check(cond, msg):
        if not cond:
            fails.append(msg)
            print("  FAIL", msg)

    for c in homes:
        net = z["gc"][c, 0].astype(float) - z["gg"][c, 0].astype(float)
        j0 = bill_without_storage(net, pi, pe)

        # 1. no store
        tiny = battery(1e-9)
        check(abs(dispatch(net, pi, pe, tiny).J - j0) < 1e-3, f"no-store {c}")

        st = battery(7.0)
        r = dispatch(net, pi, pe, st)
        check(r.status == 0, f"status {c}")
        times["highs"].append(r.seconds)

        # 2. conservation over the cyclic year
        resid = st.eta_c * r.c.sum() - r.d.sum() / st.eta_d - st.lam * r.x.sum()
        check(abs(resid) < 1e-4 * max(r.c.sum(), 1.0), f"conservation {c}: {resid:.3g}")
        bus = r.gi - r.ge - r.c + r.d - net
        check(np.abs(bus).max() < 1e-6, f"bus {c}")
        both = float(np.minimum(r.c, r.d).max())
        check(both < 1e-6, f"simultaneous charge and discharge {c}: {both:.3g}")

        # 3. monotonicity
        j_big = dispatch(net, pi, pe, battery(10.5), sensitivities=False).J
        j_bad = dispatch(net, pi, pe, st.with_(eta_c=st.eta_c * 0.9), sensitivities=False).J
        j_leak = dispatch(net, pi, pe, st.with_(lam=0.002), sensitivities=False).J
        check(j_big <= r.J + 1e-6, f"capacity monotone {c}")
        check(j_bad >= r.J - 1e-6, f"efficiency monotone {c}")
        check(j_leak >= r.J - 1e-6, f"leakage monotone {c}")
        check(r.J <= j0 + 1e-6, f"storage never costs {c}")

        # 4. dual sensitivities against finite differences
        row = dict(home=int(c) + 1, bill_no_store=j0, bill=r.J, value=j0 - r.J,
                   cycles=r.d.sum() / st.eta_d / st.e_kwh)
        for name in ("e_kwh", "p_c_kw", "eta_c", "eta_d", "lam"):
            a, b = r.dJ[name], fd(net, pi, pe, st, name)
            row[f"dual_{name}"], row[f"fd_{name}"] = a, b
        rows.append(row)

        # 6. timing by method, one home-year each
        for m in ("highs-ds", "highs-ipm"):
            times[m].append(dispatch(net, pi, pe, st, method=m,
                                     sensitivities=False).seconds)

    # the same checks for a leaky, low-efficiency point (lam > 0, parasitic > 0)
    c = homes[0]
    net = z["gc"][c, 0].astype(float) - z["gg"][c, 0].astype(float)
    h2 = hydrogen(kwh_h2=60.0, p_el_kw=2.0, p_fc_kw=1.5, standby_kw=0.01)
    rh = dispatch(net, pi, pe, h2)
    check(rh.status == 0, "hydrogen status")
    hrow = dict(embodiment="hydrogen", value=bill_without_storage(net + h2.parasitic_kw, pi, pe) - rh.J)
    for name in ("e_kwh", "eta_c", "eta_d"):
        hrow[f"dual_{name}"], hrow[f"fd_{name}"] = rh.dJ[name], fd(net, pi, pe, h2, name)

    # 5. one-way store: a tank serving a synthetic draw built from metered CL
    cl_homes = np.where(z["qc_pass"] & z["has_cl"])[0]
    tank_row = None
    if len(cl_homes):
        ch = int(cl_homes[0])
        net_t = z["gc"][ch, 0].astype(float) - z["gg"][ch, 0].astype(float)
        daily = z["cl"][ch, 0].astype(float).reshape(365, 24).sum(axis=1)
        shape = np.zeros(24)
        shape[[6, 7, 8]] = [0.15, 0.20, 0.10]
        shape[[18, 19, 20, 21]] = [0.15, 0.20, 0.15, 0.05]
        draw = (0.85 * daily[:, None] * shape[None, :]).reshape(-1)
        tank = hot_water_tank(kwh_th=12.0, element_kw=3.6, loss_per_day=0.12)
        rt = dispatch(net_t, pi, pe, tank, service=draw)
        check(rt.status == 0, "tank status")
        resid = (tank.eta_c * rt.c.sum() + rt.b.sum() - draw.sum()
                 - tank.lam * rt.x.sum())
        check(abs(resid) < 1e-4 * draw.sum(), f"tank conservation {resid:.3g}")
        j_direct = bill_without_storage(net_t, pi, pe, service=draw)
        tank_row = dict(home=ch + 1, draw_kwh=float(draw.sum()),
                        heat_in_kwh=float(rt.c.sum()), boost_kwh=float(rt.b.sum()),
                        standing_loss_kwh=float(tank.lam * rt.x.sum()),
                        bill_direct=j_direct, bill_tank=rt.J,
                        value=j_direct - rt.J,
                        dual_lam=rt.dJ["lam"], fd_lam=fd(net_t, pi, pe, tank, "lam", draw),
                        dual_e=rt.dJ["e_kwh"], fd_e=fd(net_t, pi, pe, tank, "e_kwh", draw),
                        seconds=rt.seconds)

    # agreement of duals with finite differences, per channel
    agree = {}
    for name in ("e_kwh", "p_c_kw", "eta_c", "eta_d", "lam"):
        a = np.array([r[f"dual_{name}"] for r in rows])
        b = np.array([r[f"fd_{name}"] for r in rows])
        scale = np.maximum(np.abs(b), 1e-9)
        agree[name] = dict(median_rel_err=float(np.median(np.abs(a - b) / scale)),
                           max_rel_err=float(np.max(np.abs(a - b) / scale)),
                           mean_dual=float(a.mean()), mean_fd=float(b.mean()))

    timing = {m: dict(median=float(np.median(v)), max=float(np.max(v)))
              for m, v in times.items()}
    peak_hours = int((pi > pi.min()).sum())
    check(peak_hours == 6 * 243, f"peak hours {peak_hours}, expected {6 * 243}")
    summary = dict(homes=[h + 1 for h in homes], tariff=DEFAULT_TARIFF, peak_hours_per_year=peak_hours,
                   asset="battery 7 kWh, 0.5C, 90% round trip",
                   per_home=rows, hydrogen=hrow, tank=tank_row,
                   dual_vs_fd=agree, seconds_per_solve=timing,
                   failures=fails)
    out = RUNS / "x02_check"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    print("\nvalue of a 7 kWh battery, A$/yr, by home:",
          [round(r["value"], 1) for r in rows])
    print("equivalent full cycles per year:",
          [round(r["cycles"]) for r in rows])
    print("\ndual vs finite difference (relative error):")
    for k, v in agree.items():
        print(f"  {k:<8} median {v['median_rel_err']:.3%}  max {v['max_rel_err']:.3%}"
              f"   mean dual {v['mean_dual']:+.3f}  fd {v['mean_fd']:+.3f}")
    print("\nhydrogen:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in hrow.items()})
    if tank_row:
        print("tank:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in tank_row.items()})
    print("\nseconds per site-year solve:")
    for m, v in timing.items():
        print(f"  {m:<10} median {v['median']:.2f}  max {v['max']:.2f}")
    print(f"\n{len(fails)} failures")
    return 1 if fails else 0


if __name__ == "__main__":
    t0 = time.perf_counter()
    rc = main()
    print(f"total {time.perf_counter() - t0:.0f} s")
    sys.exit(rc)
