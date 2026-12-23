#!/usr/bin/env python3
"""X30 (E10) --- the year an operator can rebuild when the record is a net-metered bill.

WHY
    x10 gave the operator each period's totals of consumption and generation.
    A home with a meter at the point of connection is billed differently: the
    bill itemises what was bought from the grid and what was fed in, not what
    the home used and what its array made. For each period

        bought - fed in  =  consumption - generation + what the pack lost

    so the bill fixes the NET energy of the site, with the pack's own losses
    inside it, and nothing more. This module builds the profile such an
    operator would reconstruct, for the battery of the base world, under two
    records (analysis/WORLD_SPEC.md section 14, written before anything here
    was scored; the design is analysis/E10_NET_METERED_DESIGN.md):

        net2   net energy and, from the inverter, generation, by period
        net1   net energy alone; generation is taken as in the survey year

    each by month (m) and by quarter (q). The operator has no telemetry of the
    pack and does not correct for its losses.

WHAT IS NEW: THE PROFILE DEPENDS ON WHAT WAS HELD
    Bought and fed-in energy are metered with the pack in place, so the year
    the operator rebuilds depends on which pack the home held that year: none,
    or a size and an age. Every quantity below therefore carries a STATE:

        0                     nothing held (the bill then shows the site alone)
        1 + size * 16 + age   a pack of that size (0..3) and age (0..15)

    Only states a home can be in are filled: in year s a pack is at most
    s - installation years old.

THE READINGS
    The causal controller of x07 is run on the true profile, exactly as for
    the realised bill, and its hourly import and export are summed by month.
    The copy of the controller here must return x07's bills to the last digit
    (checked for every home, written to the summary).

THE RECONSTRUCTION (chosen)
    The survey year's hourly consumption and generation, repaired as in x10.
        net2   generation scaled, period by period, to the period's known
               generation G; consumption scaled to  net energy + G
        net1   generation left as the survey year's; consumption scaled to
               net energy + the survey year's generation in that period
    A period whose consumption would fall below 1% of the survey year's is
    held at that 1% (counted). The survey year itself is its true profile.

WHAT IS PRICED ON EACH REBUILT YEAR
    j0[record, year, state]              the bill without a pack
    sq[record, year, state, size]        the as-new quoted saving, the four sizes of the menu
    tr[record, year, state, size, age]   what a pack in its true condition would save there under the
                                         controller; read only by the reference rule `truth`. Each
                                         rebuilt year is run on its own, the controller starting it with
                                         nothing remembered (x10 runs a home's years one after another;
                                         `--check` measures the difference).

CHECKS (`--check`, a few homes, nothing written)
    the controller's copy against x07's labels; the accounting identity above, hour by hour summed;
    net2 with nothing held is x10's monthly reconstruction, so its bill and quotes must be x10's;
    a rebuilt year run on its own against x10's chained run.

THE CORRECTED RECORDS (net2cm, net2cq, net1cm, net1cq; section 14.8, added after the four above were scored)
    The same, with what an AS-NEW pack of the size held would lose taken out of the net energy first.
    The operator works it out with its own controller on the year as rebuilt, in two passes. Built
    with `--records net2cm net2cq net1cm net1cq --run x30_netc`. Without `--records` the labels are
    those of the first four, digit for digit (`--compare RUN RUN` sets two runs side by side).

Writes data/runs/x30_net/labels.npz and summary.json (`--run` gives another name).
Run:  conda run --no-capture-output -n fleet python src/x30_net_views.py --check
      conda run --no-capture-output -n fleet python src/x30_net_views.py --jobs 12 [--homes N] [--merge] [--run NAME] [--records ...]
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
from x05_world import C_RATE, CRF, RTE_NEW, SIZES, T_YEARS, World, as_new  # noqa: E402
from x07_causal import LOOKBACK, PEAK0, PEAK1, TOPUP, forecasts, packs  # noqa: E402
from x10_views import PERIOD, clean  # noqa: E402
from xcommon import DEFAULT_TARIFF, RUNS, TARIFF, VARIANT, month_of_hour  # noqa: E402

RUN = "x30_net"
A = T_YEARS
NS = len(SIZES)
NSTATE = 1 + NS * A
REF_PRICE = 300                                       # as in x08: the price at which the first pack is sized
RECORDS = ("net1m", "net1q", "net2m", "net2q")
# ADDED AFTER THE FOUR ABOVE HAD BEEN SCORED, and specified before these were (WORLD_SPEC.md section 14.8): the
# same records with the losses of an AS-NEW pack taken out of the net energy first. The operator knows the size
# it installed, the nameplate and its own controller, so it can work out what an as-new pack of that size would
# lose on the year as rebuilt; what an aged pack loses beyond that it cannot know, and it stays in.
CORRECTED = ("net1cm", "net1cq", "net2cm", "net2cq")
FLOOR = 0.01                                          # of the survey year's consumption in the period
CHUNK = 96                                            # rebuilt years simulated at once
_month = month_of_hour()
MONTH_OF_DAY = PERIOD["monthly"][::24]                # 0..11, by calendar month
QUARTER_OF_MONTH = np.array([(m - 7) % 12 // 3 for m in range(1, 13)])       # calendar month 1..12 -> quarter from July, 0..3
PID = {"m": PERIOD["monthly"], "q": QUARTER_OF_MONTH[PERIOD["monthly"]]}      # hour -> period, as calendar-month index or quarter
_S = None


def state_of(size, age):
    return 0 if size is None else 1 + int(size) * A + int(age)


def simulate_flows(net, E, P, eta, p_imp, p_exp, peak_day, chain=True, flows=True):
    """x07_causal.simulate, statement for statement, with the meter read as well.
    net: (Y, 8760). E, P, eta: (Y, I). chain: the rows are years that follow one another (x07's own
    use); otherwise every row starts with nothing remembered.
    -> bill (Y, I); and, with flows, energy bought, fed in and taken by the pack at the bus, by
    calendar month: three arrays (Y, I, 12)."""
    Y, I = E.shape
    if chain:
        bhat, ahat = forecasts(net)
    else:
        d = net.reshape(Y, 365, 24)
        B = np.clip(d[:, :, PEAK0:PEAK1], 0, None).sum(axis=2)
        S = np.clip(-d[:, :, :PEAK0], 0, None).sum(axis=2)
        bhat = np.full((Y, 365), np.inf)
        for k in range(1, 365):
            bhat[:, k] = B[:, max(0, k - LOOKBACK):k].max(axis=1)
        ahat = np.concatenate([np.zeros((Y, 1)), S[:, :-1]], axis=1)
    target = np.minimum(E[:, None, :], bhat[:, :, None] / eta[:, None, :])        # (Y, 365, I)
    refilled = eta[:, None, :] * ahat[:, :, None] >= target
    reserve_all = np.where(refilled, 0.0, target)
    x = np.zeros((Y, I))
    bill = np.zeros((Y, I))
    zero = np.zeros((Y, I))
    bought = np.zeros((Y, I, 12)) if flows else None
    fed = np.zeros((Y, I, 12)) if flows else None
    taken = np.zeros((Y, I, 12)) if flows else None
    for d in range(365):
        pk = bool(peak_day[d])
        nd = min(d + 1, 364)
        pk_next = bool(peak_day[nd])
        tgt = target[:, d]
        res_before = reserve_all[:, d] if pk else zero
        res_after = reserve_all[:, nd] if pk_next else zero
        m = MONTH_OF_DAY[d]
        for hod in range(24):
            h = d * 24 + hod
            n = net[:, h][:, None]
            sur = np.maximum(-n, 0.0)
            dfc = np.maximum(n, 0.0)
            c = np.minimum(np.minimum(sur, P), (E - x) / eta)                     # from surplus, always
            x = x + eta * c
            imp = dfc
            g = 0.0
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
            if flows:
                bought[:, :, m] += imp - dis
                fed[:, :, m] += sur - c
                taken[:, :, m] += c + g - dis
    return (bill, bought, fed, taken) if flows else bill


def setup():
    """Per-worker state. Never call it in the parent: the solver cannot be sent to a worker."""
    global _S
    if _S is None:
        from x02_fast import HotDispatch
        W = World()
        V = np.load(RUNS / "x05_battery" / "labels.npz", allow_pickle=False)
        C = np.load(RUNS / "x07_causal" / "labels.npz", allow_pickle=False)
        row = {int(hi): k for k, hi in enumerate(V["home_index"])}
        assert np.array_equal(V["home_index"], C["home_index"])
        peak_day = np.isin(_month[::24], TARIFF[DEFAULT_TARIFF]["peak_months"])
        _S = (W, HotDispatch(len(W.p_imp)), dict(efc=V["efc"], j0=V["j0"], jb=V["jb"], jc=C["jc"], row=row), peak_day)
    return _S


def by_period(monthly, kind):
    """Sums by calendar month (..., 12) -> sums by the record's period: the same months, or four quarters."""
    if kind == "m":
        return monthly
    out = np.zeros(monthly.shape[:-1] + (4,))
    for m in range(12):
        out[..., QUARTER_OF_MONTH[m]] += monthly[..., m]
    return out


def period_sums(hourly, kind):
    n = 12 if kind == "m" else 4
    return np.bincount(PID[kind], weights=hourly, minlength=n)


def rebuilt(record, shape_l, shape_p, net_energy, gen):
    """The net load an operator of `record` rebuilds. net_energy, gen: by the record's period.
    -> (hourly net load, periods held at the floor, rebuilt consumption by period)."""
    kind = record[-1]
    pid = PID[kind]
    have_l, have_p = period_sums(shape_l, kind), period_sums(shape_p, kind)
    if record.startswith("net2"):
        pv = shape_p * (gen / have_p)[pid]
        want = net_energy + gen
    else:
        pv = shape_p
        want = net_energy + have_p
    low = want < FLOOR * have_l
    want = np.where(low, FLOOR * have_l, want)
    return shape_l * (want / have_l)[pid] - pv, int(low.sum()), want


def states_of(inst, s):
    """States a home installed in year `inst` can be in during year s >= inst: (state, size or None, age)."""
    out = [(0, None, 0)]
    for k in range(NS):
        for a in range(s - inst + 1):
            out.append((state_of(k, a), k, a))
    return out


def compute(i, records=RECORDS):
    W, hot, L, peak_day = setup()
    t0 = time.perf_counter()
    r = L["row"][int(i)]
    inst = int(W.install[i])
    survey = max(inst - 1, 0)
    shape_l, _ = clean(W.load(i, survey))
    shape_p, _ = clean(W.pv(i, survey))
    E, P, eta = packs(W, L["efc"][r], i)                                        # (NS, A)
    I = E.size
    flat = lambda v: v.reshape(1, I)
    rep = lambda v, n: np.broadcast_to(flat(v), (n, I)).copy()
    nets = np.stack([W.net(i, t) for t in range(T_YEARS)])
    bill, bought, fed, taken = simulate_flows(nets, rep(E, T_YEARS), rep(P, T_YEARS), rep(eta, T_YEARS), W.p_imp, W.p_exp, peak_day)
    worst_bill = float(np.abs(bill.reshape(T_YEARS, NS, A) - L["jc"][r]).max())  # the copy against x07's own labels
    load_m = np.stack([np.bincount(PERIOD["monthly"], weights=W.load(i, t), minlength=12) for t in range(T_YEARS)])
    gen_m = np.stack([np.bincount(PERIOD["monthly"], weights=W.pv(i, t), minlength=12) for t in range(T_YEARS)])
    worst_balance = float(np.abs((bought - fed) - (load_m - gen_m)[:, None, :] - taken).max())
    net0_m = load_m - gen_m                                                      # with nothing held, the meter shows the site
    sq0 = L["j0"][r][survey] - L["jb"][r][survey]
    b0 = int(np.argmax(sq0 - REF_PRICE * CRF * np.array(SIZES)))

    NR = len(records)
    j0n = np.full((NR, T_YEARS, NSTATE), np.nan)
    sq = np.full((NR, T_YEARS, NSTATE, NS), np.nan)
    tr = np.full((NR, T_YEARS, NSTATE, NS, A), np.nan)
    floors = np.zeros(NR, dtype=int)
    over = np.full((NR, T_YEARS), np.nan)                                        # rebuilt consumption over true, less one: first pack's path
    solves = 0
    for ri, record in enumerate(records):
        kind = record[-1]
        items = []                                                               # [year, state, size, age, net energy, generation]
        for s in range(inst, T_YEARS):
            gen = by_period(gen_m[s], kind)
            for st, k, a in states_of(inst, s):
                ne = by_period(net0_m[s] if k is None else (bought - fed)[s, k * A + a], kind)
                items.append([s, st, k, a, ne, gen])
        if record in CORRECTED:
            # What an as-new pack of the size held would lose on the year as rebuilt, under the operator's own
            # controller: taken out of the net energy before consumption is rebuilt. Two passes (section 14.8).
            e1 = float(np.sqrt(RTE_NEW))
            for _ in range(2):
                for k in range(NS):
                    sel = [x for x in items if x[2] == k and x[0] != survey]
                    for lo in range(0, len(sel), CHUNK):
                        part = sel[lo:lo + CHUNK]
                        prof = np.stack([rebuilt(record, shape_l, shape_p, x[4] - (x[6] if len(x) > 6 else 0.0), x[5])[0] for x in part])
                        one = np.ones((len(part), 1))
                        _, _, _, lost = simulate_flows(prof, SIZES[k] * one, SIZES[k] * C_RATE * one, e1 * one, W.p_imp, W.p_exp, peak_day, chain=False)
                        for x, row in zip(part, lost[:, 0]):
                            x[6:] = [by_period(row, kind)]
            for x in items:
                if len(x) > 6:
                    x[4] = x[4] - x[6]
        profiles, where = [], []
        for s, st, k, a, ne, gen in (x[:6] for x in items):
            if s == survey:                                                      # the metered year itself
                net_hat, nlow, want = nets[s], 0, by_period(load_m[s], kind)
            else:
                net_hat, nlow, want = rebuilt(record, shape_l, shape_p, ne, gen)
            floors[ri] += nlow
            if k == b0 and a == s - inst:
                over[ri, s] = float(want.sum() / load_m[s].sum() - 1.0)
            j0n[ri, s, st] = bill_without_storage(net_hat, W.p_imp, W.p_exp)
            profiles.append(net_hat)
            where.append((s, st))
        # as-new quotes: one size at a time through the rebuilt years, so that neighbouring programmes are alike
        for qi, size in enumerate(SIZES):
            unit = as_new(size)
            for (s, st), net_hat in zip(where, profiles):
                sq[ri, s, st, qi] = j0n[ri, s, st] - hot.solve(net_hat, W.p_imp, W.p_exp, unit)[0]
                solves += 1
        # what a pack in its true condition would save on each rebuilt year, every size and age
        for lo in range(0, len(profiles), CHUNK):
            part = np.stack(profiles[lo:lo + CHUNK])
            b = simulate_flows(part, rep(E, len(part)), rep(P, len(part)), rep(eta, len(part)), W.p_imp, W.p_exp, peak_day,
                               chain=False, flows=False)
            for (s, st), row in zip(where[lo:lo + CHUNK], b):
                tr[ri, s, st] = j0n[ri, s, st] - row.reshape(NS, A)
    return dict(customer=int(W.customers[i]), install=inst, survey=survey, b0=b0, j0=j0n, sq=sq, tr=tr, floors=floors, over=over,
                worst_bill=worst_bill, worst_balance=worst_balance, solves=solves, seconds=time.perf_counter() - t0,
                records=np.array(records))


def home(i, out, records=RECORDS):
    W, _, _, _ = setup()
    path = out / "homes" / f"h{int(W.customers[i]):03d}.npz"
    if path.exists():
        return i, 0, 0.0
    res = compute(i, records)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **res)
    os.replace(tmp, path)
    return i, int(res["solves"]), float(res["seconds"])


def merge(out):
    W = World()
    V = np.load(RUNS / "x05_battery" / "labels.npz", allow_pickle=False)
    idx = [int(h) for h in V["home_index"]]
    paths = [out / "homes" / f"h{int(W.customers[i]):03d}.npz" for i in idx]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        print(f"[x30] {len(missing)} homes are missing; nothing merged")
        return 1
    parts = [np.load(p) for p in paths]
    S = lambda k: np.stack([p[k] for p in parts])
    RECORDS = tuple(str(x) for x in parts[0]["records"]) if "records" in parts[0].files else globals()["RECORDS"]   # noqa: N806
    assert all(("records" not in p.files) or tuple(str(x) for x in p["records"]) == RECORDS for p in parts)
    inst = S("install").astype(int)
    assert np.array_equal(inst, W.install[idx])
    j0, sq, tr = S("j0"), S("sq"), S("tr")
    np.savez_compressed(out / "labels.npz", home_index=np.array(idx), records=np.array(RECORDS), install=inst, survey=S("survey").astype(int),
                        b0=S("b0").astype(int), j0=j0, sq=sq, tr=tr)
    over = S("over")                                                             # (homes, records, years)
    age = np.arange(T_YEARS)[None, :] - inst[:, None]
    by_age = {rec: {str(a): float(np.nanmean(over[:, ri][age == a])) for a in (0, 1, 3, 5, 8, 10, 12, 15) if np.isfinite(over[:, ri][age == a]).any()}
              for ri, rec in enumerate(RECORDS)}
    spread = {rec: dict(mean=float(np.nanmean(over[:, ri])), sd=float(np.nanstd(over[:, ri])), p5=float(np.nanpercentile(over[:, ri], 5)),
                        p95=float(np.nanpercentile(over[:, ri], 95))) for ri, rec in enumerate(RECORDS)}
    filled = np.isfinite(j0)
    summary = dict(
        run=out.name, homes=len(idx), records=list(RECORDS), solves=int(sum(int(p["solves"]) for p in parts)),
        core_seconds=float(sum(float(p["seconds"]) for p in parts)), rebuilt_years=int(filled.sum()),
        failed_solves=int(np.isnan(sq[filled]).sum()),
        controller_copy_against_x07_worst=float(max(float(p["worst_bill"]) for p in parts)),
        meter_balance_worst_kwh=float(max(float(p["worst_balance"]) for p in parts)),
        periods_held_at_the_floor={rec: int(S("floors")[:, ri].sum()) for ri, rec in enumerate(RECORDS)},
        rebuilt_consumption_over_true_first_pack=dict(by_age_of_the_pack=by_age, across_home_years=spread),
        quote_is_never_negative=int((sq[np.isfinite(sq)] < -1e-6).sum()))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    bad = summary["failed_solves"] or summary["controller_copy_against_x07_worst"] > 1e-9 or summary["meter_balance_worst_kwh"] > 1e-6
    print(f"[x30] failed solves {summary['failed_solves']}; the controller's copy against x07: {summary['controller_copy_against_x07_worst']:.1e}; "
          f"meter balance: {summary['meter_balance_worst_kwh']:.1e} kWh")
    return 1 if bad else 0


def check(n=4):
    """Exact checks on a few homes; nothing is written."""
    from x10_views import view_net
    from x09_quote_grid import GRID
    W, hot, L, peak_day = setup()
    X = np.load(RUNS / "x10_views" / "labels.npz", allow_pickle=False)
    menu = [int(np.where(np.isclose(GRID, s))[0][0]) for s in SIZES]
    rng = np.random.default_rng(30)
    fails = []
    worst = dict(bill=0.0, balance=0.0, j0=0.0, quote=0.0)
    alone = []
    t0 = time.perf_counter()
    for i in [int(x) for x in rng.choice(W.n, n, replace=False)]:
        r = L["row"][i]
        res = compute(i, records=("net2m",))
        inst, survey = res["install"], res["survey"]
        worst["bill"] = max(worst["bill"], res["worst_bill"])
        worst["balance"] = max(worst["balance"], res["worst_balance"])
        years = [s for s in range(inst, T_YEARS) if s != survey]
        # net2 with nothing held is x10's monthly reconstruction
        worst["j0"] = max(worst["j0"], float(np.abs(res["j0"][0, years, 0] - X["j0_monthly"][r][years]).max()))
        q10 = X["j0_monthly"][r][years][:, None] - X["jg_monthly"][r][years][:, menu]
        worst["quote"] = max(worst["quote"], float(np.abs(res["sq"][0, years, 0] - q10).max()))
        # a rebuilt year run on its own, against x10's chained run of the same years
        shapes = (clean(W.load(i, survey))[0], clean(W.pv(i, survey))[0])
        vn = np.stack([view_net(W, i, s, survey, shapes, "monthly") for s in range(inst, T_YEARS)])
        E, P, eta = packs(W, L["efc"][r], i)
        rep = lambda v: np.broadcast_to(v.reshape(1, E.size), (len(vn), E.size)).copy()
        b = simulate_flows(vn, rep(E), rep(P), rep(eta), W.p_imp, W.p_exp, peak_day, chain=False, flows=False)
        ref = X["jc_monthly"][r][inst:].reshape(len(vn), E.size)
        alone.append(np.abs(b - ref).ravel())
    alone = np.concatenate(alone)
    print(f"{n} homes, {time.perf_counter() - t0:.0f} s")
    print(f"the controller's copy against x07's labels: worst difference in a bill {worst['bill']:.1e} A$")
    print(f"bought - fed in = consumption - generation + taken by the pack: worst {worst['balance']:.1e} kWh in a month")
    print(f"net2 with nothing held against x10's monthly view: bill without a pack {worst['j0']:.1e}, as-new quotes {worst['quote']:.1e} A$")
    print(f"a rebuilt year run on its own against x10's chained run: median {np.median(alone):.2e}, 99th percentile {np.percentile(alone, 99):.2e}, "
          f"worst {alone.max():.2e} A$ a year")
    if worst["bill"] > 1e-9:
        fails.append("the controller's copy does not return x07's bills")
    if worst["balance"] > 1e-6:
        fails.append("the meter does not balance")
    if worst["j0"] > 1e-6 or worst["quote"] > 1e-6:
        fails.append("net2 with nothing held is not x10's monthly reconstruction")
    print(f"{len(fails)} failures", *fails, sep="\n   " if fails else "")
    return 1 if fails else 0


def compare(run_a, run_b):
    """Per-home files of two runs, for the homes and records both hold: the largest difference in any label."""
    A_, B_ = RUNS / run_a / "homes", RUNS / run_b / "homes"
    names = sorted(p.name for p in A_.glob("h*.npz") if (B_ / p.name).exists() and ".tmp" not in p.name)
    worst, n = 0.0, 0
    for name in names:
        a, b = np.load(A_ / name), np.load(B_ / name)
        ra = [str(x) for x in a["records"]] if "records" in a.files else list(RECORDS)
        rb = [str(x) for x in b["records"]] if "records" in b.files else list(RECORDS)
        for rec in ra:
            if rec in rb:
                for key in ("j0", "sq", "tr"):
                    x, y = a[key][ra.index(rec)], b[key][rb.index(rec)]
                    assert np.array_equal(np.isfinite(x), np.isfinite(y)), f"{name} {rec} {key}: different entries are filled"
                    m = np.isfinite(x)
                    worst = max(worst, float(np.abs(x[m] - y[m]).max()))
                    n += int(m.sum())
    print(f"[x30] {run_a} against {run_b}: {len(names)} homes in both, {n:,} numbers, largest difference {worst:.1e}")
    return 0 if names and worst == 0.0 else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--homes", type=int, default=0, help="only the first N homes (for testing; nothing is merged)")
    ap.add_argument("--merge", action="store_true", help="merge what exists and stop")
    ap.add_argument("--check", action="store_true", help="exact checks on a few homes and stop")
    ap.add_argument("--run", default=RUN, help="run name (a test goes to a scratch name and is removed)")
    ap.add_argument("--records", nargs="+", default=list(RECORDS), choices=RECORDS + CORRECTED,
                    help="the records to build; the four of section 14.1 by default, the corrected ones of 14.8 by name")
    ap.add_argument("--compare", nargs=2, metavar="RUN", help="compare the per-home files of two runs and stop")
    a = ap.parse_args()
    if VARIANT:
        print("[x30] the net-metered records are specified for the base world only: run it without a variant")
        return 1
    if a.check:
        return check()
    if a.compare:
        return compare(*a.compare)
    out = RUNS / a.run
    out.mkdir(parents=True, exist_ok=True)
    if a.merge:
        return merge(out)
    V = np.load(RUNS / "x05_battery" / "labels.npz", allow_pickle=False)
    todo = [int(h) for h in V["home_index"]][: a.homes or None]
    t0 = time.perf_counter()
    from joblib import Parallel, delayed
    done = solves = 0
    with Parallel(n_jobs=a.jobs, backend="loky", return_as="generator_unordered") as par:
        for _, s, _ in par(delayed(home)(i, out, tuple(a.records)) for i in todo):
            done += 1
            solves += s
            if done % 25 == 0 or done == len(todo):
                el = time.perf_counter() - t0
                print(f"[x30] {done}/{len(todo)} homes, {solves:,} solves, {el / 60:.1f} min, {solves / max(el, 1e-9):.0f} solves/s", flush=True)
    return 0 if a.homes else merge(out)


if __name__ == "__main__":
    sys.exit(main())
