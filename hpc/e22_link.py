"""E22. Link forecasts from finite ACT records to the E19 simulated dispatch.

Run with e22_link.sbatch after recording section 27. Local data-free check:
conda run --no-capture-output -n fleet python -B hpc/e22_link.py --self-test
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / ("model_and_analysis/src" if HERE.name == "jobs" else "src")
sys.path.insert(0, str(SRC))
from e17_body import body
from x50_two_bodies import (DEFAULT_TARIFF, HORIZON, TARIFF, ELEMENT_KW, Programme,
                            TankWorld31, capacity_kwh, leak, roll_plan)
from xcommon import DAYS_FROM_JULY, prices

SEED, DRAWS, HALF, NEED = 20261221, 2000, 6, 4
LEARNED = ("kin", "own", "blend")
ARMS = LEARNED + ("known",)
PAIRS = (("own", "kin"), ("blend", "kin"), ("blend", "own"))
DAYS = 14
STARTS = tuple(24 * (9 + sum(DAYS_FROM_JULY[:i])) for i in (0, 3, 6, 9))
HOURS = 24 * DAYS
BILL_DAYS = len(STARTS) * DAYS


def ym(k):
    return f"{k // 12:04}-{k % 12 + 1:02}"


def read_act(path):
    """Aggregate eligible intervals before orienting power. Keep correlation moments by month."""
    cols = ("original index", "load power (kW)", "solar power (kW)",
            "battery power (kW)", "battery SoC (kWh)")
    with path.open(encoding="utf-8-sig") as f:
        header = next(csv.reader(f))
        data = np.genfromtxt(f, delimiter=",", usecols=[header.index(c) for c in cols], ndmin=2)
    return path.stem.split("id_")[-1], monthly(data, ZoneInfo("Australia/Sydney"))


def monthly(data, tz):
    t, load, _, power, soc = data.T
    first = datetime.fromtimestamp(float(np.nanmin(t)), tz)
    last = datetime.fromtimestamp(float(np.nanmax(t)), tz)
    begin = first.year * 12 + first.month - 1
    end = last.year * 12 + last.month
    boundaries = np.array([datetime(k // 12, k % 12 + 1, 1, tzinfo=tz).timestamp()
                           for k in range(begin, end + 1)])
    dt = np.diff(t)
    ok = (dt > 0) & (dt <= 450)
    good = np.isfinite(data).all(axis=1)
    ok &= good[:-1] & good[1:]
    midpoint = (power[:-1] + power[1:]) * .5
    ds = np.diff(soc)
    rows = {}
    for i, (lo, hi) in enumerate(zip(boundaries, boundaries[1:])):
        use = ok & (t[:-1] >= lo) & (t[1:] <= hi)
        seconds = dt[use]
        if seconds.sum() < .8 * (hi - lo):
            continue
        if np.dot((load[:-1] + load[1:])[use], seconds) <= 0:
            continue
        pos, neg = np.maximum(power, 0), np.maximum(-power, 0)
        plus = float(np.dot((pos[:-1] + pos[1:])[use], seconds) / 7200)
        minus = float(np.dot((neg[:-1] + neg[1:])[use], seconds) / 7200)
        valid = use & (np.abs(midpoint) > .05)
        x, y = midpoint[valid], ds[valid] * 3600 / dt[valid]
        moments = (len(x), x.sum(), y.sum(), x @ x, y @ y, x @ y)
        rows[begin + i] = (plus, minus, float(ds[use].sum()), float(seconds.sum() / 3600), moments)
    return rows


def orient(early):
    n, sx, sy, xx, yy, xy = np.sum([row[4] for row in early], axis=0)
    vx, vy = n * xx - sx ** 2, n * yy - sy ** 2
    if n < 30 or min(vx, vy) <= 0:
        return None
    r = (n * xy - sx * sy) / np.sqrt(vx * vy)
    return (1 if r > 0 else -1) if np.isfinite(r) and abs(r) >= .2 else None


def estimate(rows, sign):
    plus, minus, delta, h = np.array([r[:4] for r in rows]).T
    c, d = (plus, minus) if sign == 1 else (minus, plus)
    x = d + delta
    if np.linalg.matrix_rank(np.column_stack([x, h])) < 2:
        return None, None
    return body(x, h, c), (x, h, c)


def combine(records):
    starts = Counter(min(rows) for _, rows in records if rows)
    if not starts:
        raise ValueError("No ACT months passed coverage")
    start = min(starts, key=lambda k: (-starts[k], k))
    audit, train, test = [], {}, {}
    for key, months in records:
        early, late = ([months[k] for k in range(lo, lo + HALF) if k in months]
                       for lo in (start, start + HALF))
        row = dict(act=key, early=len(early), late=len(late), status="short_early")
        audit.append(row)
        if len(early) < NEED:
            continue
        sign = orient(early)
        if sign is None:
            row["status"] = "uncertain_direction"
            continue
        theta, _ = estimate(early, sign)
        if theta is None:
            row["status"] = "unidentified_early"
            continue
        train[key] = np.array(theta)
        row.update(sign=sign, own_alpha=theta[0], own_beta=theta[1])
        if len(late) < NEED:
            row["status"] = "short_late"
            continue
        known, observations = estimate(late, sign)
        if known is None:
            row["status"] = "unidentified_late"
            continue
        row.update(status="eligible", known_alpha=known[0], known_beta=known[1])
        test[key] = (row, observations)
    if len(train) < 4 or not test:
        raise ValueError(f"Insufficient ACT records: {Counter(r['status'] for r in audit)}")
    eligible = []
    for key, (row, (x, h, c)) in test.items():
        kin = np.median([v for k, v in train.items() if k != key], axis=0)
        blend = (kin + train[key]) * .5
        row.update(kin_alpha=float(kin[0]), kin_beta=float(kin[1]),
                   blend_alpha=float(blend[0]), blend_beta=float(blend[1]), intake_kwh=float(c.sum()))
        for arm in LEARNED:
            pred = row[arm + "_alpha"] * x + row[arm + "_beta"] * h
            total = float(np.abs(pred - c).sum())
            row[arm + "_abs_kwh"] = total
            row[arm + "_mae_kwh"] = total / len(c)
            row[arm + "_wape_pct"] = 100 * total / row["intake_kwh"]
        eligible.append(row)
    coverage = dict(files=len(records), early_fits=len(train), eligible=len(eligible),
                    first_months={ym(k): n for k, n in sorted(starts.items())},
                    early=[ym(start), ym(start + HALF - 1)], late=[ym(start + HALF), ym(start + 2 * HALF - 1)],
                    status=dict(Counter(r["status"] for r in audit)))
    return audit, eligible, coverage


def interval(net, out, p_imp, p_exp, start, hours):
    """Supply the horizon's past-day forecasts, with a real preceding day and no wrap."""
    end = start + hours + HORIZON - 1
    if start < 24 or end > len(net) or len({len(net), len(out), len(p_imp), len(p_exp)}) != 1:
        raise ValueError("Window lacks history or prices")
    # roll_plan reads true inputs only at the present hour. Padding makes later actuals unavailable.
    return (np.pad(net[start:start + hours], (0, HORIZON - 1)),
            np.pad(out[start:start + hours], (0, HORIZON - 1)),
            net[start - 24:end - 24], out[start - 24:end - 24], p_imp[start:end], p_exp[start:end])


def simulate(rec, net, out, p_imp, p_exp, size, starts=STARTS, hours=HOURS):
    models = {k: dict(eta=rec[k + "_alpha"] ** -.5, par=rec[k + "_beta"]) for k in ARMS}
    truth = dict(eb=7., pb=3.5, et=capacity_kwh(size), pt=ELEMENT_KW[size], **models["known"])
    windows = [interval(net, out, p_imp, p_exp, s, hours) for s in starts]
    ans, worst = {}, 0.
    for arm, model in models.items():
        prog = Programme(HORIZON, True, True, model["eta"])
        bill = len(windows) * hours / 24 * TARIFF[DEFAULT_TARIFF]["supply_per_day"]
        for window in windows:
            raw, flows, violation, credit = roll_plan(prog, *window, truth, model, hours)
            if not np.isfinite(flows).all() or not np.isfinite(raw - credit) or violation > 1e-7:
                raise ValueError("Non-finite bill, flow or store violation")
            worst = max(worst, violation)
            bill += raw - credit
        ans[arm + "_bill_aud"] = float(bill)
    ans["max_store_violation_kwh"] = float(worst)
    return ans


def one_home(a, rec):
    world = TankWorld31()
    size = int(world.size0[a])
    net = world.net(a, 0)
    out = world.service(a, 0) + leak(world.loss(a, size, 0))
    bills = simulate(rec, net, out, world.p_imp, world.p_exp, size)
    return dict(home=int(world.customers[a]), **rec, **bills)


def summary(rows, dispatch):
    pick = np.random.default_rng(SEED).integers(0, len(rows), (DRAWS, len(rows)))

    def col(key):
        return np.array([row[key] for row in rows], dtype=float)

    def ci(value, draws):
        lo, hi = np.percentile(draws, [2.5, 97.5])
        return dict(value=float(value), lo=float(lo), hi=float(hi))

    def describe(v, paired=False):
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        stats = ci(v.mean(), v[pick].mean(axis=1))
        stats.update(q25=float(q1), median=float(med), q75=float(q3))
        if paired:
            stats.update(lower=int((v < 0).sum()), higher=int((v > 0).sum()), ties=int((v == 0).sum()))
        return stats

    intake = col("intake_kwh")
    intake_boot = intake[pick].sum(axis=1)

    def wape(v):
        return ci(100 * v.sum() / intake.sum(), 100 * v[pick].sum(axis=1) / intake_boot)

    arms, contrasts = {}, {}
    for k in ARMS if dispatch else LEARNED:
        arm = {}
        if k in LEARNED:
            arm.update(wape_pct=wape(col(k + "_abs_kwh")), mae_kwh_month=describe(col(k + "_mae_kwh")))
        if dispatch:
            arm["bill_aud"] = describe(col(k + "_bill_aud"))
        arms[k] = arm
    for a, b in PAIRS + (tuple((k, "known") for k in LEARNED) if dispatch else ()):
        d = {}
        if b in LEARNED:
            errors = col(a + "_abs_kwh") - col(b + "_abs_kwh")
            d.update(wape_pp=wape(errors), mae_kwh_month=describe(errors / col("late"), True))
        if dispatch:
            bills = col(a + "_bill_aud") - col(b + "_bill_aud")
            d["bill_aud"] = describe(bills, True)
            if b in LEARNED:
                d["both_lower"] = int(((errors < 0) & (bills < 0)).sum())
                d["error_lower_bill_higher"] = int(((errors < 0) & (bills > 0)).sum())
        contrasts[f"{a}_minus_{b}"] = d
    return dict(homes=len(rows), late_months=int(col("late").sum()), intake_kwh=float(intake.sum()),
                arms=arms, contrasts=contrasts)


def write_rows(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def lock(out):
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ("results.json", "act.csv", "pairs.csv", "protocol_lock.json")):
        raise FileExistsError("E22 locked or scored. Do not overwrite a run.")
    src = HERE / "e22_protocol.md"
    paths = [src, Path(__file__).resolve(), HERE / "e22_link.sbatch", HERE / "e17_body.py",
             HERE / "e13_core.py", HERE / "env.sh"]
    paths += [SRC / f for f in ("x50_two_bodies.py", "x12_tank_world.py", "x15_tank_world.py",
                                 "x05_world.py", "x02_dispatch.py", "xcommon.py")]
    paths += [SRC.parent / "data/derived" / f for f in ("ausgrid_hourly.npz", "tank_record.npz")]
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    copy = out / "protocol_e22.md"
    if not copy.exists():
        with copy.open("xb") as f:
            f.write(src.read_bytes())
    if hashlib.sha256(copy.read_bytes()).hexdigest() != hashes[src.name]:
        raise ValueError("Staged E22 protocol differs from the job copy")
    record = dict(utc=datetime.now(timezone.utc).isoformat(), sha256=hashes, job=os.environ.get("SLURM_JOB_ID"))
    with (out / "protocol_lock.json").open("x", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    print("E22 locked", json.dumps(record), flush=True)
    return record


def run(project, jobs):
    if os.environ.get("FLEET_VARIANT"):
        raise ValueError("E22 uses only the base world")
    out = project / "outputs/field_validation/e22"
    files = sorted((project / "data/external/act_nextgen").rglob("*-id_*.csv"))
    if not files or len({p.stem.split("id_")[-1] for p in files}) != len(files):
        raise ValueError("Missing or duplicate ACT files")
    world = TankWorld31()
    if len(world.customers) != 81:
        raise ValueError("E22 requires the 81 homes of thermal world 3.1")
    record = lock(out)
    records = Parallel(n_jobs=jobs)(delayed(read_act)(p) for p in files)
    audit, eligible, coverage = combine(records)
    print("E22 coverage", json.dumps(coverage), flush=True)
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(eligible))
    homes = np.argsort(world.customers)
    if len(order) < len(homes):
        homes = rng.permutation(homes)[:len(order)]
    pairs = Parallel(n_jobs=jobs, verbose=5)(delayed(one_home)(int(a), eligible[i])
                                            for a, i in zip(homes, order))
    if len({r["act"] for r in pairs}) != len(pairs) or len({r["home"] for r in pairs}) != len(pairs):
        raise ValueError("ACT or Ausgrid home reused")
    result = dict(protocol="WORLD_SPEC section 27, post hoc to E17/E19/E20",
                  protocol_sha256=record["sha256"]["e22_protocol.md"], coverage=coverage,
                  seed=SEED, draws=DRAWS, dispatch_days=BILL_DAYS, starts_hour=STARTS,
                  max_store_violation_kwh=max(r["max_store_violation_kwh"] for r in pairs),
                  paired=summary(pairs, True), all_act=summary(eligible, False))
    data = json.dumps(result, indent=2, allow_nan=False) + "\n"
    write_rows(out / "act.csv", audit)
    write_rows(out / "pairs.csv", pairs)
    with (out / "results.json").open("x", encoding="utf-8") as f:
        f.write(data)
    print(data, end="")


def self_test():
    """No field data, saved outputs or frozen tests. Test time direction, fitting and billing."""
    first = datetime(2021, 1, 1, tzinfo=timezone.utc).timestamp()
    t = first + np.arange(31 * 288 + 1) * 300
    p = np.cos(np.arange(len(t)) * .1)
    soc = np.r_[0., np.cumsum((p[1:] + p[:-1]) / 24)]
    data = np.column_stack([t, np.ones_like(t), np.zeros_like(t), -p, soc])
    m = monthly(data, timezone.utc)
    assert len(m) == 1 and orient(list(m.values())) == -1
    assert next(iter(m.values()))[3] == 744
    records = []
    for i in range(5):
        months = {}
        for k in range(12 if i != 4 else 6):
            alpha, beta = (1.1 + i * .02, .01) if k < 6 else (1.2, .02)
            c, d = alpha * (100 + k) + 720 * beta, 100 + k
            # The held-out sign moments intentionally disagree with the calibration period.
            values = (c, d) if i % 2 == 0 else (d, c)
            moments = (40, 0, 0, 40, 40, (1 if i % 2 == 0 else -1) * (40 if k < 6 else -40))
            months[2021 * 12 + k] = (*values, 0., 720., moments)
        records.append((str(i), months))
    _, eligible, coverage = combine(records)
    assert coverage["eligible"] == 4 and coverage["early_fits"] == 5
    item = eligible[0]
    np.testing.assert_allclose([item[k + "_alpha"] for k in ARMS], [1.15, 1.1, 1.125, 1.2])
    np.testing.assert_allclose([item[k + "_beta"] for k in ARMS], [.01, .01, .01, .02])
    net = np.arange(120) / 70 - .4
    out = np.full_like(net, .1)
    pi, pe = (v[:120] for v in prices())
    win = interval(net, out, pi, pe, 24, 30)
    np.testing.assert_array_equal(win[2], net[:53])
    assert win[0][30:].sum() == 0
    same = dict(item, own_alpha=item["known_alpha"], own_beta=item["known_beta"])
    costs = simulate(same, net, out, pi, pe, 250, (24,), 30)
    assert costs["own_bill_aud"] == costs["known_bill_aud"]
    check = summary([dict(row, **costs) for row in eligible], True)
    diff = check["contrasts"]["own_minus_kin"]
    expected = check["arms"]["own"]["wape_pct"]["value"] - check["arms"]["kin"]["wape_pct"]["value"]
    np.testing.assert_allclose(diff["wape_pp"]["value"], expected)
    assert check["contrasts"]["own_minus_known"]["bill_aud"]["ties"] == 4
    json.dumps(check, allow_nan=False)
    print("E22 synthetic checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, nargs="?")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif args.project and args.jobs > 0:
        run(args.project, args.jobs)
    else:
        parser.error("Supply PROJECT_ROOT and positive --jobs, or use --self-test")
