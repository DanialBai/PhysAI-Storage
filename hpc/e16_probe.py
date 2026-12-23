"""E16 probe: in which channel real storage loses energy (analysis/WORLD_SPEC.md section 21).

Descriptive only. For every series a least-squares fit, month by month, of the port loss on the
energy taken in and on the hours: L = a C + b h. Nothing is dropped and no coefficient is clipped.
    python e16_probe.py PROJECT_ROOT
Reads PROJECT_ROOT/data/derived/field_validation/e13/eia_storage.sqlite and
PROJECT_ROOT/data/external/act_nextgen/<record>/*.csv; writes PROJECT_ROOT/outputs/field_validation/e16/.
"""
import calendar
import collections
import csv
import json
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

STORAGE_PM = ("BA", "PS", "FW", "CE")
MIN_MONTHS_PLANT, MIN_MONTHS_HOME = 24, 6


def quartiles(values):
    x = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if not len(x):
        return dict(n=0)
    return dict(n=int(len(x)), q25=float(np.quantile(x, .25)), median=float(np.median(x)),
                q75=float(np.quantile(x, .75)), mean=float(np.mean(x)))


def fit(C, D, L, h):
    """L = a C + b h by least squares, with what the fit implies for the series."""
    C, D, L, h = (np.asarray(v, dtype=float) for v in (C, D, L, h))
    X = np.column_stack([C, h])
    (a, b), *_ = np.linalg.lstsq(X, L, rcond=None)
    resid = L - X @ np.array([a, b])
    tss = float(((L - L.mean()) ** 2).sum())
    idle = (D == 0) & (C > 0)
    total = float(L.sum())
    return dict(months=int(len(L)), a=float(a), b=float(b),
                r2=float(1 - (resid ** 2).sum() / tss) if tss > 0 else None,
                idle_share=float(b * h.sum() / total) if total > 0 else None,
                idle_energy=float(b * h.sum()), loss=total, taken=float(C.sum()), delivered=float(D.sum()),
                hours=float(h.sum()), idle_months=int(idle.sum()),
                idle_month_rate=float(L[idle].sum() / h[idle].sum()) if idle.any() else None,
                ratio=float(D.sum() / C.sum()) if C.sum() > 0 else None,
                out_of_range=bool(a < 0 or a > 1 or b < 0))


def plants(project):
    con = sqlite3.connect(f"file:{project / 'data/derived/field_validation/e13/eia_storage.sqlite'}?mode=ro", uri=True)
    month = collections.defaultdict(lambda: [0.0, 0.0])
    for plant, pm, date, gross, net in con.execute(
            "SELECT plant_id_eia, prime_mover_code, report_date, gross_generation_mwh, net_generation_mwh "
            "FROM core_eia923__monthly_energy_storage"):
        if gross is None or net is None:
            continue
        m = month[(plant, pm, int(date[:4]), int(date[5:7]))]
        m[0] += gross
        m[1] += gross - net
    series = collections.defaultdict(list)
    dropped = 0
    for (plant, pm, y, mo), (gross, taken) in sorted(month.items()):
        if gross < 0 or taken < 0:
            dropped += 1
            continue
        series[(plant, pm)].append((y, mo, taken, gross, 24.0 * calendar.monthrange(y, mo)[1]))
    # Ratings: the latest year in which the generators of the series were existing, summed.
    rating = collections.defaultdict(lambda: collections.defaultdict(lambda: [0.0, 0.0, 0]))
    for plant, pm, date, status, mw, mwh in con.execute(
            "SELECT plant_id_eia, prime_mover_code, report_date, operational_status, capacity_mw, "
            "energy_storage_capacity_mwh FROM core_eia860__scd_generators WHERE prime_mover_code IN (?,?,?,?)",
            STORAGE_PM):
        if status != "existing":
            continue
        r = rating[(plant, pm)][int(date[:4])]
        r[0] += mw or 0.0
        r[1] += mwh or 0.0
        r[2] += 1 if mwh else 0
    tech = collections.defaultdict(set)
    for plant, gen, c1, c2 in con.execute(
            "SELECT plant_id_eia, generator_id, storage_technology_code_1, storage_technology_code_2 "
            "FROM core_eia860__scd_generators_energy_storage"):
        if c1:
            tech[plant].add(c1)
        if c2:
            tech[plant].add(c2)
    rows = []
    for (plant, pm), months in series.items():
        if len(months) < MIN_MONTHS_PLANT:
            continue
        y, mo, C, D, h = (np.array(v) for v in zip(*months))
        r = fit(C, D, C - D, h)
        family = pm
        if pm == "BA":
            codes = tech.get(plant, set())
            family = "BA:" + (codes.copy().pop() if len(codes) == 1 else "MIX" if codes else "unknown")
        years = rating.get((plant, pm), {})
        P = E = None
        if years:
            mw, mwh, n = years[max(years)]
            P = mw if mw > 0 else None
            E = mwh if mwh > 0 and n else None
        span = len(months) / 12.0
        r.update(plant=plant, family=family, first=f"{y[0]}-{mo[0]:02}", last=f"{y[-1]}-{mo[-1]:02}",
                 rated_mw=P, rated_mwh=E, b_over_p=r["b"] / P if P else None,
                 b_day_over_e=r["b"] * 24 / E if E else None,
                 cycles_per_year=r["delivered"] / E / span if E else None,
                 capacity_factor=r["delivered"] / (P * r["hours"]) if P else None,
                 idle_month_share=r["idle_months"] / r["months"])
        rows.append(r)
    return rows, dict(months_dropped_negative=dropped, series_seen=len(series))


def home(path):
    """One ACT home: the eligible months of x34_field.py, each with C, D, loss and hours."""
    names = ("original index", "load power (kW)", "solar power (kW)", "battery power (kW)", "battery SoC (kWh)")
    with path.open(encoding="utf-8-sig") as src:
        header = next(csv.reader(src))
        data = np.genfromtxt(src, delimiter=",", usecols=[header.index(c) for c in names], ndmin=2)
    t, load, pv, batt, soc = data.T
    dt = np.diff(t)
    time_ok = np.isfinite(dt) & (dt > 0) & (dt <= 450)
    ok = time_ok & np.all(np.isfinite(data[:-1]), axis=1) & np.all(np.isfinite(data[1:]), axis=1)
    power = (batt[1:] + batt[:-1]) * .5
    ds = np.diff(soc)
    valid = ok & (np.abs(power) > 0.05)
    corr = np.nan
    if valid.sum() >= 30:
        rate = ds[valid] * 3600 / dt[valid]
        if np.std(rate) > 0 and np.std(power[valid]) > 0:
            corr = np.corrcoef(power[valid], rate)[0, 1]
    if not (np.isfinite(corr) and abs(corr) >= .2):
        return None
    tz = ZoneInfo("Australia/Sydney")
    start = datetime.fromtimestamp(float(np.nanmin(t)), tz)
    year, mon, limits = start.year, start.month, []
    while True:
        boundary = int(datetime(year, mon, 1, tzinfo=tz).timestamp())
        limits.append(boundary)
        if boundary > np.nanmax(t):
            break
        year, mon = (year + 1, 1) if mon == 12 else (year, mon + 1)
    limits = np.asarray(limits)
    months = np.clip(np.searchsorted(limits, t[:-1], side="right") - 1, 0, len(limits) - 2)
    ok &= t[1:] <= limits[months + 1]
    hours = dt / 3600
    sign = 1 if corr > 0 else -1
    cp, dp = np.maximum(sign * batt, 0), np.maximum(-sign * batt, 0)
    charge, discharge = (cp[1:] + cp[:-1]) * .5 * hours, (dp[1:] + dp[:-1]) * .5 * hours
    load_e = (load[:-1] + load[1:]) * .5 * hours
    C, D, L, H = [], [], [], []
    for im in range(len(limits) - 1):
        take = ok & (months == im)
        covered = float(dt[take].sum() / (limits[im + 1] - limits[im]))
        if covered < .8 or load_e[take].sum() <= 0:
            continue
        c, d, delta = (float(v[take].sum()) for v in (charge, discharge, ds))
        C.append(c), D.append(d), L.append(c - d - delta), H.append(float(hours[take].sum()))
    if len(C) < MIN_MONTHS_HOME:
        return None
    r = fit(C, D, L, H)
    finite = soc[np.isfinite(soc)]
    E = float(np.quantile(finite, .995) - np.quantile(finite, .005))
    span = r["hours"] / 8760.0
    r.update(plant=path.stem.split("id_")[-1], family="home battery (ACT)", rated_mw=None, rated_mwh=E,
             b_over_p=None, b_day_over_e=r["b"] * 24 / E if E > 0 else None,
             cycles_per_year=r["delivered"] / E / span if E > 0 else None, capacity_factor=None,
             idle_month_share=r["idle_months"] / r["months"], b_watts=1000 * r["b"])
    return r


def summarise(rows):
    out = {}
    for family in sorted({r["family"] for r in rows}):
        g = [r for r in rows if r["family"] == family]
        loss, idle = sum(r["loss"] for r in g), sum(r["idle_energy"] for r in g)
        out[family] = dict(
            series=len(g), months=int(sum(r["months"] for r in g)),
            a=quartiles(r["a"] for r in g), b_over_p=quartiles(r["b_over_p"] for r in g),
            b_day_over_e=quartiles(r["b_day_over_e"] for r in g),
            idle_share=quartiles(r["idle_share"] for r in g),
            idle_share_pooled=idle / loss if loss > 0 else None,
            r2=quartiles(r["r2"] for r in g), cycles_per_year=quartiles(r["cycles_per_year"] for r in g),
            capacity_factor=quartiles(r["capacity_factor"] for r in g),
            port_ratio=quartiles(r["ratio"] for r in g),
            idle_month_share=quartiles(r["idle_month_share"] for r in g),
            series_with_idle_months=sum(r["idle_months"] > 0 for r in g),
            idle_month_rate_over_p=quartiles(
                r["idle_month_rate"] / r["rated_mw"] for r in g if r["idle_month_rate"] is not None and r["rated_mw"]),
            out_of_range=sum(r["out_of_range"] for r in g),
            b_watts=quartiles(r.get("b_watts") for r in g))
    return out


def main():
    project = Path(sys.argv[1])
    out = project / "outputs/field_validation/e16"
    out.mkdir(parents=True, exist_ok=True)
    rows, counts = plants(project)
    homes = []
    files = sorted((project / "data/external/act_nextgen").rglob("*-id_*.csv"))
    for path in files:
        r = home(path)
        if r is not None:
            homes.append(r)
    counts.update(act_files=len(files), act_series=len(homes))
    every = rows + homes
    keys = sorted({k for r in every for k in r})
    with (out / "series.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(every)
    result = dict(protocol="analysis/WORLD_SPEC.md section 21", counts=counts, families=summarise(every))
    (out / "probe.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
