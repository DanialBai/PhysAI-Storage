"""E17: can a body model that knows its use predict a real port (analysis/WORLD_SPEC.md section 22).

A storage unit learns, from its own months, how much energy it takes in for what it delivers and for
the hours that pass: C = alpha (D + dS) + beta h, alpha in [1, 5], beta >= 0. Given the use of a later
period it predicts the energy taken in. Test A: the 62 targets of E13, same end year, same error.
Test B: month by month in every storage family, each prediction made from earlier months only.
    python e17_body.py PROJECT_ROOT
Reads PROJECT_ROOT/data/derived/field_validation/e13/eia_storage.sqlite, E13's forecast_targets.csv and
PROJECT_ROOT/data/external/act_nextgen/<record>/*.csv; writes PROJECT_ROOT/outputs/field_validation/e17/.
The definitions of E13 are imported unchanged; the months of an ACT home are those of e16_probe.py.
"""
import calendar
import collections
import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from scipy.optimize import lsq_linear

from e13_core import Fleet, annual, clip, connect

STORAGE_PM = ("BA", "PS", "FW", "CE")
FAMILIES = {"BA:LIB": "lithium-ion plant", "PS": "pumped storage", "BA:NAB": "sodium-based plant",
            "BA:FLB": "flow-battery plant", "BA:NIB": "nickel-based plant", "BA:MIX": "mixed-chemistry plant",
            "FW": "flywheel plant", "CE": "compressed-air plant"}
HOME = "home lithium-ion (ACT)"
LITHIUM, PUMPED = "lithium-ion plant", "pumped storage"
MIN_PAST = {"plant": 12, "home": 6}
CURVE_FROM, MIN_OTHERS, MIN_SOURCES, SOURCE_UNTIL = 3, 3, 10, 2017
BINS = ((3, 5), (6, 11), (12, 23), (24, 47), (48, 10 ** 6))
SEED, DRAWS = 20261211, 2000
PAIRS = (("own", "hold"), ("kin", "hold"), ("other", "hold"), ("own", "kin"))


def quartiles(values, scale=1.0):
    x = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float) * scale
    if not len(x):
        return dict(n=0)
    return dict(n=int(len(x)), q25=float(np.quantile(x, .25)), median=float(np.median(x)),
                q75=float(np.quantile(x, .75)), mean=float(np.mean(x)))


def body(x, h, C):
    """C = alpha x + beta h by bounded least squares; None when the months cannot identify it."""
    x, h, C = (np.asarray(v, dtype=float) for v in (x, h, C))
    if len(C) < 2 or x.sum() <= 0 or C.sum() <= 0:
        return None
    sx, sh = float(np.abs(x).mean()), float(h.mean())
    r = lsq_linear(np.column_stack([x / sx, h / sh]), C, bounds=([sx, 0.0], [5.0 * sx, np.inf]), method="bvls")
    return float(r.x[0] / sx), float(r.x[1] / sh)


def paired(d, rng, scale=1.0):
    """Mean of paired differences with a percentile interval from resampling the units."""
    d = np.asarray([v for v in d if v is not None and np.isfinite(v)], dtype=float) * scale
    if len(d) < 2:
        return dict(n=int(len(d)), mean=float(d.mean()) if len(d) else None)
    draws = d[rng.integers(0, len(d), size=(DRAWS, len(d)))].mean(axis=1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return dict(n=int(len(d)), mean=float(d.mean()), lo=float(lo), hi=float(hi), first_better=int((d < 0).sum()),
                second_better=int((d > 0).sum()))


# ---------------------------------------------------------------------------------------------- records

def plant_months(con):
    """{(plant, prime mover): arrays year, month, C, D, h} over the usable months of section 21."""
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
    for (plant, pm, y, mo), (gross, taken) in sorted(month.items()):
        if gross >= 0 and taken >= 0:
            series[(plant, pm)].append((y, mo, taken, gross, 24.0 * calendar.monthrange(y, mo)[1]))
    return {k: dict(zip(("year", "month", "C", "D", "h"), (np.array(v) for v in zip(*rows))))
            for k, rows in series.items()}


def ratings(con):
    """Rated power by report year: the existing storage generators of a series, summed (MW)."""
    by_year = collections.defaultdict(lambda: collections.defaultdict(float))
    for plant, pm, date, status, mw in con.execute(
            "SELECT plant_id_eia, prime_mover_code, report_date, operational_status, capacity_mw "
            "FROM core_eia860__scd_generators WHERE prime_mover_code IN (?,?,?,?)", STORAGE_PM):
        if status == "existing":
            by_year[(plant, pm)][int(date[:4])] += mw or 0.0

    def rated(key, year):
        years = by_year.get(key)
        if not years:
            return None
        earlier = [y for y in years if y <= year]
        p = years[max(earlier)] if earlier else years[min(years)]
        return p if p > 0 else None

    return rated


def families(con, keys):
    tech = collections.defaultdict(set)
    for plant, c1, c2 in con.execute(
            "SELECT plant_id_eia, storage_technology_code_1, storage_technology_code_2 "
            "FROM core_eia860__scd_generators_energy_storage"):
        if c1:
            tech[plant].add(c1)
        if c2:
            tech[plant].add(c2)
    out = {}
    for plant, pm in keys:
        family = pm
        if pm == "BA":
            codes = tech.get(plant, set())
            family = "BA:" + (next(iter(codes)) if len(codes) == 1 else "MIX" if codes else "unknown")
        out[(plant, pm)] = FAMILIES.get(family)
    return out


def home_months(path):
    """One ACT home: the eligible months of e16_probe.py with C, D, the change of the store and hours."""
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
    year, mon, limits, labels = start.year, start.month, [], []
    while True:
        boundary = int(datetime(year, mon, 1, tzinfo=tz).timestamp())
        limits.append(boundary)
        labels.append((year, mon))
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
    rows = []
    for im in range(len(limits) - 1):
        take = ok & (months == im)
        covered = float(dt[take].sum() / (limits[im + 1] - limits[im]))
        if covered < .8 or load_e[take].sum() <= 0:
            continue
        c, d, delta = (float(v[take].sum()) for v in (charge, discharge, ds))
        rows.append((labels[im][0], labels[im][1], c, d, delta, float(hours[take].sum())))
    if not rows:
        return None
    out = dict(zip(("year", "month", "C", "D", "dS", "h"), (np.array(v) for v in zip(*rows))))
    finite = np.abs(batt[np.isfinite(batt)])
    out["P"] = float(np.quantile(finite, .995)) if len(finite) else None
    return out


# ---------------------------------------------------------------------------------------------- test B

class Unit:
    """One series prepared for the month-by-month test: its months in order and a body after every n of them."""

    def __init__(self, name, family, kind, rec, rated):
        self.name, self.family, self.kind = name, family, kind
        self.year = rec["year"].astype(int)
        self.t = self.year * 12 + rec["month"].astype(int) - 1
        self.C, self.D, self.h = rec["C"].astype(float), rec["D"].astype(float), rec["h"].astype(float)
        self.x = self.D + rec["dS"] if "dS" in rec else self.D
        self.rated = rated
        n = len(self.C)
        self.fits = [body(self.x[:k], self.h[:k], self.C[:k]) if k >= CURVE_FROM else None for k in range(n + 1)]

    def as_of(self, grid, years):
        """The body the unit had before each month of the grid, as alpha and beta over rated power."""
        past = np.searchsorted(self.t, grid, side="left")
        alpha, bp = np.full(len(grid), np.nan), np.full(len(grid), np.nan)
        need = MIN_PAST[self.kind]
        for g, k in enumerate(past):
            f = self.fits[k] if k >= need else None
            p = self.rated(int(years[g]))
            if f is not None and p:
                alpha[g], bp[g] = f[0], f[1] / p
        return alpha, bp


def median_body(alpha, bp, skip=None):
    """Median alpha and beta over rated power across the units of a column, leaving one out if asked."""
    keep = np.isfinite(alpha) & np.isfinite(bp)
    if skip is not None:
        keep[skip] = False
    if keep.sum() < MIN_OTHERS:
        return None
    return float(np.median(alpha[keep])), float(np.median(bp[keep]))


def score_units(units, rng):
    grid = np.arange(min(u.t.min() for u in units), max(u.t.max() for u in units) + 1)
    years = grid // 12
    by_family = collections.defaultdict(list)
    for u in units:
        by_family[u.family].append(u)
    state = {}
    for family, members in by_family.items():
        cols = [u.as_of(grid, years) for u in members]
        state[family] = (np.array([c[0] for c in cols]), np.array([c[1] for c in cols]))
    series_rows, summary = [], {}
    for family, members in sorted(by_family.items()):
        reference = PUMPED if family == LITHIUM else LITHIUM
        A, B = state[family]
        refA, refB = state.get(reference, (None, None))
        need = MIN_PAST[members[0].kind]
        per_unit, curve = [], {b: collections.defaultdict(float) for b in BINS}
        curve2 = {b: collections.defaultdict(float) for b in BINS}
        for j, u in enumerate(members):
            n = len(u.C)
            pred = {k: np.full(n, np.nan) for k in ("hold", "own", "kin", "other", "hind")}
            last = u.fits[n]
            for i in range(n):
                g = int(u.t[i] - grid[0])
                if i >= 1:
                    lo = max(0, i - 12)
                    taken = u.C[lo:i].sum()
                    rho = clip(u.x[lo:i].sum() / taken) if taken > 0 else 1.0
                    pred["hold"][i] = u.x[i] / rho
                if u.fits[i] is not None:
                    pred["own"][i] = u.fits[i][0] * u.x[i] + u.fits[i][1] * u.h[i]
                if last is not None:
                    pred["hind"][i] = last[0] * u.x[i] + last[1] * u.h[i]
                p = u.rated(int(u.year[i]))
                if p:
                    kin = median_body(A[:, g], B[:, g], skip=j)
                    if kin is not None:
                        pred["kin"][i] = kin[0] * u.x[i] + kin[1] * p * u.h[i]
                    if refA is not None:
                        other = median_body(refA[:, g], refB[:, g])
                        if other is not None:
                            pred["other"][i] = other[0] * u.x[i] + other[1] * p * u.h[i]
            err = {k: np.abs(v - u.C) for k, v in pred.items()}
            idx = np.arange(n)
            main = idx >= need
            row = dict(series=u.name, family=family, months=n, taken=float(u.C.sum()), delivered=float(u.D.sum()),
                       alpha=last[0] if last else None, beta=last[1] if last else None)
            sums = {}
            for k in pred:
                m = main & np.isfinite(pred[k])
                c = float(u.C[m].sum())
                row[f"months_{k}"] = int(m.sum())
                row[f"wape_{k}"] = float(err[k][m].sum() / c) if c > 0 else None
                sums[k] = (float(err[k][m].sum()), c)
            for a, b in PAIRS:
                m = main & np.isfinite(pred[a]) & np.isfinite(pred[b])
                c = float(u.C[m].sum())
                row[f"diff_{a}_{b}"] = float((err[a][m].sum() - err[b][m].sum()) / c) if c > 0 else None
                sums[(a, b)] = (float(err[a][m].sum()), float(err[b][m].sum()), c, int(m.sum()))
            per_unit.append((row, sums))
            series_rows.append(row)
            for lo_b, hi_b in BINS:
                inbin = (idx >= lo_b) & (idx <= hi_b)
                m3 = inbin & np.isfinite(pred["own"]) & np.isfinite(pred["kin"]) & np.isfinite(pred["hold"])
                m2 = inbin & np.isfinite(pred["own"]) & np.isfinite(pred["hold"])
                for store, m, names in ((curve, m3, ("own", "kin", "hold")), (curve2, m2, ("own", "hold"))):
                    if m.any():
                        c = store[(lo_b, hi_b)]
                        c["taken"] += float(u.C[m].sum())
                        c["months"] += int(m.sum())
                        c["series"] += 1
                        for k in names:
                            c[k] += float(err[k][m].sum())
        out = dict(series=len(members), months=int(sum(len(u.C) for u in members)), reference_for_other=reference,
                   port_ratio=quartiles(r["delivered"] / r["taken"] for r, _ in per_unit if r["taken"] > 0),
                   alpha=quartiles(r["alpha"] for r, _ in per_unit), predictors={}, pairs={}, curve=[], curve_own_hold=[])
        for k in ("hold", "own", "kin", "other", "hind"):
            e = sum(s[k][0] for _, s in per_unit)
            c = sum(s[k][1] for _, s in per_unit)
            out["predictors"][k] = dict(
                series=sum(r[f"wape_{k}"] is not None for r, _ in per_unit),
                months=int(sum(r[f"months_{k}"] for r, _ in per_unit)),
                wape_percent=quartiles((r[f"wape_{k}"] for r, _ in per_unit), 100.0),
                pooled_percent=100.0 * e / c if c > 0 else None)
        for a, b in PAIRS:
            ea = sum(s[(a, b)][0] for _, s in per_unit)
            eb = sum(s[(a, b)][1] for _, s in per_unit)
            c = sum(s[(a, b)][2] for _, s in per_unit)
            d = paired([r[f"diff_{a}_{b}"] for r, _ in per_unit], rng, 100.0)
            d.update(months=int(sum(s[(a, b)][3] for _, s in per_unit)), taken=c,
                     pooled_first_percent=100.0 * ea / c if c > 0 else None,
                     pooled_second_percent=100.0 * eb / c if c > 0 else None)
            out["pairs"][f"{a}_minus_{b}"] = d
        for store, target, names in ((curve, "curve", ("own", "kin", "hold")), (curve2, "curve_own_hold", ("own", "hold"))):
            for (lo_b, hi_b), c in store.items():
                if c["taken"] > 0:
                    entry = dict(past_months=f"{lo_b}-{hi_b}" if hi_b < 10 ** 6 else f"{lo_b}+",
                                 series=int(c["series"]), months=int(c["months"]), taken=c["taken"])
                    entry.update({f"{k}_percent": 100.0 * c[k] / c["taken"] for k in names})
                    out[target].append(entry)
        last_year = collections.defaultdict(float)
        for u in members:
            m = u.year == 2025
            last_year["taken"] += float(u.C[m].sum())
            last_year["delivered"] += float(u.D[m].sum())
            last_year["series"] += int(m.any())
        out["year_2025"] = dict(last_year)
        summary[family] = out
    return summary, series_rows


# ---------------------------------------------------------------------------------------------- test A

def test_a(con, project, months, rated, rng):
    fleet, series = Fleet(con), annual(con)
    with (project / "outputs/field_validation/e13/forecast_targets.csv").open(encoding="utf-8") as f:
        table = list(csv.DictReader(f))
    again = [abs(clip(series[(int(r["plant"]), "BA")][int(r["y2"])][0])
                 - series[(int(r["plant"]), "BA")][int(r["y_end"])][0]) * 100 for r in table]
    locked = [float(r["err_hold"]) for r in table]
    if abs(np.mean(again) - np.mean(locked)) > 1e-9:
        raise SystemExit(f"hold recomputed {np.mean(again)!r}, E13 has {np.mean(locked)!r}: nothing scored")
    lithium = [k for k in series if k[1] == "BA" and fleet.tech(k) == "LIB" and fleet.cohort(k) is not None]
    pools = dict(kin=[k for k in lithium if fleet.cohort(k) <= SOURCE_UNTIL], other=[k for k in series if k[1] == "PS"])

    def fit_until(key, year):
        rec = months.get(key)
        if rec is None:
            return None, 0
        m = rec["year"] <= year
        if m.sum() < MIN_PAST["plant"]:
            return None, int(m.sum())
        return body(rec["D"][m], rec["h"][m], rec["C"][m]), int(m.sum())

    fleets = {}
    for cutoff in sorted({int(r["y2"]) for r in table}):
        fleets[cutoff] = {}
        for name, pool in pools.items():
            alpha, bp = [], []
            for k in pool:
                f, _ = fit_until(k, cutoff)
                p = rated(k, cutoff)
                if f is not None and p:
                    alpha.append(f[0])
                    bp.append(f[1] / p)
            fleets[cutoff][name] = dict(plants=len(alpha), alpha=float(np.median(alpha)) if alpha else None,
                                        beta_over_p=float(np.median(bp)) if bp else None)
    rows = []
    for r in table:
        key, y2, y_end = (int(r["plant"]), "BA"), int(r["y2"]), int(r["y_end"])
        truth, delivered = series[key][y_end]
        hours = 8784.0 if calendar.isleap(y_end) else 8760.0
        p = rated(key, y2)
        rec = months[key]
        row = dict(plant=key[0], y2=y2, y_end=y_end, truth=truth, delivered_end=delivered, rated_mw=p,
                   hold=float(r["hold"]), err_hold=float(r["err_hold"]), err_trend_own=float(r["err_own"]),
                   err_trend_kin=float(r["err_source"]) if r["err_source"] else None)

        def given_use(alpha, beta):
            return clip(delivered / (alpha * delivered + beta * hours))

        own, used = fit_until(key, y2)
        row.update(months_used=used, alpha=own[0] if own else None, beta=own[1] if own else None)
        row["own"] = given_use(*own) if own else None
        for name in ("kin", "other"):
            f = fleets[y2][name]
            row[name] = given_use(f["alpha"], f["beta_over_p"] * p) if f["plants"] >= MIN_SOURCES and p else None
        m = rec["year"] <= y2
        row["ratio"] = clip(rec["D"][m].sum() / rec["C"][m].sum()) if rec["C"][m].sum() > 0 else None
        hind, _ = fit_until(key, y_end)
        row["hind"] = given_use(*hind) if hind else None
        for k in ("own", "kin", "other", "ratio", "hind"):
            row[f"err_{k}"] = abs(row[k] - truth) * 100 if row[k] is not None else None
        rows.append(row)

    def col(name):
        return [r[name] for r in rows]

    out = dict(targets=len(rows), hold_recomputed=float(np.mean(again)), fleets={str(c): v for c, v in fleets.items()},
               error_points={k: quartiles(col(f"err_{k}")) for k in
                             ("hold", "trend_own", "trend_kin", "own", "kin", "other", "ratio", "hind")},
               pairs={})
    for a, b in (("own", "hold"), ("kin", "hold"), ("other", "hold"), ("own", "kin"), ("ratio", "hold"),
                 ("hind", "hold")):
        d = [r[f"err_{a}"] - r[f"err_{b}"] for r in rows if r[f"err_{a}"] is not None and r[f"err_{b}"] is not None]
        out["pairs"][f"{a}_minus_{b}"] = paired(d, rng)
    out["own_body"] = dict(alpha=quartiles(col("alpha")),
                           beta_over_p=quartiles(r["beta"] / r["rated_mw"] for r in rows
                                                 if r["beta"] is not None and r["rated_mw"]))
    return out, rows


# ---------------------------------------------------------------------------------------------- main

def write_csv(path, rows):
    keys = sorted({k for r in rows for k in r})
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    project = Path(sys.argv[1])
    out = project / "outputs/field_validation/e17"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    con = connect(project)
    months, rated = plant_months(con), ratings(con)
    result = dict(protocol="analysis/WORLD_SPEC.md section 22", seed=SEED, draws=DRAWS)
    result["test_a"], target_rows = test_a(con, project, months, rated, rng)
    write_csv(out / "targets_e17.csv", target_rows)
    family = families(con, months)
    units = [Unit(f"{k[0]}:{k[1]}", family[k], "plant", rec, lambda year, k=k: rated(k, year))
             for k, rec in sorted(months.items()) if family[k] is not None and len(rec["C"]) > CURVE_FROM]
    files = sorted((project / "data/external/act_nextgen").rglob("*-id_*.csv"))
    homes = 0
    for path in files:
        rec = home_months(path)
        if rec is not None and len(rec["C"]) > CURVE_FROM:
            homes += 1
            units.append(Unit(path.stem.split("id_")[-1], HOME, "home", rec, lambda year, p=rec["P"]: p))
    result["counts"] = dict(plant_series=len(months), scored_plant_series=len(units) - homes, act_files=len(files),
                            act_series=homes)
    result["test_b"], series_rows = score_units(units, rng)
    write_csv(out / "series_e17.csv", series_rows)
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
