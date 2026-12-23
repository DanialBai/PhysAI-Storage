"""E18: two weaknesses of E17 looked into (analysis/WORLD_SPEC.md section 23). Post hoc to E17.

1. A fleet model that knows what a plant is and how it is used (lithium-ion plants): the median model
   of the 20 most similar other plants instead of the median of all of them.
2. An own model that forgets (the latest 12 or 24 months) or starts again when the filings show that
   the body was changed, in every family.
    python e18_extend.py PROJECT_ROOT
Data, usable months, the body model, the holding forecast and the scoring are those of e17_body.py.
"""
import collections
import csv
import json
import sys
from pathlib import Path

import numpy as np

from e13_core import Fleet, clip, connect
from e17_body import (BINS, CURVE_FROM, DRAWS, HOME, LITHIUM, MIN_OTHERS, MIN_PAST, SEED, STORAGE_PM, Unit, body,
                      families, home_months, median_body, paired, plant_months, quartiles)

NEIGHBOURS, STEP, MIN_SINCE = 20, 0.10, 6
OWN_FORMS = ("hold", "own", "o12", "o24", "os")
OWN_PAIRS = (("own", "hold"), ("o12", "hold"), ("o24", "hold"), ("os", "hold"), ("o12", "own"), ("os", "own"))
KIN_FORMS = ("hold", "own", "k0", "k0c", "k1", "k2")
KIN_PAIRS = (("k1", "k0"), ("k2", "k0"), ("k2", "k0c"), ("k1", "hold"), ("k2", "hold"), ("own", "k2"), ("k0c", "k0"))


def capacities(con):
    """{series: {report year: (MW, MWh)}} over the existing storage generators of Form EIA-860."""
    by_year = collections.defaultdict(lambda: collections.defaultdict(lambda: [0.0, 0.0]))
    for plant, pm, date, status, mw, mwh in con.execute(
            "SELECT plant_id_eia, prime_mover_code, report_date, operational_status, capacity_mw, "
            "energy_storage_capacity_mwh FROM core_eia860__scd_generators WHERE prime_mover_code IN (?,?,?,?)",
            STORAGE_PM):
        if status == "existing":
            r = by_year[(plant, pm)][int(date[:4])]
            r[0] += mw or 0.0
            r[1] += mwh or 0.0
    return {k: dict(v) for k, v in by_year.items()}


def regulation(con):
    """{plant: {report year: whether any of its storage generators is filed as serving frequency regulation}}."""
    out = collections.defaultdict(dict)
    for plant, date, flag in con.execute(
            "SELECT plant_id_eia, report_date, served_frequency_regulation FROM core_eia860__scd_generators_energy_storage"):
        y = int(date[:4])
        out[plant][y] = bool(out[plant].get(y, False) or flag)
    return dict(out)


def as_of(years, year):
    """The entry of the latest report year not later than year, else of the earliest."""
    if not years:
        return None
    earlier = [y for y in years if y <= year]
    return years[max(earlier)] if earlier else years[min(years)]


def step_years(cap):
    """Report years in which rated power or energy capacity moved by 10% or more from the year before on file."""
    ys, out = sorted(cap), []
    for y0, y1 in zip(ys, ys[1:]):
        (p0, e0), (p1, e1) = cap[y0], cap[y1]
        if (p0 > 0 and abs(p1 / p0 - 1) >= STEP) or (e0 > 0 and e1 > 0 and abs(e1 / e0 - 1) >= STEP):
            out.append(y1)
    return out


def wape(err, C, m):
    c = float(C[m].sum())
    return (float(err[m].sum()), c) if c > 0 else (0.0, 0.0)


def summarise(per_unit, forms, pairs, rng):
    out = dict(predictors={}, pairs={})
    for k in forms:
        e = sum(s[k][0] for _, s in per_unit)
        c = sum(s[k][1] for _, s in per_unit)
        out["predictors"][k] = dict(series=sum(r[f"wape_{k}"] is not None for r, _ in per_unit),
                                    months=int(sum(r[f"months_{k}"] for r, _ in per_unit)),
                                    wape_percent=quartiles((r[f"wape_{k}"] for r, _ in per_unit), 100.0),
                                    pooled_percent=100.0 * e / c if c > 0 else None)
    for a, b in pairs:
        ea = sum(s[(a, b)][0] for _, s in per_unit)
        eb = sum(s[(a, b)][1] for _, s in per_unit)
        c = sum(s[(a, b)][2] for _, s in per_unit)
        d = paired([r[f"diff_{a}_{b}"] for r, _ in per_unit], rng, 100.0)
        d.update(months=int(sum(s[(a, b)][3] for _, s in per_unit)),
                 pooled_first_percent=100.0 * ea / c if c > 0 else None,
                 pooled_second_percent=100.0 * eb / c if c > 0 else None)
        out["pairs"][f"{a}_minus_{b}"] = d
    return out


def score_row(u, pred, forms, pairs, need):
    err = {k: np.abs(v - u.C) for k, v in pred.items()}
    main = np.arange(len(u.C)) >= need
    row, sums = dict(series=u.name, family=u.family, months=len(u.C)), {}
    for k in forms:
        m = main & np.isfinite(pred[k])
        sums[k] = wape(err[k], u.C, m)
        row[f"months_{k}"] = int(m.sum())
        row[f"wape_{k}"] = sums[k][0] / sums[k][1] if sums[k][1] > 0 else None
    for a, b in pairs:
        m = main & np.isfinite(pred[a]) & np.isfinite(pred[b])
        c = float(u.C[m].sum())
        row[f"diff_{a}_{b}"] = float((err[a][m].sum() - err[b][m].sum()) / c) if c > 0 else None
        sums[(a, b)] = (float(err[a][m].sum()), float(err[b][m].sum()), c, int(m.sum()))
    return row, sums, err


def base_forecasts(u):
    """The holding forecast and the own model of section 22, month by month."""
    n = len(u.C)
    hold, own = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(n):
        if i >= 1:
            lo = max(0, i - 12)
            taken = u.C[lo:i].sum()
            hold[i] = u.x[i] / (clip(u.x[lo:i].sum() / taken) if taken > 0 else 1.0)
        if u.fits[i] is not None:
            own[i] = u.fits[i][0] * u.x[i] + u.fits[i][1] * u.h[i]
    return hold, own


# ---------------------------------------------------------------------------------------------- forgetting

def forgetting(units, steps, rng):
    by_family = collections.defaultdict(list)
    for u in units:
        by_family[u.family].append(u)
    summary, rows = {}, []
    for family, members in sorted(by_family.items()):
        need = MIN_PAST[members[0].kind]
        per_unit = []
        change = dict(series_with_change=0, before=[0.0, 0.0], after=[0.0, 0.0], unchanged=[0.0, 0.0],
                      own_abs_error_changed=0.0, own_abs_error_all=0.0)
        for u in members:
            n = len(u.C)
            hold, own = base_forecasts(u)
            pred = dict(hold=hold, own=own, o12=np.full(n, np.nan), o24=np.full(n, np.nan), os=np.full(n, np.nan))
            years = steps.get(u.name, [])
            for i in range(CURVE_FROM, n):
                for k, w in (("o12", 12), ("o24", 24)):
                    f = body(u.x[max(0, i - w):i], u.h[max(0, i - w):i], u.C[max(0, i - w):i])
                    if f is not None:
                        pred[k][i] = f[0] * u.x[i] + f[1] * u.h[i]
                since = [y for y in years if y <= u.year[i]]
                if u.kind == "home":
                    continue
                if not since:
                    pred["os"][i] = own[i]
                    continue
                start = int(np.searchsorted(u.year, max(since), side="left"))
                if i - start >= MIN_SINCE:
                    f = body(u.x[start:i], u.h[start:i], u.C[start:i])
                    pred["os"][i] = f[0] * u.x[i] + f[1] * u.h[i] if f is not None else hold[i]
                else:
                    pred["os"][i] = hold[i]
            row, sums, err = score_row(u, pred, OWN_FORMS, OWN_PAIRS, need)
            main = (np.arange(n) >= need) & np.isfinite(own)
            total = wape(err["own"], u.C, main)
            change["own_abs_error_all"] += total[0]
            if years:
                first = int(np.searchsorted(u.year, min(years), side="left"))
                idx = np.arange(n)
                b, a = wape(err["own"], u.C, main & (idx < first)), wape(err["own"], u.C, main & (idx >= first))
                change["series_with_change"] += 1
                change["own_abs_error_changed"] += total[0]
                for store, v in ((change["before"], b), (change["after"], a)):
                    store[0] += v[0]
                    store[1] += v[1]
            else:
                change["unchanged"][0] += total[0]
                change["unchanged"][1] += total[1]
            row["changes"] = len(years)
            per_unit.append((row, sums))
            rows.append(row)
        out = summarise(per_unit, OWN_FORMS, OWN_PAIRS, rng)
        pct = lambda v: 100.0 * v[0] / v[1] if v[1] > 0 else None  # noqa: E731
        out.update(series=len(members), body_changes=dict(
            series_with_change=change["series_with_change"],
            own_before_first_change_percent=pct(change["before"]), own_after_first_change_percent=pct(change["after"]),
            own_in_unchanged_series_percent=pct(change["unchanged"]),
            share_of_own_abs_error_in_changed_series=(change["own_abs_error_changed"] / change["own_abs_error_all"]
                                                      if change["own_abs_error_all"] > 0 else None)))
        summary[family] = out
    return summary, rows


# ---------------------------------------------------------------------------------------------- the fleet model

def nearest(target, features, eligible, scale):
    """Indices of the NEIGHBOURS eligible rows nearest to target in the scaled features (all, if fewer)."""
    idx = np.flatnonzero(eligible)
    if len(idx) < MIN_OTHERS:
        return None
    d = (((features[idx] - target) / scale) ** 2).sum(axis=1)
    return idx[np.argsort(d, kind="stable")[:NEIGHBOURS]]


def fleet_models(units, keys, cap, flags, fleet, rng):
    grid = np.arange(min(u.t.min() for u in units), max(u.t.max() for u in units) + 1)
    years = grid // 12
    n, g_n = len(units), len(grid)
    A, B = np.full((n, g_n), np.nan), np.full((n, g_n), np.nan)
    logp, logd, util, flag = (np.full((n, g_n), np.nan) for _ in range(4))
    first = np.full(n, np.nan)
    for j, (u, key) in enumerate(zip(units, keys)):
        A[j], B[j] = u.as_of(grid, years)
        began = fleet.first_year(key)
        first[j] = np.nan if began is None else began
        past = np.searchsorted(u.t, grid, side="left")
        cum_d, cum_h = np.concatenate([[0.0], np.cumsum(u.D)]), np.concatenate([[0.0], np.cumsum(u.h)])
        for g in range(g_n):
            c = as_of(cap.get(key), int(years[g]))
            f = as_of(flags.get(key[0]), int(years[g]))
            if c and c[0] > 0:
                logp[j, g] = np.log10(c[0])
                if c[1] > 0:
                    logd[j, g] = np.log10(c[1] / c[0])
                if cum_h[past[g]] > 0:
                    util[j, g] = np.log10(cum_d[past[g]] / (c[0] * cum_h[past[g]]) + 1e-4)
            if f is not None:
                flag[j, g] = 1.0 if f else 0.0
    per_unit, rows = [], []
    curve = {b: collections.defaultdict(float) for b in BINS}
    counts = dict(months_without_attributes=0, months_with_attributes=0)
    for j, u in enumerate(units):
        m_n = len(u.C)
        hold, own = base_forecasts(u)
        pred = dict(hold=hold, own=own, k0=np.full(m_n, np.nan), k0c=np.full(m_n, np.nan), k1=np.full(m_n, np.nan),
                    k2=np.full(m_n, np.nan))
        for i in range(m_n):
            g = int(u.t[i] - grid[0])
            p = u.rated(int(u.year[i]))
            if not p:
                continue
            k0 = median_body(A[:, g], B[:, g], skip=j)
            if k0 is not None:
                pred["k0"][i] = k0[0] * u.x[i] + k0[1] * p * u.h[i]
            have = np.isfinite(A[:, g]) & np.isfinite(B[:, g])
            complete = have & np.isfinite(logp[:, g]) & np.isfinite(logd[:, g]) & np.isfinite(first) & np.isfinite(flag[:, g])
            complete[j] = False
            mine = np.array([logp[j, g], logd[j, g], first[j], np.log10(u.D[i] / (p * u.h[i]) + 1e-4)])
            if not (np.isfinite(mine).all() and np.isfinite(flag[j, g])):
                counts["months_without_attributes"] += 1
                continue
            counts["months_with_attributes"] += 1
            if complete.sum() >= MIN_OTHERS:
                pred["k0c"][i] = (np.median(A[complete, g]) * u.x[i] + np.median(B[complete, g]) * p * u.h[i])
            same = complete & (flag[:, g] == flag[j, g])
            feats = np.column_stack([logp[:, g], logd[:, g], first, util[:, g]])
            sd = np.nanstd(feats[complete], axis=0) if complete.any() else np.ones(4)
            sd = np.where(sd > 0, sd, 1.0)
            near = nearest(mine[:3], feats[:, :3], same, sd[:3])
            if near is not None:
                pred["k1"][i] = np.median(A[near, g]) * u.x[i] + np.median(B[near, g]) * p * u.h[i]
            near = nearest(mine, feats, same & np.isfinite(util[:, g]), sd)
            if near is not None:
                pred["k2"][i] = np.median(A[near, g]) * u.x[i] + np.median(B[near, g]) * p * u.h[i]
        row, sums, err = score_row(u, pred, KIN_FORMS, KIN_PAIRS, MIN_PAST["plant"])
        per_unit.append((row, sums))
        rows.append(row)
        idx = np.arange(m_n)
        for lo_b, hi_b in BINS:
            m = (idx >= lo_b) & (idx <= hi_b) & np.isfinite(pred["own"]) & np.isfinite(pred["k0"]) \
                & np.isfinite(pred["k2"]) & np.isfinite(pred["hold"])
            if m.any():
                c = curve[(lo_b, hi_b)]
                c["taken"] += float(u.C[m].sum())
                c["months"] += int(m.sum())
                c["series"] += 1
                for k in ("own", "k0", "k2", "hold"):
                    c[k] += float(err[k][m].sum())
    out = summarise(per_unit, KIN_FORMS, KIN_PAIRS, rng)
    out.update(series=n, counts=counts, curve=[])
    for (lo_b, hi_b), c in curve.items():
        if c["taken"] > 0:
            entry = dict(past_months=f"{lo_b}-{hi_b}" if hi_b < 10 ** 6 else f"{lo_b}+", series=int(c["series"]),
                         months=int(c["months"]))
            entry.update({f"{k}_percent": 100.0 * c[k] / c["taken"] for k in ("own", "k0", "k2", "hold")})
            out["curve"].append(entry)
    return out, rows


def write_csv(path, rows):
    keys = sorted({k for r in rows for k in r})
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    project = Path(sys.argv[1])
    out = project / "outputs/field_validation/e18"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    con = connect(project)
    months, cap, flags, fleet = plant_months(con), capacities(con), regulation(con), Fleet(con)

    def rated(key):
        def at(year):
            c = as_of(cap.get(key), year)
            return c[0] if c and c[0] > 0 else None
        return at

    family = families(con, months)
    keys = [k for k, rec in sorted(months.items()) if family[k] is not None and len(rec["C"]) > CURVE_FROM]
    units = [Unit(f"{k[0]}:{k[1]}", family[k], "plant", months[k], rated(k)) for k in keys]
    steps = {f"{k[0]}:{k[1]}": step_years(cap[k]) for k in keys if k in cap}
    homes = []
    for path in sorted((project / "data/external/act_nextgen").rglob("*-id_*.csv")):
        rec = home_months(path)
        if rec is not None and len(rec["C"]) > CURVE_FROM:
            homes.append(Unit(path.stem.split("id_")[-1], HOME, "home", rec, lambda year, p=rec["P"]: p))
    result = dict(protocol="analysis/WORLD_SPEC.md section 23", seed=SEED, draws=DRAWS,
                  counts=dict(plant_series=len(units), act_series=len(homes),
                              plant_series_with_change=sum(bool(v) for v in steps.values())))
    result["forgetting"], rows_f = forgetting(units + homes, steps, rng)
    lithium = [(u, k) for u, k in zip(units, keys) if u.family == LITHIUM]
    result["fleet_models"], rows_k = fleet_models([u for u, _ in lithium], [k for _, k in lithium], cap, flags, fleet, rng)
    write_csv(out / "series_forgetting.csv", rows_f)
    write_csv(out / "series_fleet_models.csv", rows_k)
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
