"""E21: conditional port forecasts on reported monthly data. WORLD_SPEC section 26.

Run on CREATE once after locking. No existing score is replaced.
Usage: python e21_clean.py PROJECT_ROOT
"""
import calendar
import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import NamedTuple
from zoneinfo import ZoneInfo

import numpy as np

from e13_core import connect
from e17_body import body
from e18_extend import capacities

SEED, DRAWS = 20261221, 2000
NEED = {"li": 12, "ps": 12, "act": 6}
WINDOWS = (1, 2, 3, 6, 12)
WEIGHTS = np.arange(21) / 20
RULES = ("own", "ratio", "kin", "median", "swap", "shrink", "global", "attributes")


class Month(NamedTuple):
    t: int
    c: float
    d: float
    x: float
    h: float
    meta: tuple  # power, log-duration, vintage, regulation, ac, dc, co-location, arbitrage


def latest(by_year, cutoff):
    year = max((y for y in by_year if y <= cutoff), default=None)
    return by_year[year] if year is not None else None


def read_eia(con):
    freq = {(p, int(t[:4])): code for p, t, code in con.execute(
        "SELECT plant_id_eia, report_date, reporting_frequency_code FROM core_eia860__scd_plants")}
    tech, flags = defaultdict(lambda: defaultdict(set)), defaultdict(lambda: defaultdict(list))
    for p, t, a, b, fr, ac, dc, tight, co, arb in con.execute(
            "SELECT plant_id_eia, report_date, storage_technology_code_1, storage_technology_code_2, "
            "served_frequency_regulation, is_ac_coupled, is_dc_coupled, is_dc_coupled_tightly, "
            "served_co_located_renewable_firming, served_arbitrage FROM core_eia860__scd_generators_energy_storage"):
        y = int(t[:4])
        tech[p][y].update(c for c in (a, b) if c)
        flags[p][y].append((fr, ac, dc or tight, co, arb))
    months = defaultdict(lambda: [0., 0., True])
    for p, pm, t, d, net, maturity in con.execute(
            "SELECT plant_id_eia, prime_mover_code, report_date, gross_generation_mwh, net_generation_mwh, "
            "data_maturity FROM core_eia923__monthly_energy_storage WHERE prime_mover_code IN ('BA','PS')"):
        if d is None or net is None:
            continue
        v = months[p, pm, int(t[:4]), int(t[5:7])]
        v[0] += d - net
        v[1] += d
        v[2] &= maturity == "final"
    return freq, tech, flags, capacities(con), months


def select(data, codes=("M", "AM"), lag=0):
    freq, tech, flags, cap, months = data
    series = {f: defaultdict(list) for f in ("li", "ps")}
    counts = Counter()
    for (p, pm, y, m), (c, d, final) in sorted(months.items()):
        if not final or y > 2025 or min(c, d) < 0:
            continue
        report = freq.get((p, y))
        if report not in codes:
            counts["excluded_" + str(report)] += 1
            continue
        cutoff = y - lag
        if pm == "BA" and latest(tech[p], cutoff) != {"LIB"}:
            counts["other_or_unknown_chemistry"] += 1
            continue
        family = "li" if pm == "BA" else "ps"
        history = cap.get((p, pm), {})
        size = latest(history, cutoff)
        # Retain eligible history even if a power is missing. Matching waits for a dated rating.
        power, energy = size or (0., 0.)
        duration = np.log(max(energy / power, .1)) if power > 0 and energy > 0 else 0.
        vintage = (min(history) - 2020) / 5 if size else 0.
        bits = latest(flags[p], cutoff) if pm == "BA" else None
        uses = tuple(float(any(values)) for values in zip(*bits)) if bits else (0.,) * 5
        meta = (power, duration, vintage, *uses)
        series[family][str(p)].append(Month(y * 12 + m - 1, c, d, d, 24 * calendar.monthrange(y, m)[1], meta))
        counts[family + "_" + report] += 1
    return series, dict(counts)


def omit_flat_years(series):
    """Retrospective sensitivity only. This flag uses all observations of the year."""
    omitted = Counter()
    for family, units in series.items():
        for key, rows in list(units.items()):
            ratios = defaultdict(list)
            for m in rows:
                if m.c > 0 and m.d > 0:
                    ratios[m.t // 12].append(m.d / m.c)
            flat = {y for y, values in ratios.items()
                    if len(values) >= 3 and np.ptp(values) < .001 * np.median(values)}
            units[key] = [m for m in rows if m.t // 12 not in flat]
            omitted[family + "_removed_months"] += len(rows) - len(units[key])
            if not units[key]:
                del units[key]
    return dict(omitted)


def annual_groups(data, path):
    # No new prediction on the 62 targets. Subgroup labels use only reports up to the original origin.
    freq, _, _, _, months = data
    codes = defaultdict(list)
    for (p, pm, y, m), (c, d, final) in months.items():
        if pm == "BA" and min(c, d) >= 0:
            codes[p].append((y, freq.get((p, y))))
    groups = defaultdict(list)
    with path.open(encoding="utf-8") as source:
        for row in csv.DictReader(source):
            past = [k for y, k in codes[int(row["plant"])] if y <= int(row["y2"])]
            assert len(past) == int(row["months_used"])
            kind = ("monthly" if set(past) <= {"M", "AM"} else "annual" if set(past) == {"A"} else "mixed_or_unknown")
            groups[kind].append([float(row["err_" + key]) for key in ("own", "hold", "hind")])
    assert sum(map(len, groups.values())) == 62
    out = {}
    for key, values in groups.items():
        a = np.array(values)
        out[key] = dict(n=len(a), own=a[:, 0].mean(), hold=a[:, 1].mean(), hindsight=a[:, 2].mean(),
                        own_wins=int((a[:, 0] < a[:, 1]).sum()))
    return out


def act_months(path):
    """The ACT eligibility rules of E17. Establish meter polarity on a prefix for later use only."""
    names = ("original index", "load power (kW)", "solar power (kW)", "battery power (kW)", "battery SoC (kWh)")
    with path.open(encoding="utf-8-sig") as src:
        header = next(csv.reader(src))
        data = np.genfromtxt(src, delimiter=",", usecols=[header.index(c) for c in names], ndmin=2)
    t, load, _, batt, soc = data.T
    dt = np.diff(t)
    ok = (dt > 0) & (dt <= 450) & np.isfinite(data[:-1]).all(axis=1) & np.isfinite(data[1:]).all(axis=1)
    power, ds = (batt[1:] + batt[:-1]) / 2, np.diff(soc)
    valid = ok & (np.abs(power) > .05)
    tz = ZoneInfo("Australia/Sydney")
    start = datetime.fromtimestamp(float(np.nanmin(t)), tz)
    y, m = start.year, start.month
    rows, sign = [], None
    end = np.nanmax(t)
    while True:
        left = datetime(y, m, 1, tzinfo=tz).timestamp()
        if left >= end:
            break
        idx = y * 12 + m - 1
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
        right = datetime(y, m, 1, tzinfo=tz).timestamp()
        take = ok & (t[:-1] >= left) & (t[1:] <= right)
        if dt[take].sum() < .8 * (right - left):
            continue
        if ((load[:-1][take] + load[1:][take]) * dt[take]).sum() <= 0:
            continue
        if sign is None:
            seen = valid & (t[1:] <= right)
            if seen.sum() < 30:
                continue
            corr = np.corrcoef(power[seen], ds[seen] * 3600 / dt[seen])[0, 1]
            if not np.isfinite(corr) or abs(corr) < .2:
                continue
            sign = 1. if corr > 0 else -1.
        # The first accepted month is history only. P is updated at the END of the month.
        def integral(s):
            a = np.maximum(s * batt, 0)
            return float(((a[1:][take] + a[:-1][take]) * dt[take]).sum() / 7200)
        c, d = integral(sign), integral(-sign)
        p = float(np.quantile(np.abs(batt[(t < right) & np.isfinite(batt)]), .995))
        rows.append(Month(idx, c, d, d + ds[take].sum(), dt[take].sum() / 3600, (p,) + (0.,) * 7))
    return rows


def ratio(history):
    c = sum(m.c for m in history)
    rho = sum(m.x for m in history) / c if c > 0 else 1.
    return 1. / min(1.05, max(.2, rho))


def fit(history):
    if len(history) < 3:
        return None
    x, h, c = (np.asarray([getattr(m, k) for m in history]) for k in ("x", "h", "c"))
    if np.ptp(x / h) <= 1.e-12:
        return None
    return body(x, h, c)


def descriptor(meta):
    return (np.log(meta[0]) / 2, *meta[1:])


class Donors:
    """Another site's fitted coefficient pair is scaled by its own power before transport."""
    def __init__(self, latest_fits):
        self.names = sorted(latest_fits)
        self.coefs = np.array([latest_fits[k][0] for k in self.names])
        self.attrs = np.array([latest_fits[k][1] for k in self.names])

    def predict(self, key, meta, x, h):
        if len(self.names) < 3:
            return None
        d2 = np.sum((self.attrs - descriptor(meta)) ** 2, axis=1)
        idx = np.argsort(d2, kind="stable")
        if key in self.names:
            idx = idx[idx != self.names.index(key)]
        if len(idx) < 3:
            return None
        z = (x, meta[0] * h)
        k = float(np.median(self.coefs[idx[:20]], axis=0) @ z)
        median = float(np.median(self.coefs[idx], axis=0) @ z)
        swap = float(self.coefs[idx[0]] @ z)
        return k, median, swap, min(len(idx), 20)

    def cross(self, x, ph):
        return float(np.median(self.coefs, axis=0) @ (x, ph)) if len(self.names) >= 3 else None


class Ridge:
    """Expanding weighted ridge on normalized prediction errors, with no same-month labels."""
    def __init__(self):
        self.n = 0

    def update(self, batch):
        if not batch:
            return
        z, y, weight = map(np.asarray, zip(*batch))
        if not self.n:
            self.xx = np.zeros((z.shape[1], z.shape[1]))
            self.xy = np.zeros(z.shape[1])
        self.n += len(z)
        self.xx += (z.T * weight) @ z
        self.xy += (z.T * weight) @ y

    def coef(self):
        if self.n < 30:
            return None
        # Equivalent to standardizing the nonconstant features, with an unpenalized intercept.
        penalty = np.maximum(self.xx.diagonal() - self.xx[0] ** 2 / self.xx[0, 0], 1.e-8 * self.xx[0, 0])
        penalty[0] = 0.
        return np.linalg.solve(self.xx + .01 * np.diag(penalty), self.xy)


def segment(n):
    return "0" if n == 0 else "1" if n == 1 else "2" if n == 2 else "3-5" if n < 6 else "6-11" if n < 12 else "12+"


class Learner:
    def __init__(self):
        self.err = defaultdict(lambda: np.zeros(len(WEIGHTS)))
        self.num = Counter()
        self.models = [Ridge(), Ridge()]

    def begin_month(self):
        self.coefficients = [model.coef() for model in self.models]
        self.pending = [[], []]
        self.shrink = []

    def predict(self, month, meta, n, active, kin, own, hold, usage):
        m, ph = month, meta[0] * month.h
        group = segment(n)
        w = WEIGHTS[int(np.argmin(self.err[group]))] if self.num[group] >= 30 else n / (n + 2.)
        mix = w * own + (1 - w) * kin
        self.shrink.append((group, np.abs(WEIGHTS * own + (1 - WEIGHTS) * kin - m.c)))
        phase = 2 * np.pi * (m.t % 12) / 12
        u = m.x / ph
        f = [1., np.cos(phase), np.sin(phase), *descriptor(meta)]
        cov = [*f, *(u * np.asarray(f)), u * u, kin / ph]
        extras = [own / ph, hold / ph, usage, active / n, min(n, 12) / 12, (own - kin) / ph]
        features = [cov, [*cov, *extras, *(u * np.array(extras))]]
        forecasts = []
        for i, (z, base) in enumerate(zip(features, (kin, own))):
            coef = self.coefficients[i]
            estimate = base if coef is None else base + ph * (coef @ z)
            forecasts.append(max(0., estimate))
            self.pending[i].append((z, (m.c - base) / ph, ph))
        return mix, *forecasts, self.coefficients[-1] is not None

    def end_month(self):
        for key, errors in self.shrink:
            self.err[key] += errors
            self.num[key] += 1
        for model, batch in zip(self.models, self.pending):
            model.update(batch)


def forecast(series):
    """Reveal an entire calendar month only after the last prediction for that month."""
    timeline = defaultdict(list)
    for family, units in series.items():
        for key, months in sorted(units.items()):
            assert all(a.t < b.t for a, b in zip(months, months[1:]))
            for n, m in enumerate(months):
                timeline[m.t].append((family, key, n, m))
    learners = {family: Learner() for family in series}
    records, live = {f: [] for f in series}, {f: {} for f in series}
    coverage = {f: Counter() for f in series}
    for t, batch in sorted(timeline.items()):
        donors = {family: Donors(units) for family, units in live.items()}
        for model in learners.values():
            model.begin_month()
        for family, key, n, m in batch:
            stats = coverage[family]
            stats["months"] += 1
            all_history = series[family][key][:n]
            history = all_history[-12:]
            meta = m.meta if family != "act" else history[-1].meta if n else None
            if not meta or meta[0] <= 0:
                stats["no_power"] += 1
                continue
            pred = donors[family].predict(key, meta, m.x, m.h)
            if pred is None:
                stats["few_donors"] += 1
                continue
            k, med, swap, count = pred
            other = "ps" if family == "li" else "li"
            cross = donors[other].cross(m.x, m.h * meta[0]) if other in donors else None
            active = [past for past in all_history if past.c > 0 and past.d > 0]
            a = len(active)
            r = dict(key=key, t=t, n=n, active=a, c=m.c, d=m.d, x=m.x, kin=k, median=med, swap=swap,
                     other=cross, donors=count)
            if n:
                hold = ratio(history) * m.x
                params = fit(history)
                own = params[0] * m.x + params[1] * m.h if params is not None else hold
                usage = sum(z.x for z in history) / (meta[0] * sum(z.h for z in history))
                mix, attrs, joint, trained = learners[family].predict(m, meta, n, a, k, own, hold, usage)
                r.update(ratio=hold, own=own, shrink=mix, attributes=attrs, trained=trained,
                         fallback=params is None, **{"global": joint})
                for prefix, hist in (("r", history), ("a", active)):
                    for length in WINDOWS:
                        if len(hist) >= length:
                            r[prefix + str(length)] = ratio(hist[-length:]) * m.x
            records[family].append(r)
        for model in learners.values():
            model.end_month()
        for family, key, n, m in batch:
            if n + 1 < NEED[family]:
                continue
            window = series[family][key][max(0, n - 11):n + 1]
            pars = fit(window)
            if pars is None or m.meta[0] <= 0:
                live[family].pop(key, None)
            else:
                live[family][key] = ((pars[0], pars[1] / m.meta[0]), descriptor(m.meta))
    return records, coverage


def quantiles(x):
    if len(x) == 0:
        return {}
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    return dict(q25=q1, median=med, q75=q3, mean=np.mean(x))


def series_summary(units):
    """Descriptions including unscored series. No ratio where the denominator is zero."""
    ratios, details, monthly, times = [], [], [], []
    for key, rows in units.items():
        if not rows:
            continue
        times.extend(r.t for r in rows)
        c, d, x, h = (np.array([getattr(r, attr) for r in rows]) for attr in ("c", "d", "x", "h"))
        if c.sum() > 0:
            ratios.append(d.sum() / c.sum())
        if len(rows) >= 24:
            loss = c - x
            (a, b), *_ = np.linalg.lstsq(np.column_stack((c, h)), loss, rcond=None)
            details.append([a, b, b * h.sum(), loss.sum(), a < 0 or a > 1 or b < 0])
        # Equal weight per series, then per positive-intake month within series.
        rho = d[c > 0] / c[c > 0]
        if len(rho) >= 2:
            monthly.append([rho.mean(), rho.var()])
    out = dict(series=sum(bool(rows) for rows in units.values()), months=len(times), positive_intake=len(ratios),
               ratio=quantiles(ratios), beyond_one=sum(bool(v > 1.) for v in ratios))
    if times:
        out["period"] = [f"{t // 12:04d}-{t % 12 + 1:02d}" for t in (min(times), max(times))]
    if details:
        a, b, idle, loss, invalid = np.asarray(details).T
        out["fit24"] = dict(n=len(a), conversion=quantiles(a), time=quantiles(b),
                            invalid=int(invalid.sum()), time_share=idle.sum() / loss.sum() if loss.sum() > 0 else None)
    if monthly:
        means, variances = np.asarray(monthly).T
        out["components"] = dict(n=len(means), mean=means.mean(), between=means.var(), within=variances.mean())
    return out


def pooled_components(tab):
    """Two US families, equal series weights, then equal positive-intake months per series."""
    if any("components" not in tab[f]["description"] for f in ("li", "ps")):
        return {}
    components = [tab[f]["description"]["components"] for f in ("li", "ps")]
    n, mu, between, within = (np.array([row[k] for row in components]) for k in ("n", "mean", "between", "within"))
    v = np.array([np.average((mu - np.average(mu, weights=n)) ** 2, weights=n),
                  np.average(between, weights=n), np.average(within, weights=n)])
    return dict(series=int(n.sum()), family=v[0], site=v[1], month=v[2],
                shares=(v / v.sum()).tolist() if v.sum() else None)


def interval(x):
    x = x[np.isfinite(x)]
    return np.percentile(x, [2.5, 97.5]).tolist() if len(x) else None


def summarize(rows, names, rng, reference="own"):
    """Paired, same site-months. Cluster bootstrap recomputes ratios of sums for every draw."""
    result = dict(months=len(rows))
    if not rows:
        return result
    keys, idx = np.unique([r["key"] for r in rows], return_inverse=True)
    idx = idx.reshape(-1)
    c = np.array([r["c"] for r in rows])
    total = np.bincount(idx, weights=c)
    pos = total > 0
    result.update(series=len(keys), positive=int(pos.sum()), intake=c.sum(),
                  port_loss=sum(r["c"] - r["x"] for r in rows),
                  fallback=sum(bool(r.get("fallback")) for r in rows),
                  trained=sum(bool(r.get("trained")) for r in rows),
                  fewer_than_20=sum(r["donors"] < 20 for r in rows))
    if not pos.any():
        return result
    preds = np.array([[r[k] for k in names] for r in rows], dtype=float)
    assert np.isfinite(preds).all()
    errors = np.abs(preds - c[:, None])
    e = np.column_stack([np.bincount(idx, weights=col) for col in errors.T])
    pooled = 100 * e.sum(axis=0) / c.sum()
    by_series = 100 * e[pos] / total[pos, None]
    w = rng.multinomial(len(keys), np.full(len(keys), 1 / len(keys)), size=DRAWS).astype(float)
    den = w @ total
    boot = 100 * (w[den > 0] @ e) / den[den > 0, None]
    wp = w[:, pos]
    wp = wp[wp.sum(axis=1) > 0]
    mean_boot = (wp @ by_series) / wp.sum(axis=1)[:, None]
    result["rules"] = {}
    base = names.index(reference)
    result["reference"] = reference
    for j, name in enumerate(names):
        err = dict(pooled=pooled[j], ci=interval(boot[:, j]), **quantiles(by_series[:, j]))
        if result["port_loss"] > 0:
            err["percent_of_loss"] = 100 * e[:, j].sum() / result["port_loss"]
        if j != base:
            diff = by_series[:, j] - by_series[:, base]
            err.update(delta=pooled[j] - pooled[base], delta_ci=interval(boot[:, j] - boot[:, base]),
                       mean_delta=diff.mean(), median_delta=np.median(diff),
                       mean_delta_ci=interval(mean_boot[:, j] - mean_boot[:, base]),
                       wins=int((diff < 0).sum()), losses=int((diff > 0).sum()), ties=int((diff == 0).sum()))
        result["rules"][name] = err
    return result


def report(family, units, rows, coverage, rng):
    need = NEED[family]
    observed = [r for r in rows if r["n"] > 0]
    mature = [r for r in observed if r["n"] >= need]
    out = dict(coverage=dict(coverage), description=series_summary(units), late_from=need,
               first=summarize([r for r in rows if r["n"] == 0], ("kin", "median", "swap"), rng, "kin"),
               early=summarize([r for r in observed if r["n"] <= 2], RULES, rng),
               late=summarize(mature, RULES, rng),
               late_cross=summarize([r for r in mature if r["other"] is not None], RULES + ("other",), rng),
               late_fit=summarize([r for r in mature if not r["fallback"]], RULES, rng),
               late_trained=summarize([r for r in mature if r["trained"]], RULES, rng))
    for age in ("n", "active"):
        groups = defaultdict(list)
        for r in observed:
            groups[segment(r[age])].append(r)
        out["by_" + age] = {label: summarize(group, RULES, rng) for label, group in sorted(groups.items())}
    for prefix, label in (("r", "fixed"), ("a", "fixed_active")):
        names = tuple(prefix + str(k) for k in WINDOWS if k <= need)
        eligible = [r for r in mature if names[-1] in r]
        out[label] = summarize(eligible, ("kin", "median") + names, rng, "kin")
    if need == 12:
        # Retrospective sensitivity only: hold site composition constant across the first three years.
        complete = Counter(r["key"] for r in observed if r["n"] < 36)
        panel = [r for r in observed if r["n"] < 36 and complete[r["key"]] == 35]
        out["balanced36"] = {}
        for lo, hi in ((1, 2), (3, 5), (6, 11), (12, 23), (24, 35)):
            out["balanced36"][f"{lo}-{hi}"] = summarize([r for r in panel if lo <= r["n"] <= hi], RULES, rng)
    return out


def to_json(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(type(obj))


def main(project):
    out = project / "outputs/field_validation/e21"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "results.json").exists():
        raise SystemExit("Existing E21 score: refusing to run.")
    rng = np.random.default_rng(SEED)
    con = connect(project)
    con.execute("PRAGMA query_only=ON")
    data = read_eia(con)
    con.close()
    results = dict(protocol="WORLD_SPEC section 26", draws=DRAWS, seed=SEED, runs={},
                   annual=annual_groups(data, project / "outputs/field_validation/e17/targets_e17.csv"))
    for label, codes, lag in (("main", ("M", "AM"), 0), ("monthly", ("M",), 0),
                              ("lagged", ("M", "AM"), 1), ("nonflat", ("M", "AM"), 0)):
        units, counts = select(data, codes, lag)
        if label == "nonflat":
            counts.update(omit_flat_years(units))
        print(label, counts, flush=True)
        if label == "main":
            home_paths = sorted((project / "data/external/act_nextgen").rglob("*-id_*.csv"))
            assert len(home_paths) == 100, len(home_paths)
            units["act"] = {p.stem.split("id_")[-1]: act_months(p) for p in home_paths}
            assert len(units["act"]) == 100
        records, coverage = forecast(units)
        tab = {"counts": counts}
        for family, rows in records.items():
            tab[family] = report(family, units[family], rows, coverage[family], rng)
            if rows:
                with (out / f"{label}_{family}.csv").open("w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=sorted(set().union(*(row.keys() for row in rows))))
                    writer.writeheader()
                    writer.writerows(rows)
        tab["variance"] = pooled_components(tab)
        results["runs"][label] = tab
    payload = json.dumps(results, default=to_json, indent=2, allow_nan=False) + "\n"
    with (out / "results.json").open("x", encoding="utf-8") as f:
        f.write(payload)
    print("E21 complete", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

