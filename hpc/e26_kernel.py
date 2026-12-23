"""E26: where a starting estimate comes from, and what is left of it once an asset's own record is added.

WORLD_SPEC section 32. Run on CREATE once after locking. No existing score is replaced, and nothing is
written unless the forecasts E21 stored are first reproduced row by row.
Usage: python e26_kernel.py PROJECT_ROOT      or      python e26_kernel.py --self-test
"""
import calendar
import csv
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear

from e13_core import connect, sha256
from e21_clean import DRAWS, WEIGHTS, Donors, Month, descriptor, fit, latest, ratio, read_eia, segment, select
from e21_clean import forecast as forecast_e21
from e21_clean import summarize, to_json

SEED = 20261223
FAMILIES = ("li", "ps", "na", "ni", "fl", "mix", "fw", "ca")
SMALL = FAMILIES[2:]
BATTERY = {frozenset({"LIB"}): "li", frozenset({"NAB"}): "na", frozenset({"NIB"}): "ni", frozenset({"FLB"}): "fl"}
MOVER = {"PS": "ps", "FW": "fw", "CE": "ca"}
PUBLISHED = {"li": .82, "ps": .79}   # EIA, Today in Energy, 12 February 2021: fleet means of 2019
PUBLIC_FROM = 2021 * 12 + 2          # March 2021, the first whole month after that page
STARTS = ("pub", "other", "rest", "median", "kin")
TAGS = ("", "_fixed", "_learned", "_bayes")
NEED = 12
FLOOR_SPREAD, FLOOR_NOISE = np.array([.01, .001]), 1.e-4
REGISTERED = {"li": "3cec7b285fd4aa81fc324eebb3a3ba9f7a2d0c85ea44e93e2e256afa152ef2d8",
              "ps": "64e5864c3cfac6d67b5415deaa5db0e70d01328e6aa241897b8c8fb687c5f561"}
E21_COLUMNS = (("own", "own"), ("ratio", "ratio"), ("kin", "kin"), ("median", "median"), ("swap", "swap"),
               ("other", "other"), ("shrink", "kin_learned"))
BINS = ("1", "2", "3-5", "6-11", "12+")


# ---------------------------------------------------------------------------------------------- records

def read_extra(con):
    """Flywheel and compressed-air months, aggregated as read_eia aggregates the other two prime movers."""
    months = defaultdict(lambda: [0., 0., True])
    for p, pm, t, d, net, maturity in con.execute(
            "SELECT plant_id_eia, prime_mover_code, report_date, gross_generation_mwh, net_generation_mwh, "
            "data_maturity FROM core_eia923__monthly_energy_storage WHERE prime_mover_code IN ('FW','CE')"):
        if d is None or net is None:
            continue
        v = months[p, pm, int(t[:4]), int(t[5:7])]
        v[0] += d - net
        v[1] += d
        v[2] &= maturity == "final"
    return months


def family_of(pm, codes):
    if pm != "BA":
        return MOVER[pm]
    if not codes:
        return None
    return BATTERY.get(frozenset(codes)) or ("mix" if len(codes) > 1 else None)


def select_all(data, extra):
    """E21's selection (section 26.1), with six small families read by the same rules."""
    freq, tech, flags, cap, months = data
    series = {f: defaultdict(list) for f in FAMILIES}
    counts = Counter()
    for (p, pm, y, m), (c, d, final) in sorted({**months, **extra}.items()):
        if not final or y > 2025 or min(c, d) < 0:
            continue
        report = freq.get((p, y))
        if report not in ("M", "AM"):
            counts["excluded_" + str(report)] += 1
            continue
        family = family_of(pm, latest(tech[p], y) if pm == "BA" else None)
        if family is None:
            counts["chemistry_not_in_a_family"] += 1
            continue
        history = cap.get((p, pm), {})
        size = latest(history, y)
        power, energy = size or (0., 0.)
        duration = np.log(max(energy / power, .1)) if power > 0 and energy > 0 else 0.
        vintage = (min(history) - 2020) / 5 if size else 0.
        bits = latest(flags[p], y) if pm == "BA" else None
        uses = tuple(float(any(values)) for values in zip(*bits)) if bits else (0.,) * 5
        series[family][str(p)].append(
            Month(y * 12 + m - 1, c, d, d, 24 * calendar.monthrange(y, m)[1], (power, duration, vintage, *uses)))
        counts[family + "_" + report] += 1
    return {f: dict(units) for f, units in series.items()}, dict(counts)


# ---------------------------------------------------------------------------------------------- rules

def neighbours(donors, key, meta):
    """The sources Donors.predict draws on, in its order: nearest first, the asset itself left out."""
    d2 = np.sum((donors.attrs - descriptor(meta)) ** 2, axis=1)
    idx = np.argsort(d2, kind="stable")
    if key in donors.names:
        idx = idx[idx != donors.names.index(key)]
    return idx


def residual_scale(window, pars, power):
    """Root mean square of a source's own residuals, as a share of what its rated power could move."""
    x, h, c = (np.asarray([getattr(m, k) for m in window], dtype=float) for k in ("x", "h", "c"))
    return float(np.sqrt(np.mean(((c - pars[0] * x - pars[1] * h) / (power * h)) ** 2)))


def prior(coefs, noises):
    """Centre, spread and noise of a start, from the coefficient pairs and residual scales of its sources."""
    centre = np.median(coefs, axis=0)
    spread = np.maximum(1.4826 * np.median(np.abs(coefs - centre), axis=0), FLOOR_SPREAD)
    return centre, spread, max(float(np.median(noises)), FLOOR_NOISE)


def bayes(history, power, centre, spread, noise, x, h):
    """Section 32.3, rule 3: the asset's pair (alpha, beta/P) shrunk towards a start, bounded as its own fit is."""
    ph = power * np.asarray([m.h for m in history], dtype=float)
    u = np.asarray([m.x for m in history], dtype=float) / ph
    y = np.asarray([m.c for m in history], dtype=float) / ph
    wa, wb = noise / spread[0], noise / spread[1]
    a = np.vstack([np.column_stack([u, np.ones(len(u))]), [wa, 0.], [0., wb]])
    rhs = np.concatenate([y, [wa * centre[0], wb * centre[1]]])
    r = lsq_linear(a, rhs, bounds=([1., 0.], [5., np.inf]), method="bvls")
    return float(r.x[0] * x + r.x[1] * power * h)


class Mixer:
    """The weighting rule of E21 (section 26.2, shrink), kept apart for every family and start."""

    def __init__(self):
        self.err = defaultdict(lambda: np.zeros(len(WEIGHTS)))
        self.num = Counter()
        self.pending = []

    def mix(self, n, own, start, c):
        group = segment(n)
        w = WEIGHTS[int(np.argmin(self.err[group]))] if self.num[group] >= 30 else n / (n + 2.)
        self.pending.append((group, np.abs(WEIGHTS * own + (1 - WEIGHTS) * start - c)))
        return w * own + (1 - w) * start

    def end_month(self):
        for group, errors in self.pending:
            self.err[group] += errors
            self.num[group] += 1
        self.pending = []


def run(series):
    """Month by month, as E21's forecast: a calendar month is revealed after its last prediction."""
    timeline = defaultdict(list)
    for family in FAMILIES:
        for key, months in sorted(series.get(family, {}).items()):
            assert all(a.t < b.t for a, b in zip(months, months[1:]))
            for n, m in enumerate(months):
                timeline[m.t].append((family, key, n, m))
    live, noise = {f: {} for f in FAMILIES}, {f: {} for f in FAMILIES}
    ever = {f: set() for f in FAMILIES}
    mixers = defaultdict(Mixer)
    records = {f: [] for f in FAMILIES}
    coverage = {f: Counter() for f in FAMILIES}
    for t, batch in sorted(timeline.items()):
        donors = {f: Donors(units) for f, units in live.items()}
        sigma = {f: np.array([noise[f][k] for k in donors[f].names]) for f in FAMILIES}
        for family, key, n, m in batch:
            stats = coverage[family]
            stats["months"] += 1
            all_history = series[family][key][:n]
            history = all_history[-12:]
            meta = m.meta
            if meta[0] <= 0:
                stats["no_power"] += 1
                continue
            z = (m.x, meta[0] * m.h)
            own_kind = donors[family].predict(key, meta, m.x, m.h)
            if own_kind is None and family not in SMALL:
                stats["few_donors"] += 1
                continue
            starts, count, swap = {}, 0, None
            if own_kind is not None:
                k, med, swap, count = own_kind
                idx = neighbours(donors[family], key, meta)
                starts["kin"] = (k, donors[family].coefs[idx[:20]], sigma[family][idx[:20]])
                starts["median"] = (med, donors[family].coefs[idx], sigma[family][idx])
            other = "ps" if family == "li" else "li"
            cross = donors[other].cross(*z)
            if cross is not None:
                starts["other"] = (cross, donors[other].coefs, sigma[other])
            outside = [g for g in FAMILIES if g != family and donors[g].names]
            if sum(len(donors[g].names) for g in outside) >= 3:
                coefs = np.vstack([donors[g].coefs for g in outside])
                starts["rest"] = (float(np.median(coefs, axis=0) @ z), coefs,
                                  np.concatenate([sigma[g] for g in outside]))
            if family in PUBLISHED:
                starts["pub"] = (m.x / PUBLISHED[family], None, None)
            if family in SMALL and "other" not in starts:
                stats["no_start"] += 1
                continue
            active = sum(1 for past in all_history if past.c > 0 and past.d > 0)
            r = dict(family=family, key=key, t=t, n=n, active=active, c=m.c, d=m.d, x=m.x, donors=count)
            if swap is not None:
                r["swap"] = swap
            for name, (value, _, _) in starts.items():
                r[name] = value
            if n:
                hold = ratio(history) * m.x
                params = fit(history)
                own = params[0] * m.x + params[1] * m.h if params is not None else hold
                r.update(ratio=hold, own=own, fallback=params is None)
                w = n / (n + 2.)
                for name, (value, coefs, noises) in starts.items():
                    r[name + "_fixed"] = w * own + (1 - w) * value
                    if family not in SMALL:
                        r[name + "_learned"] = mixers[family, name].mix(n, own, value, m.c)
                    if coefs is not None:
                        r[name + "_bayes"] = bayes(history, meta[0], *prior(coefs, noises), m.x, m.h)
            records[family].append(r)
            stats["scored"] += 1
        for mixer in mixers.values():
            mixer.end_month()
        for family, key, n, m in batch:
            if n + 1 < NEED:
                continue
            window = series[family][key][max(0, n - 11):n + 1]
            pars = fit(window)
            if pars is None or m.meta[0] <= 0:
                live[family].pop(key, None)
                noise[family].pop(key, None)
            else:
                live[family][key] = ((pars[0], pars[1] / m.meta[0]), descriptor(m.meta))
                noise[family][key] = residual_scale(window, pars, m.meta[0])
                ever[family].add(key)
    for family in FAMILIES:
        coverage[family]["sources_ever"] = len(ever[family])
        coverage[family]["sources_at_end"] = len(live[family])
    return records, coverage


# ---------------------------------------------------------------------------------------------- reports

def have(rows, names):
    return [r for r in rows if all(k in r for k in names)]


def columns(starts, tags):
    return tuple(s + tag for s in starts for tag in tags if (s, tag) != ("pub", "_bayes"))


def pooled(rows, names):
    c = sum(r["c"] for r in rows)
    if c <= 0:
        return dict(months=len(rows))
    return dict(months=len(rows), series=len({r["key"] for r in rows}),
                **{k: 100 * sum(abs(r[k] - r["c"]) for r in rows) / c for k in names})


def table(rows, rng):
    """One group of li or ps site-months with an own record: every start, alone and with that record."""
    names = ("own", "ratio") + columns(STARTS, TAGS)
    part = have(rows, names)
    out = dict(all=summarize(part, names, rng))
    for tag in TAGS:
        out["cost" + (tag or "_alone")] = summarize(
            part, columns(("kin", "median", "rest", "other", "pub"), (tag,)), rng, "kin" + tag)
    for s in ("kin", "other"):
        out["rule_" + s] = summarize(part, (s + "_learned", s + "_bayes", s + "_fixed"), rng, s + "_learned")
    out["published"] = summarize(part, ("other", "pub"), rng, "other")
    return out


def report(rows, coverage, rng):
    """Parts A and C for lithium-ion plants; the same tables for pumped storage (part B)."""
    observed = [r for r in rows if r["n"] > 0]
    out = dict(coverage=dict(coverage), months=len(rows), series=len({r["key"] for r in rows}))
    first = ("kin", "median", "rest", "other", "pub", "swap")
    out["first"] = summarize(have([r for r in rows if r["n"] == 0], first), first, rng, "kin")
    groups = defaultdict(list)
    for r in observed:
        groups[segment(r["n"])].append(r)
    groups["1-2"] = [r for r in observed if r["n"] <= 2]
    out["by_n"] = {label: table(group, rng) for label, group in sorted(groups.items())}
    out["public"] = {label: table([r for r in group if r["t"] >= PUBLIC_FROM], rng)
                     for label, group in sorted(groups.items())}
    complete = Counter(r["key"] for r in observed if r["n"] < 36)
    panel = [r for r in observed if r["n"] < 36 and complete[r["key"]] == 35]
    out["panel_series"] = len({r["key"] for r in panel})
    out["panel"] = {f"{lo}-{hi}": table([r for r in panel if lo <= r["n"] <= hi], rng)
                    for lo, hi in ((1, 2), (3, 5), (6, 11), (12, 23), (24, 35))}
    names = ("own",) + columns(STARTS, TAGS)
    out["curve"] = {label: {str(n): pooled(have([r for r in part if r["n"] == n], names), names)
                            for n in range(1, 36)} for label, part in (("all", observed), ("panel", panel))}
    return out


def small_report(rows, coverage, rng):
    """Part B for one small family: counts and pooled errors, with and without a start of its own kind."""
    out = dict(coverage=dict(coverage), months=len(rows), series=len({r["key"] for r in rows}))
    with_kind = ("own", "median", "other", "rest", "other_fixed", "other_bayes", "median_fixed", "median_bayes")
    without_kind = ("own", "other", "rest", "other_fixed", "other_bayes")
    for label, low in (("late", NEED), ("any", 1)):
        part = [r for r in rows if r["n"] >= low]
        kind = have(part, with_kind)
        none = have([r for r in part if "median" not in r], without_kind)
        out[label] = dict(months=len(part), series=len({r["key"] for r in part}),
                          with_kind=summarize(kind, with_kind, rng),
                          kind_against_other=summarize(kind, ("median", "other"), rng, "median"),
                          without_kind=summarize(none, without_kind, rng))
    return out


def get(summary, rule, field="pooled"):
    try:
        return summary["rules"][rule][field]
    except (KeyError, TypeError):
        return None


def judge(tabs):
    """The five expectations of section 32.5, read literally from the summaries."""
    li, ps = tabs["li"], tabs["ps"]

    def bin_of(family, label):
        return family["by_n"].get(label, {})

    out = {}
    one = get(bin_of(li, "1").get("cost_learned"), "other_learned", "delta")
    mid = get(bin_of(li, "3-5").get("cost_learned"), "other_learned", "delta")
    out["1"] = dict(one_record=one, three_to_five=mid,
                    first_half=None if one is None else bool(one <= 1.1),
                    second_half=None if mid is None else bool(mid <= .3))
    late = {s: get(bin_of(li, "12+").get("all"), s + "_learned", "delta") for s in STARTS}
    out["2"] = dict(deltas=late, holds=None if None in late.values() else bool(max(map(abs, late.values())) <= .05))
    gap = get(bin_of(li, "1").get("published"), "pub", "delta")
    ci = get(bin_of(li, "1").get("published"), "pub", "delta_ci")
    out["3"] = dict(pub_less_other=gap, interval=ci, holds=None if not ci else bool(ci[0] <= 0 <= ci[1]))
    families = {}
    for f in SMALL:
        s = tabs[f]["late"]["kind_against_other"]
        if get(s, "other") is not None:
            families[f] = dict(months=s["months"], series=s["series"], kind=get(s, "median"), other=get(s, "other"),
                               other_not_higher=bool(get(s, "other") <= get(s, "median")))
    good = sum(v["other_not_higher"] for v in families.values())
    ps_late = get(bin_of(ps, "12+").get("all"), "other_learned", "delta")
    out["4"] = dict(families=families, families_with_kind=len(families), other_not_higher=good,
                    small_holds=None if not families else bool(2 * good >= len(families)),
                    pumped_delta=ps_late, pumped_holds=None if ps_late is None else bool(abs(ps_late) <= .05))
    rule = {b: get(bin_of(li, b).get("rule_kin"), "kin_bayes", "delta") for b in BINS}
    out["5"] = dict(bayes_less_learned=rule,
                    holds=None if None in rule.values() else bool(max(map(abs, rule.values())) < .1))
    return out


def reproduce(records, stored):
    """Check (3) of section 32.1: the columns E21 stored, recomputed row by row."""
    worst = 0.
    for family, old in stored.items():
        new = records[family]
        if len(old) != len(new):
            raise SystemExit(f"{family}: {len(new)} rows against E21's {len(old)}: nothing scored.")
        for a, b in zip(old, new):
            if (a["key"], int(a["t"]), int(a["n"])) != (b["key"], b["t"], b["n"]):
                raise SystemExit(f"{family}: the rows are not E21's rows: nothing scored.")
            for theirs, mine in E21_COLUMNS:
                if a[theirs] == "":
                    if mine in b:
                        raise SystemExit(f"{family}: {mine} where E21 has none: nothing scored.")
                    continue
                value = float(a[theirs])
                gap = abs(b.get(mine, np.inf) - value) / max(1., abs(value))
                if not gap <= 1.e-9:
                    raise SystemExit(f"{family} {a['key']} {a['t']}: {mine} differs from E21's {theirs}: nothing scored.")
                worst = max(worst, gap)
    return worst


def write_rows(path, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sorted(set().union(*(row.keys() for row in rows))))
        writer.writeheader()
        writer.writerows(rows)


def main(project):
    out = project / "outputs/field_validation/e26"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "results.json").exists():
        raise SystemExit("Existing E26 result: refusing to run.")
    stored = {}
    for family, digest in REGISTERED.items():
        path = project / f"outputs/field_validation/e21/main_{family}.csv"
        if sha256(path) != digest:
            raise SystemExit(f"main_{family}.csv is not the registered file: nothing scored.")
        with path.open(encoding="utf-8", newline="") as f:
            stored[family] = list(csv.DictReader(f))
    con = connect(project)
    con.execute("PRAGMA query_only=ON")
    data = read_eia(con)
    extra = read_extra(con)
    con.close()
    series, counts = select_all(data, extra)
    reference, _ = select(data)
    for family in ("li", "ps"):
        if series[family] != dict(reference[family]):
            raise SystemExit(f"The {family} series are not those of E21's selection: nothing scored.")
    print(counts, flush=True)
    records, coverage = run(series)
    worst = reproduce(records, stored)
    print("E21 reproduced; largest relative difference", worst, flush=True)
    rng = np.random.default_rng(SEED)
    tabs = {f: report(records[f], coverage[f], rng) for f in ("li", "ps")}
    tabs.update({f: small_report(records[f], coverage[f], rng) for f in SMALL})
    results = dict(protocol="WORLD_SPEC section 32", seed=SEED, draws=DRAWS, published=PUBLISHED,
                   public_from=f"{PUBLIC_FROM // 12:04d}-{PUBLIC_FROM % 12 + 1:02d}", counts=counts,
                   checks=dict(registered=REGISTERED, series_equal=True, largest_relative_difference=worst),
                   families=tabs, expectations=judge(tabs))
    payload = json.dumps(results, default=to_json, indent=1, allow_nan=False) + "\n"
    write_rows(out / "kernel_li.csv", records["li"])
    write_rows(out / "kernel_ps.csv", records["ps"])
    write_rows(out / "kernel_small.csv", [r for f in SMALL for r in records[f]] or [dict(family="none")])
    with (out / "results.json").open("x", encoding="utf-8") as f:
        f.write(payload)
    print("E26 complete", flush=True)


# ---------------------------------------------------------------------------------------------- synthetic checks

def synthetic(n=30, noise=0., spread=.003, seed=1):
    """Made-up series. The last eight lithium-ion units start late, so that short records are scored."""
    rng = np.random.default_rng(seed)
    units = {f: {} for f in FAMILIES}
    for f, count, a0 in (("li", 32, 1.1), ("ps", 8, 1.3), ("na", 5, 1.6), ("fw", 2, 1.5)):
        for j in range(count):
            rows = units[f][str(j)] = []
            power = 2. + j
            for t in range(14 if f == "li" and j >= 24 else 0, n):
                d = 20 + (j + t) % 13 + .37 * ((3 * j + 5 * t) % 7)
                c = (a0 + spread * j) * d + .002 * power * 720 + noise * rng.normal()
                rows.append(Month(t, max(c, 0.), d, d, 720, (power, 1., 0., float(j % 2), 0., 0., 0., 0.)))
    return units


def error(rows, name):
    return sum(abs(r[name] - r["c"]) for r in rows)


def test_matches_e21():
    units = synthetic()
    old, _ = forecast_e21({f: units[f] for f in ("li", "ps")})
    new, coverage = run(units)
    for f in ("li", "ps"):
        assert len(old[f]) == len(new[f]) > 0
        for a, b in zip(old[f], new[f]):
            assert (a["key"], a["t"], a["n"]) == (b["key"], b["t"], b["n"])
            for theirs, mine in E21_COLUMNS:
                if a.get(theirs) is None:
                    assert mine not in b
                else:
                    assert a[theirs] == b[mine], (f, theirs, a[theirs], b[mine])
    assert {r["n"] for r in new["li"]} >= {0, 1, 2, 3, 12}
    assert new["na"] and all("kin_learned" not in r and "pub" not in r for r in new["na"])
    assert all("median" not in r for r in new["fw"]) and coverage["fw"]["scored"] > 0
    # Stored as text and read back, the same rows pass the check of section 32.1; a changed value stops it.
    def text(v):
        return "" if v is None else repr(float(v)) if isinstance(v, (float, np.floating)) else str(v)

    stored = {f: [{k: text(r.get(k)) for k in ("key", "t", "n", *(theirs for theirs, _ in E21_COLUMNS))}
                  for r in old[f]] for f in ("li", "ps")}
    assert reproduce(new, stored) == 0.
    row = next(r for r in stored["li"] if r["shrink"])
    row["shrink"] = repr(float(row["shrink"]) * (1 + 1.e-6))
    try:
        reproduce(new, stored)
    except SystemExit:
        pass
    else:
        raise AssertionError("a changed value went through")


def test_bayes():
    units = synthetic()
    history, m = units["li"]["3"][:6], units["li"]["3"][6]
    power, centre = m.meta[0], np.array([1.9, .02])
    pars = fit(history)
    wide = bayes(history, power, centre, np.array([1.e6, 1.e6]), 1., m.x, m.h)
    assert abs(wide - (pars[0] * m.x + pars[1] * m.h)) < 1.e-6 * m.c
    narrow = bayes(history, power, centre, np.array([1.e-9, 1.e-9]), 1., m.x, m.h)
    assert abs(narrow - (centre[0] * m.x + centre[1] * power * m.h)) < 1.e-6 * m.c
    one = bayes(history[:1], power, centre, np.array([.1, .01]), .01, m.x, m.h)
    assert np.isfinite(one) and one > 0
    donors = Donors({str(i): ((1. + i / 10, .001 * i), (float(i),) + (0.,) * 7) for i in range(30)})
    meta = (float(np.exp(8.4)),) + (0.,) * 7
    idx = neighbours(donors, "4", meta)
    k, med, swap, count = donors.predict("4", meta, 10., 720.)
    z = (10., meta[0] * 720.)
    assert count == 20 and len(idx) == 29 and donors.names[idx[0]] != "4"
    assert k == float(np.median(donors.coefs[idx[:20]], axis=0) @ z)
    assert med == float(np.median(donors.coefs[idx], axis=0) @ z) and swap == float(donors.coefs[idx[0]] @ z)
    centre, spread, sig = prior(donors.coefs[idx[:20]], np.full(20, .5))
    assert k == float(centre @ z) and sig == .5 and (spread >= FLOOR_SPREAD).all()
    centre, spread, sig = prior(np.ones((5, 2)), np.zeros(5))
    assert (spread == FLOOR_SPREAD).all() and sig == FLOOR_NOISE


def test_planted():
    distinct, _ = run(synthetic(spread=.02))         # sites differ, months steady
    rows = [r for r in distinct["li"] if r["n"] >= 6]
    assert error(rows, "own") < 1.e-6 * error(rows, "kin")
    assert error(rows, "kin_bayes") < .5 * error(rows, "kin")
    alike, _ = run(synthetic(noise=3., spread=0.))   # sites alike, months erratic
    rows = [r for r in alike["li"] if 1 <= r["n"] <= 2]
    assert len(rows) == 16
    assert error(rows, "kin") < error(rows, "own")
    assert error(rows, "kin_bayes") < error(rows, "own")
    assert error(rows, "other") > error(rows, "kin")


def test_no_look_ahead():
    units = synthetic()
    before, _ = run(units)
    for f in FAMILIES:
        for rows in units[f].values():
            for i, m in enumerate(rows):
                if m.t >= 22:
                    rows[i] = m._replace(c=m.c * 3 + 5)
    after, _ = run(units)
    for f in FAMILIES:
        for a, b in zip(before[f], after[f]):
            if a["t"] <= 22:
                assert all(a[k] == b[k] for k in a if k != "c"), (f, a["key"], a["t"])
    assert any(a["kin"] != b["kin"] for a, b in zip(before["li"], after["li"]) if a["t"] > 23)
    short, _ = run(synthetic(20))
    for f in FAMILIES:
        assert short[f] == [r for r in before[f] if r["t"] < 20]


def test_select():
    con = sqlite3.connect(":memory:")
    con.executescript("""
        CREATE TABLE core_eia860__scd_plants (plant_id_eia, report_date, reporting_frequency_code);
        CREATE TABLE core_eia860__scd_generators_energy_storage (
        plant_id_eia, report_date, storage_technology_code_1, storage_technology_code_2, served_frequency_regulation,
        is_ac_coupled, is_dc_coupled, is_dc_coupled_tightly, served_co_located_renewable_firming, served_arbitrage);
        CREATE TABLE core_eia860__scd_generators (plant_id_eia, prime_mover_code, report_date, operational_status,
        capacity_mw, energy_storage_capacity_mwh);
        CREATE TABLE core_eia923__monthly_energy_storage (plant_id_eia, prime_mover_code, report_date,
        gross_generation_mwh, net_generation_mwh, data_maturity);
    """)
    plants = {1: ("BA", "LIB", None), 2: ("BA", "NAB", None), 3: ("FW", None, None), 4: ("BA", "LIB", "NIB"),
              5: ("BA", "PBB", None), 6: ("PS", None, None), 7: ("CE", None, None), 8: ("BA", "FLB", None)}
    for plant, (pm, first, second) in plants.items():
        for j, code in enumerate(["A", None, "M", "AM", "M"]):
            date = f"{2019 + j}-01-01"
            con.execute("INSERT INTO core_eia860__scd_plants VALUES (?,?,?)", (plant, date, code))
            con.execute("INSERT INTO core_eia860__scd_generators VALUES (?,?,?,'existing',?,10)",
                        (plant, pm, date, 2 + j))
            if pm == "BA":
                con.execute("INSERT INTO core_eia860__scd_generators_energy_storage VALUES (?,?,?,?,0,1,0,0,0,1)",
                            (plant, date, first if (plant, j) != (1, 4) else "FLB", second))
            con.execute("INSERT INTO core_eia923__monthly_energy_storage VALUES (?,?,?,10,-2,'final')",
                        (plant, pm, date))
    data, extra = read_eia(con), read_extra(con)
    series, counts = select_all(data, extra)
    reference, _ = select(data)
    assert series["li"] == dict(reference["li"]) and series["ps"] == dict(reference["ps"])
    assert {f: sorted(units) for f, units in series.items()} == dict(
        li=["1"], ps=["6"], na=["2"], ni=[], fl=["1", "8"], mix=["4"], fw=["3"], ca=["7"])
    assert [len(series[f][k]) for f, k in (("li", "1"), ("fl", "1"), ("na", "2"), ("fw", "3"))] == [2, 1, 3, 3]
    assert counts["chemistry_not_in_a_family"] == 3 and counts["excluded_A"] == 8
    assert series["fw"]["3"][0].c == 12. and series["fw"]["3"][0].meta[0] == 4.
    con.close()


def test_reports():
    records, coverage = run(synthetic(noise=1.))
    rng = np.random.default_rng(SEED)
    tabs = {f: report(records[f], coverage[f], rng) for f in ("li", "ps")}
    tabs.update({f: small_report(records[f], coverage[f], rng) for f in SMALL})
    late = tabs["li"]["by_n"]["12+"]
    assert late["all"]["months"] == sum(r["n"] >= 12 for r in records["li"])
    assert set(late["all"]["rules"]) == {"own", "ratio", *columns(STARTS, TAGS)}
    assert late["cost_bayes"]["reference"] == "kin_bayes" and "pub_bayes" not in late["cost_bayes"]["rules"]
    assert tabs["li"]["by_n"]["1"]["all"]["months"] == 8 and tabs["li"]["first"]["months"] == 8
    assert tabs["na"]["late"]["with_kind"]["months"] > 0 and tabs["fw"]["late"]["without_kind"]["months"] > 0
    assert tabs["fw"]["late"]["with_kind"]["months"] == 0
    verdict = judge(tabs)
    assert set(verdict) == set("12345") and verdict["4"]["families_with_kind"] == 1
    assert verdict["1"]["first_half"] is not None and verdict["5"]["holds"] is not None
    json.dumps(dict(families=tabs, expectations=verdict), default=to_json, allow_nan=False)


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        for test in (test_select, test_bayes, test_matches_e21, test_planted, test_no_look_ahead, test_reports):
            test()
            print(test.__name__, "OK", flush=True)
    elif len(sys.argv) == 2:
        main(Path(sys.argv[1]))
    else:
        raise SystemExit(__doc__)
