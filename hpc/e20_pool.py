"""E20: an asset's own record with its kind's added to it (analysis/WORLD_SPEC.md section 25).

Post hoc to E17 and E18. Those tests put the fleet's model in the place of an asset's own. This one
adds the fleet's model to the asset's own, which is what pooling means where robots are concerned:
    A   the asset's own model of its latest twelve months (holding in its first two months)
    K   the median model of the 20 most similar plants (lithium-ion plants) or of all others
    P1  w A + (1 - w) K with w = m / (m + k), m the months on record up to twelve, and k chosen each
        calendar month as the value that would have served the other series best until then
    P2  w A + (1 - w) K with w chosen for each asset from its own latest twelve scored months
    python e20_pool.py PROJECT_ROOT
Data, usable months, the body model, the holding forecast and the scoring are those of e17_body.py;
the fleet models are those of e18_extend.py, whose totals are recomputed first and must agree.
"""
import collections
import csv
import json
import sys
from pathlib import Path

import numpy as np

from e13_core import Fleet, connect
from e17_body import (CURVE_FROM, DRAWS, HOME, LITHIUM, MIN_OTHERS, MIN_PAST, PUMPED, SEED, Unit, body, families,
                      home_months, median_body, paired, plant_months, quartiles)
from e18_extend import as_of, base_forecasts, capacities, nearest, regulation

K_GRID = (0.25, 0.5, 1.0, 2.0, 3.0, 6.0, 12.0, 24.0, 48.0)
W_GRID = (1.0, 0.9, 0.75, 0.5, 0.25, 0.1, 0.0)
MEMORY, MIN_SELECT, MIN_OWN_SCORED, TOLERANCE = 12, 200, 3, 1e-9
BINS = ((0, 0), (1, 2), (3, 5), (6, 11), (12, 23), (24, 47), (48, 10 ** 6))
FOUR = ("own", "kin", "p1", "p2")
PAIRS = (("p1", "own"), ("p2", "own"), ("p1", "kin"), ("p2", "kin"), ("own", "kin"))


def label(lo, hi):
    return f"{lo}" if lo == hi else f"{lo}-{hi}" if hi < 10 ** 6 else f"{lo}+"


def own_forecasts(u):
    """Holding, the own model of the whole record, O12 as E18 has it, and A of section 25.2."""
    n = len(u.C)
    hold, own = base_forecasts(u)
    o12 = np.full(n, np.nan)
    for i in range(CURVE_FROM, n):
        lo = max(0, i - MEMORY)
        f = body(u.x[lo:i], u.h[lo:i], u.C[lo:i])
        if f is not None:
            o12[i] = f[0] * u.x[i] + f[1] * u.h[i]
    return dict(hold=hold, own_all=own, o12=o12, own=np.where(np.isfinite(o12), o12, hold))


def kin_forecasts(units, keys=None, cap=None, flags=None, fleet=None):
    """K0 for every unit; with the filings given, also K1 as e18_extend.fleet_models builds it."""
    grid = np.arange(min(u.t.min() for u in units), max(u.t.max() for u in units) + 1)
    years = grid // 12
    n, g_n = len(units), len(grid)
    A, B = np.full((n, g_n), np.nan), np.full((n, g_n), np.nan)
    for j, u in enumerate(units):
        A[j], B[j] = u.as_of(grid, years)
    similar = keys is not None
    if similar:
        logp, logd, util, flag = (np.full((n, g_n), np.nan) for _ in range(4))
        first = np.full(n, np.nan)
        for j, (u, key) in enumerate(zip(units, keys)):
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
    k0s, k1s = [], []
    for j, u in enumerate(units):
        m_n = len(u.C)
        k0, k1 = np.full(m_n, np.nan), np.full(m_n, np.nan)
        for i in range(m_n):
            g = int(u.t[i] - grid[0])
            p = u.rated(int(u.year[i]))
            if not p:
                continue
            m = median_body(A[:, g], B[:, g], skip=j)
            if m is not None:
                k0[i] = m[0] * u.x[i] + m[1] * p * u.h[i]
            if not similar:
                continue
            have = np.isfinite(A[:, g]) & np.isfinite(B[:, g])
            complete = have & np.isfinite(logp[:, g]) & np.isfinite(logd[:, g]) & np.isfinite(first) & np.isfinite(flag[:, g])
            complete[j] = False
            mine = np.array([logp[j, g], logd[j, g], first[j], np.log10(u.D[i] / (p * u.h[i]) + 1e-4)])
            if not (np.isfinite(mine).all() and np.isfinite(flag[j, g])):
                continue
            same = complete & (flag[:, g] == flag[j, g])
            feats = np.column_stack([logp[:, g], logd[:, g], first, util[:, g]])
            sd = np.nanstd(feats[complete], axis=0) if complete.any() else np.ones(4)
            sd = np.where(sd > 0, sd, 1.0)
            near = nearest(mine[:3], feats[:, :3], same, sd[:3])
            if near is not None:
                k1[i] = np.median(A[near, g]) * u.x[i] + np.median(B[near, g]) * p * u.h[i]
        k0s.append(k0)
        k1s.append(k1)
    return grid, k0s, k1s


def pooled(err, C, m):
    c = float(C[m].sum())
    return (float(err[m].sum()), c, int(m.sum()))


def percent(e, c):
    return 100.0 * e / c if c > 0 else None


def combine(units, grid, own, kin):
    """P1 and P2 of section 25.2, the k and the w they chose, and the fixed-k forecasts (an instrument)."""
    kg, wg = np.array(K_GRID), np.array(W_GRID)
    tot, cnt = np.zeros((len(kg), len(grid))), np.zeros(len(grid))
    parts = []
    for u, a, k in zip(units, own, kin):
        i = np.arange(len(u.C))
        m = np.minimum(i, MEMORY).astype(float)
        valid = (i >= 1) & np.isfinite(a) & np.isfinite(k)
        w = m[None, :] / (m[None, :] + kg[:, None])
        comb = w * a[None, :] + (1.0 - w) * k[None, :]
        err = np.where(valid[None, :], np.abs(comb - u.C[None, :]), 0.0)
        g = (u.t - grid[0]).astype(int)
        tot[:, g] += err
        cnt[g] += valid
        parts.append((valid, comb, err, g))
    before = np.concatenate([np.zeros((len(kg), 1)), np.cumsum(tot, axis=1)], axis=1)[:, :-1]
    n_before = np.concatenate([[0.0], np.cumsum(cnt)])[:-1]
    out = []
    for (u, a, k), (valid, comb, err, g) in zip(zip(units, own, kin), parts):
        n = len(u.C)
        mine = np.concatenate([np.zeros((len(kg), 1)), np.cumsum(err, axis=1)], axis=1)[:, :-1]
        n_mine = np.concatenate([[0.0], np.cumsum(valid)])[:-1]
        others, n_others = before[:, g] - mine, n_before[g] - n_mine
        pick = np.argmin(others, axis=0)
        p1, k_sel = np.full(n, np.nan), np.full(n, np.nan)
        ok = valid & (n_others >= MIN_SELECT)
        p1[ok] = comb[pick[ok], np.flatnonzero(ok)]
        k_sel[ok] = kg[pick[ok]]
        cw = wg[:, None] * a[None, :] + (1.0 - wg[:, None]) * k[None, :]
        ew = np.abs(cw - u.C[None, :])
        p2, w_sel = np.full(n, np.nan), np.full(n, np.nan)
        scored = np.flatnonzero(valid)
        for pos, i in enumerate(scored):
            past = scored[max(0, pos - MEMORY):pos]
            if len(past) >= MIN_OWN_SCORED:
                best = int(np.argmin(ew[:, past].sum(axis=1)))
                p2[i], w_sel[i] = cw[best, i], wg[best]
            else:
                p2[i] = p1[i]
        if n and np.isfinite(k[0]):
            p1[0] = p2[0] = k[0]
        out.append(dict(p1=p1, p2=p2, k_sel=k_sel, w_sel=w_sel, valid=valid, fixed=comb))
    family_k = [float(kg[np.argmin(before[:, g])]) for g in range(len(grid)) if n_before[g] >= MIN_SELECT]
    return out, family_k


def evaluate(units, fore, kin, grid, late_from, rng, name, kin_name):
    """Scores of section 25.3 for one family and one fleet model."""
    comb, family_k = combine(units, grid, [f["own"] for f in fore], kin)
    segments = dict(first=lambda i: i == 0, early=lambda i: (i >= 1) & (i < late_from), late=lambda i: i >= late_from,
                    months_1_2=lambda i: (i >= 1) & (i <= 2))
    names = ("own", "kin", "p1", "p2", "hold", "own_all", "o12")
    sums = {s: {k: [0.0, 0.0, 0, 0] for k in names} for s in segments}
    common = {s: {k: [0.0, 0.0, 0, 0] for k in FOUR} for s in segments}
    diffs = {s: {p: [] for p in PAIRS} for s in segments}
    pair_sums = {s: {p: [0.0, 0.0, 0.0, 0] for p in PAIRS} for s in segments}
    bins = {b: collections.defaultdict(float) for b in BINS}
    fixed = {b: collections.defaultdict(float) for b in BINS}
    util, per_unit, rows = [], [], []
    for u, f, k, c in zip(units, fore, kin, comb):
        i = np.arange(len(u.C))
        pred = dict(own=f["own"], kin=k, p1=c["p1"], p2=c["p2"], hold=f["hold"], own_all=f["own_all"], o12=f["o12"])
        err = {key: np.abs(v - u.C) for key, v in pred.items()}
        all4 = np.isfinite(pred["own"]) & np.isfinite(pred["kin"]) & np.isfinite(pred["p1"]) & np.isfinite(pred["p2"])
        row = dict(series=u.name, family=name, kin=kin_name, months=len(u.C))
        for s, test in segments.items():
            seg = test(i)
            for key in names:
                e, cc, mm = pooled(err[key], u.C, seg & np.isfinite(pred[key]))
                t = sums[s][key]
                t[0] += e
                t[1] += cc
                t[2] += mm
                t[3] += int(mm > 0)
                row[f"{s}_{key}"] = e / cc if cc > 0 else None
            for key in FOUR:
                e, cc, mm = pooled(err[key], u.C, seg & all4)
                t = common[s][key]
                t[0] += e
                t[1] += cc
                t[2] += mm
                t[3] += int(mm > 0)
            for a, b in PAIRS:
                m = seg & np.isfinite(pred[a]) & np.isfinite(pred[b])
                cc = float(u.C[m].sum())
                if cc > 0:
                    diffs[s][(a, b)].append(float((err[a][m].sum() - err[b][m].sum()) / cc))
                    t = pair_sums[s][(a, b)]
                    t[0] += float(err[a][m].sum())
                    t[1] += float(err[b][m].sum())
                    t[2] += cc
                    t[3] += int(m.sum())
        for lo, hi in BINS:
            inbin = (i >= lo) & (i <= hi)
            m = inbin & (np.isfinite(pred["kin"]) if lo == 0 else all4)
            if m.any():
                t = bins[(lo, hi)]
                t["taken"] += float(u.C[m].sum())
                t["months"] += int(m.sum())
                t["series"] += 1
                for key in (("kin",) if lo == 0 else FOUR):
                    t[key] += float(err[key][m].sum())
            m = inbin & c["valid"]
            if m.any():
                t = fixed[(lo, hi)]
                t["taken"] += float(u.C[m].sum())
                t["months"] += int(m.sum())
                t["own"] += float(err["own"][m].sum())
                t["kin"] += float(err["kin"][m].sum())
                for g, kk in enumerate(K_GRID):
                    t[kk] += float(np.abs(c["fixed"][g][m] - u.C[m]).sum())
        p = np.array([u.rated(int(y)) or np.nan for y in u.year], dtype=float)
        ok = np.isfinite(p)
        util.append(float(u.D[ok].sum() / (p[ok] * u.h[ok]).sum()) if ok.any() and (p[ok] * u.h[ok]).sum() > 0 else np.nan)
        late = segments["late"](i) & all4
        per_unit.append({key: pooled(err[key], u.C, late) for key in FOUR})
        rows.append(row)

    def table(store, keys):
        return {key: dict(pooled_percent=percent(t[0], t[1]), months=t[2], series=t[3]) for key, t in store.items()
                if key in keys}

    out = dict(series=len(units), fleet_model=kin_name, late_from=late_from, segments={}, pairs={}, bins=[], fixed_k=[])
    for s in segments:
        out["segments"][s] = dict(each_on_its_own_months=table(sums[s], names), on_common_months=table(common[s], FOUR))
        out["pairs"][s] = {}
        for a, b in PAIRS:
            d = paired(diffs[s][(a, b)], rng, 100.0)
            t = pair_sums[s][(a, b)]
            d.update(months=t[3], pooled_first_percent=percent(t[0], t[2]), pooled_second_percent=percent(t[1], t[2]))
            out["pairs"][s][f"{a}_minus_{b}"] = d
    for (lo, hi), t in bins.items():
        if t["taken"] > 0:
            entry = dict(past_months=label(lo, hi), series=int(t["series"]), months=int(t["months"]))
            entry.update({f"{key}_percent": 100.0 * t[key] / t["taken"] for key in (("kin",) if lo == 0 else FOUR)})
            out["bins"].append(entry)
    for (lo, hi), t in fixed.items():
        if t["taken"] > 0:
            entry = dict(past_months=label(lo, hi), months=int(t["months"]), own_percent=100.0 * t["own"] / t["taken"],
                         kin_percent=100.0 * t["kin"] / t["taken"])
            entry.update({f"k_{kk:g}_percent": 100.0 * t[kk] / t["taken"] for kk in K_GRID})
            out["fixed_k"].append(entry)
    # the two halves by utilisation, among the series with late months in which all four forecasts exist
    util = np.array(util)
    scored = np.array([s["own"][1] > 0 for s in per_unit]) & np.isfinite(util)
    out["halves"] = {}
    if scored.any():
        cut = float(np.median(util[scored]))
        out["halves"]["median_utilisation"] = cut
        for half, member in (("low", scored & (util < cut)), ("high", scored & (util >= cut))):
            idx = np.flatnonzero(member)
            h = dict(series=int(len(idx)))
            for key in FOUR:
                h[f"{key}_percent"] = percent(sum(per_unit[j][key][0] for j in idx), sum(per_unit[j][key][1] for j in idx))
            for a in ("p1", "p2"):
                d = [(per_unit[j][a][0] - per_unit[j]["own"][0]) / per_unit[j]["own"][1] for j in idx]
                h[f"{a}_minus_own"] = paired(d, rng, 100.0)
            out["halves"][half] = h
    k_all = np.concatenate([c["k_sel"][np.isfinite(c["k_sel"])] for c in comb]) if comb else np.array([])
    w_late = np.concatenate([c["w_sel"][(np.arange(len(c["w_sel"])) >= late_from) & np.isfinite(c["w_sel"])] for c in comb]) \
        if comb else np.array([])
    out["k_chosen"] = dict(by_calendar_month=quartiles(family_k), calendar_months=len(family_k),
                           over_scored_months={f"{kk:g}": int((k_all == kk).sum()) for kk in K_GRID})
    out["w_chosen_late"] = {f"{ww:g}": int((w_late == ww).sum()) for ww in W_GRID}
    return out, rows


def check(units, fore, k0, k1, e18):
    """The totals of E18 on its scoring months, recomputed; any that differs stops the run.

    E18 summed its totals over the series that took in energy in their scored months; E17 summed over
    every series. The check follows E18, whose file it is held against. The scores of this test follow
    E17, as section 25.3 says (corrected on 2026-12-12 after the first job stopped here, with nothing scored).
    """
    need = MIN_PAST["plant"]
    mine = {}
    for key, preds in (("hold", [f["hold"] for f in fore]), ("own", [f["own_all"] for f in fore]),
                       ("o12", [f["o12"] for f in fore]), ("k0", k0), ("k1", k1)):
        e = c = 0.0
        for u, p in zip(units, preds):
            m = (np.arange(len(u.C)) >= need) & np.isfinite(p)
            taken = float(u.C[m].sum())
            if taken > 0:  # as e18_extend.wape: a series that took in nothing in its scored months is left out there
                e += float(np.abs(p - u.C)[m].sum())
                c += taken
        mine[key] = 100.0 * e / c
    fm, fo = e18["fleet_models"]["predictors"], e18["forgetting"][LITHIUM]["predictors"]
    theirs = dict(hold=fm["hold"]["pooled_percent"], own=fm["own"]["pooled_percent"], o12=fo["o12"]["pooled_percent"],
                  k0=fm["k0"]["pooled_percent"], k1=fm["k1"]["pooled_percent"])
    worst = max(abs(mine[k] - theirs[k]) for k in mine)
    if worst > TOLERANCE:
        raise SystemExit(f"E18 is not reproduced (largest difference {worst!r}): {mine} against {theirs}. Nothing scored.")
    return dict(recomputed=mine, e18=theirs, largest_difference=worst)


def write_csv(path, rows):
    keys = sorted({k for r in rows for k in r})
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    project = Path(sys.argv[1])
    out = project / "outputs/field_validation/e20"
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
    homes = []
    for path in sorted((project / "data/external/act_nextgen").rglob("*-id_*.csv")):
        rec = home_months(path)
        if rec is not None and len(rec["C"]) > CURVE_FROM:
            homes.append(Unit(path.stem.split("id_")[-1], HOME, "home", rec, lambda year, p=rec["P"]: p))
    result = dict(protocol="analysis/WORLD_SPEC.md section 25", seed=SEED, draws=DRAWS, k_grid=K_GRID, w_grid=W_GRID,
                  counts=dict(plant_series=len(units), act_series=len(homes)), families={})
    rows = []
    li = [(u, k) for u, k in zip(units, keys) if u.family == LITHIUM]
    li_units, li_keys = [u for u, _ in li], [k for _, k in li]
    fore = [own_forecasts(u) for u in li_units]
    grid, k0, k1 = kin_forecasts(li_units, li_keys, cap, flags, fleet)
    e18 = json.loads((project / "outputs/field_validation/e18/results.json").read_text(encoding="utf-8"))
    result["check"] = check(li_units, fore, k0, k1, e18)
    blocks = [(LITHIUM, "most similar 20", li_units, fore, k1, grid, MIN_PAST["plant"]),
              (LITHIUM, "all others", li_units, fore, k0, grid, MIN_PAST["plant"])]
    for name, members, need in ((PUMPED, [u for u in units if u.family == PUMPED], MIN_PAST["plant"]),
                                (HOME, homes, MIN_PAST["home"])):
        if len(members) > MIN_OTHERS:
            g, k0_f, _ = kin_forecasts(members)
            blocks.append((name, "all others", members, [own_forecasts(u) for u in members], k0_f, g, need))
    for name, kin_name, members, f, k, g, need in blocks:
        summary, r = evaluate(members, f, k, g, need, rng, name, kin_name)
        result["families"][f"{name} | {kin_name}"] = summary
        rows.extend(r)
    write_csv(out / "series_e20.csv", rows)
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
