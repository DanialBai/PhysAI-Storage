#!/usr/bin/env python3
"""X11 (E3a) --- the record of a real thermal store: what a water heater's own
meter says about its standing loss.

WHY
    A hot-water tank is a store that serves a demand nobody meters. Its own
    meter shows heating energy, which is the hot water drawn plus the heat the
    tank leaked. An operator who reads only that sum cannot tell a leaky tank
    from a household that showers more. The two separate only when the draw is
    known, and the one time it is known without a sensor is when the house is
    empty: then the heater replaces the leak and nothing else.

    This script asks of the real record (Ausgrid, half-hourly, 2010-2013)
    whether that natural experiment is usable: how often real homes run it,
    how precise it is, whether a home's answer is the same from year to year,
    and how it moves with the season. The answers decide what the thermal
    world may assume about what an operator can learn from a tank's own meter.

THE CIRCUIT
    The controlled-load channel is a separately switched off-peak circuit. In
    most homes it carries an electric storage water heater. In a cohort of
    solar homes it sometimes carries the electric boost of a solar water heater
    instead, which sits idle through summer. Homes are grouped by what the
    channel shows:
        steady      energy on at least 90% of days and no summer idleness: an
                    electric storage water heater
        seasonal    idle on most summer days, working in winter: a boosted
                    solar heater
        small       under 300 kWh a year
        other       none of these

THE HEATING DAY
    Off-peak supply comes at night, so heating straddles midnight. A heating
    day runs from noon to noon: it holds one whole night, and what the heater
    takes in it replaces the hot water drawn on the calendar day in which it
    starts, plus a day of standing loss.

THE NATURAL EXPERIMENT
    An away spell is three or more consecutive calendar days on which the
    home's general consumption is under half its median. The household may
    still have been home on the morning it left and the evening it returned,
    so the heating day that starts on the first away day and the one that
    starts on the last are dropped. On the heating days between, nobody drew
    hot water.
        heater left on       the night's energy is the day's standing loss
        heater switched off  the night's energy is zero, and nothing is learnt
    A home's standing loss is the median over its idle nights with the heater
    on. The median, because a spell picked out by low consumption sometimes
    has somebody at home.

WRITES
    data/derived/tank_record.npz     per home: the grouping, the standing loss
                                     where the record gives one, the idle
                                     nights by metering year, and the daily
                                     heating energy on the 365-day calendar
    data/runs/x11_tank_record/summary.json

Run:  conda run --no-capture-output -n fleet python src/x11_tank_record.py
"""
from __future__ import annotations

import json
import sys

import numpy as np

from x01_ingest import N_DAYS, year_slices
from xcommon import DERIVED, RUNS

RUN = "x11_tank_record"
THETA = 0.5            # an away day: general consumption under this share of the home's median
THETA_ALT = (0.4, 0.6)
MIN_SPELL = 3          # consecutive away days
ON_MIN = 0.3           # kWh in a heating day; below it the heater was off
SMALL = 300.0          # kWh a year
BOOT = 2000
MONTH = np.array([(np.datetime64("2010-07-01") + np.timedelta64(int(k), "D")).astype("datetime64[M]").astype(int) % 12 + 1
                  for k in range(N_DAYS)])
WINTER, SUMMER = (6, 7, 8), (12, 1, 2)
# AS 1056.1-1991 Amendment 3, maximum heat loss of unvented electric storage water heaters, kWh per 24 h
# at 75 C in a 20 C room, by hot-water delivery in litres: mandatory from 1 October 1999, and the limit
# that applied before. Reproduced in the Regulatory Impact Statement on MEPS for small electric water
# heaters (Australian Greenhouse Office, Report 2003/09), Table 6.
RATED = {125: (1.75, 2.5), 160: (1.96, 2.8), 250: (2.38, 3.4), 315: (2.66, 3.8), 400: (2.87, 4.1)}


def mad_sd(x):
    x = np.asarray(x, dtype=float)
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if x.size else float("nan")


def pct(x, ps):
    return [float(v) for v in np.percentile(np.asarray(x, dtype=float), ps)]


def daily(a):
    """Calendar-day totals; NaN for a day with no record at all."""
    d = np.nansum(a, axis=1)
    d[np.isnan(a).all(axis=1)] = np.nan
    return d


def heating_days(c):
    """Noon-to-noon totals, one per night: (N_DAYS - 1,). NaN if any half-hour is missing."""
    h = c.reshape(-1)[24:-24].reshape(N_DAYS - 1, 48)
    e = h.sum(axis=1)                       # NaN propagates
    return e


def away_runs(g, theta, min_len=MIN_SPELL):
    """Runs of consecutive calendar days with general consumption under theta x median: [(first, last + 1)]."""
    med = np.nanmedian(g)
    low = np.where(np.isnan(g), False, g < theta * med)
    out, j, n = [], 0, len(g)
    while j < n:
        if low[j]:
            k = j
            while k < n and low[k]:
                k += 1
            if k - j >= min_len:
                out.append((j, k))
            j = k
        else:
            j += 1
    return out


def idle_nights(runs, n_heat):
    """Heating days strictly inside the runs: the one starting on the first away day and the one
    starting on the last are dropped. -> (index, spell number, spell length in days)."""
    idx, spell, length = [], [], []
    for s, (j, k) in enumerate(runs):
        for d in range(j + 1, k - 1):
            if d < n_heat:
                idx.append(d)
                spell.append(s)
                length.append(k - j)
    return np.array(idx, dtype=int), np.array(spell, dtype=int), np.array(length, dtype=int)


def group(c):
    """What the circuit carries, from the daily record."""
    d = daily(c)
    annual = np.nansum(d) / 3.0
    zero = d < 0.05
    z_all = float(np.nanmean(zero[~np.isnan(d)]))
    ok = ~np.isnan(d)
    zs = float(np.mean(zero[ok & np.isin(MONTH, SUMMER)]))
    zw = float(np.mean(zero[ok & np.isin(MONTH, WINTER)]))
    if annual < SMALL:
        return "small", annual, z_all
    if zs > 0.5 and zw < 0.5:
        return "seasonal", annual, z_all
    if z_all < 0.10:
        return "steady", annual, z_all
    return "other", annual, z_all


def icc_oneway(M):
    """One-way intraclass correlation of a (homes, k) table with NaN where absent, homes with 2+ values."""
    rows = [r[~np.isnan(r)] for r in M]
    rows = [r for r in rows if r.size >= 2]
    if len(rows) < 5:
        return dict(homes=len(rows))
    n = len(rows)
    k = np.array([r.size for r in rows], dtype=float)
    grand = np.concatenate(rows).mean()
    ssb = sum(r.size * (r.mean() - grand) ** 2 for r in rows)
    ssw = sum(((r - r.mean()) ** 2).sum() for r in rows)
    msb, msw = ssb / (n - 1), ssw / (k.sum() - n)
    k0 = (k.sum() - (k ** 2).sum() / k.sum()) / (n - 1)
    icc = (msb - msw) / (msb + (k0 - 1) * msw)
    return dict(homes=n, icc=float(icc), sd_between=float(np.sqrt(max((msb - msw) / k0, 0.0))), sd_within=float(np.sqrt(msw)))


def analyse(theta, cl, gc, homes):
    """Everything the natural experiment gives at one threshold. homes: indices of steady homes."""
    rng = np.random.default_rng(20261113)
    ys = year_slices()
    year_of = np.full(N_DAYS, -1)
    for y, days in enumerate(ys):
        year_of[days] = y
    year_of[year_of < 0] = 1                                     # 29 February 2012 belongs to the second year
    per = []
    for i in homes:
        g = daily(gc[i])
        e = heating_days(cl[i])
        runs = away_runs(g, theta)
        idx, spell, length = idle_nights(runs, len(e))
        keep = ~np.isnan(e[idx]) if idx.size else np.zeros(0, bool)
        idx, spell, length = idx[keep], spell[keep], length[keep]
        en = e[idx]
        on = en >= ON_MIN
        per.append(dict(i=int(i), e=e, runs=runs, idx=idx, spell=spell, length=length, en=en, on=on,
                        year=year_of[idx] if idx.size else np.zeros(0, int)))
    n = len(per)

    # ---- how often the experiment is run, and how often it is spoiled by the switch
    spells_on, spells_off, spells_mixed = 0, 0, 0
    by_len = {"3-4": [0, 0], "5-7": [0, 0], "8-14": [0, 0], "15+": [0, 0]}     # [spells with the heater on, off]
    for p in per:
        for s in np.unique(p["spell"]):
            m = p["spell"] == s
            L = int(p["length"][m][0])
            share_on = p["on"][m].mean()
            key = "3-4" if L <= 4 else "5-7" if L <= 7 else "8-14" if L <= 14 else "15+"
            if share_on == 0:
                spells_off += 1
                by_len[key][1] += 1
            else:
                by_len[key][0] += 1
                if share_on == 1:
                    spells_on += 1
                else:
                    spells_mixed += 1
    nights = np.array([p["on"].sum() for p in per])
    off_nights = np.array([(~p["on"]).sum() for p in per])
    has_any = np.array([p["idx"].size > 0 for p in per])
    hy = np.array([[int(((p["year"] == y) & p["on"]).sum()) for y in range(3)] for p in per])       # idle nights, heater on
    hy_any = np.array([[int((p["year"] == y).sum()) for y in range(3)] for p in per])               # idle nights at all

    # ---- the estimate, home by home
    ell = np.array([np.median(p["en"][p["on"]]) if p["on"].sum() >= 3 else np.nan for p in per])
    good = np.isfinite(ell)
    night_cv = np.array([mad_sd(p["en"][p["on"]]) / np.median(p["en"][p["on"]]) if p["on"].sum() >= 5 else np.nan
                         for p in per])
    mean_heat = np.array([np.nanmean(p["e"]) for p in per])
    share = ell / mean_heat

    # ---- the season: each idle night against its own home's median
    rel_m = {m: [] for m in range(1, 13)}
    for a, p in enumerate(per):
        if not good[a]:
            continue
        for d, v in zip(p["idx"][p["on"]], p["en"][p["on"]]):
            rel_m[int(MONTH[d])].append(v / ell[a])
    month_med = {str(m): (float(np.median(v)) if len(v) >= 8 else None) for m, v in rel_m.items()}
    month_n = {str(m): len(v) for m, v in rel_m.items()}
    # one sinusoid through the monthly medians, weighted by the nights behind each
    mm = np.array([m for m in range(1, 13) if month_med[str(m)] is not None], dtype=float)
    yy = np.array([month_med[str(int(m))] for m in mm])
    ww = np.array([month_n[str(int(m))] for m in mm], dtype=float)
    Xs = np.column_stack([np.ones_like(mm), np.cos(2 * np.pi * mm / 12), np.sin(2 * np.pi * mm / 12)])
    beta = np.linalg.lstsq(Xs * np.sqrt(ww)[:, None], yy * np.sqrt(ww), rcond=None)[0]
    amp = float(np.hypot(beta[1], beta[2]) / beta[0])
    peak_month = float((np.arctan2(beta[2], beta[1]) * 12 / (2 * np.pi)) % 12)
    factor = lambda month: 1.0 + amp * np.cos(2 * np.pi * (np.asarray(month, dtype=float) - peak_month) / 12)
    # winter over summer, within homes that have idle nights in both seasons
    ws = []
    for a, p in enumerate(per):
        mo = MONTH[p["idx"][p["on"]]] if p["on"].any() else np.zeros(0, int)
        w, s_ = p["en"][p["on"]][np.isin(mo, WINTER)], p["en"][p["on"]][np.isin(mo, SUMMER)]
        if w.size >= 2 and s_.size >= 2:
            ws.append(np.median(w) / np.median(s_))
    ws = np.array(ws)
    if ws.size >= 5:
        bs = [np.median(rng.choice(ws, ws.size)) for _ in range(BOOT)]
        season = dict(homes_with_both_seasons=int(ws.size), winter_over_summer_median=float(np.median(ws)),
                      ci95=pct(bs, [2.5, 97.5]), iqr=pct(ws, [25, 75]))
    else:
        season = dict(homes_with_both_seasons=int(ws.size))
    season["sinusoid"] = dict(amplitude=amp, peak_month=peak_month,
                              coldest_over_warmest=float((1 + amp) / (1 - amp)))
    season["by_month_relative_to_home_median"] = month_med
    season["nights_by_month"] = month_n

    # ---- a night far from its own home's answer: somebody was home, or the thermostat skipped
    rel_all = np.concatenate([p["en"][p["on"]] / ell[a] for a, p in enumerate(per) if good[a]])
    far = dict(nights=int(rel_all.size), above_1p5=float(np.mean(rel_all > 1.5)), below_0p5=float(np.mean(rel_all < 0.5)))

    # ---- is a home's answer the same from year to year? Each night first taken to the yearly mean season.
    def yearly(min_nights, adjust):
        yr = np.full((n, 3), np.nan)
        for a, p in enumerate(per):
            for y in range(3):
                m = p["on"] & (p["year"] == y)
                if m.sum() >= min_nights:
                    v = p["en"][m] / (factor(MONTH[p["idx"][m]]) if adjust else 1.0)
                    yr[a, y] = np.median(v)
        return yr

    def retest(yr):
        pairs, x_all, y_all = [], [], []
        for a in range(3):
            for b in range(a + 1, 3):
                m = np.isfinite(yr[:, a]) & np.isfinite(yr[:, b])
                x_all.append(yr[m, a])
                y_all.append(yr[m, b])
                if m.sum() >= 8:
                    x, y_ = yr[m, a], yr[m, b]
                    rel = (y_ - x) / ((x + y_) / 2)
                    pairs.append(dict(years=[a, b], homes=int(m.sum()), correlation=float(np.corrcoef(x, y_)[0, 1]),
                                      rank_correlation=float(np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y_)))[0, 1]),
                                      median_abs_relative_difference=float(np.median(np.abs(rel))),
                                      median_relative_change=float(np.median(rel))))
        x, y_ = np.concatenate(x_all), np.concatenate(y_all)
        out_ = dict(pairs=pairs, icc_log=icc_oneway(np.log(yr)))
        if x.size >= 8:
            rel = (y_ - x) / ((x + y_) / 2)
            out_["all_pairs"] = dict(
                n=int(x.size), correlation=float(np.corrcoef(x, y_)[0, 1]),
                correlation_log=float(np.corrcoef(np.log(x), np.log(y_))[0, 1]),
                rank_correlation=float(np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y_)))[0, 1]),
                median_abs_relative_difference=float(np.median(np.abs(rel))),
                share_within_20pct=float(np.mean(np.abs(rel) <= 0.20)),
                share_beyond_50pct=float(np.mean(np.abs(rel) > 0.50)))
        return out_

    yr = yearly(2, True)
    year_to_year = dict(two_or_more_nights=retest(yr), five_or_more_nights=retest(yearly(5, True)),
                        two_or_more_nights_no_season_adjustment=retest(yearly(2, False)))

    # ---- a stand-in for homes that never go away: the low end of ordinary heating days
    # (days on which the heater took nothing are days it was off, and say nothing about the leak)
    lit = [p["e"][np.isfinite(p["e"]) & (p["e"] >= ON_MIN)] for p in per]
    low5 = np.array([np.percentile(v, 5) for v in lit])
    low2 = np.array([np.percentile(v, 2) for v in lit])
    stand_in = {}
    for name, v in (("p5", low5), ("p2", low2)):
        m = good & np.isfinite(v)
        stand_in[name] = dict(homes=int(m.sum()), correlation=float(np.corrcoef(v[m], ell[m])[0, 1]),
                              median_ratio_to_idle_estimate=float(np.median(v[m] / ell[m])),
                              iqr_ratio=pct(v[m] / ell[m], [25, 75]))

    # ---- does it grow in three years?
    m = np.isfinite(yr[:, 0]) & np.isfinite(yr[:, 2])
    growth = dict(homes=int(m.sum()))
    if m.sum() >= 5:
        r = np.log(yr[m, 2] / yr[m, 0]) / 2.0
        bs = [np.median(rng.choice(r, r.size)) for _ in range(BOOT)]
        growth.update(median_change_per_year=float(np.median(r)), ci95=pct(bs, [2.5, 97.5]),
                      spread_robust_sd=mad_sd(r))

    # ---- the size of the tank, roughly, and the limit it was sold under
    big = np.array([np.nanpercentile(p["e"], 99.5) for p in per])
    litres = big / (1.163e-3 * 45.0)                       # a night that reheats a tank emptied to cold, 45 K rise
    sizes = np.array(sorted(RATED))
    size = sizes[np.minimum(np.searchsorted(sizes, litres), len(sizes) - 1)]
    rated_new = np.array([RATED[int(s)][0] for s in size])
    rated_old = np.array([RATED[int(s)][1] for s in size])

    out = dict(
        theta=theta, homes=n,
        homes_with_an_idle_night=int(has_any.sum()),
        homes_with_3_or_more_idle_nights_heater_on=int(good.sum()),
        homes_whose_every_idle_night_was_switched_off=int((has_any & (nights == 0)).sum()),
        idle_nights=dict(heater_on=int(nights.sum()), heater_off=int(off_nights.sum())),
        spells=dict(heater_on_throughout=spells_on, switched_off_throughout=spells_off, partly=spells_mixed,
                    by_length_days={k: dict(on=v[0], off=v[1]) for k, v in by_len.items()}),
        home_years=dict(total=int(3 * n), with_an_idle_night=int((hy_any > 0).sum()),
                        with_an_idle_night_heater_on=int((hy > 0).sum()),
                        with_3_or_more_heater_on=int((hy >= 3).sum()),
                        share_with_heater_on=float((hy > 0).mean()),
                        homes_by_number_of_years_with_one={str(k): int(((hy > 0).sum(axis=1) == k).sum()) for k in range(4)}),
        standing_loss_kwh_per_day=dict(median=float(np.median(ell[good])), iqr=pct(ell[good], [25, 75]),
                                       p10_p90=pct(ell[good], [10, 90]), min=float(ell[good].min()), max=float(ell[good].max()),
                                       spread_sd_log=float(np.log(ell[good]).std()),
                                       spread_robust_sd_log=mad_sd(np.log(ell[good]))),
        share_of_heating_energy=dict(median=float(np.median(share[good])), iqr=pct(share[good], [25, 75])),
        night_to_night=dict(homes=int(np.isfinite(night_cv).sum()),
                            robust_cv_median=float(np.nanmedian(night_cv)),
                            robust_cv_iqr=pct(night_cv[np.isfinite(night_cv)], [25, 75])),
        year_to_year=year_to_year, far_from_own_median=far,
        season=season, stand_in=stand_in, growth_three_years=growth,
        against_the_limit=dict(
            litres_inferred_median=float(np.median(litres)), size_class_counts={str(int(s)): int((size == s).sum()) for s in sizes},
            ratio_to_limit_from_1999=dict(median=float(np.median((ell / rated_new)[good])), iqr=pct((ell / rated_new)[good], [25, 75])),
            ratio_to_limit_before_1999=dict(median=float(np.median((ell / rated_old)[good])), iqr=pct((ell / rated_old)[good], [25, 75])),
            homes_above_the_older_limit=int(((ell > rated_old) & good).sum())),
    )
    extra = dict(yearly=yr, low5=low5, night_cv=night_cv, mean_heat=mean_heat,
                 nights=[(p["idx"][p["on"]], p["en"][p["on"]]) for p in per])
    return out, per, ell, hy, hy_any, size, extra


def co_movement():
    """Do a home's hot-water energy and its other consumption move together from year to year?
    Monthly billing record, annual totals: change in log controlled load against change in log general use."""
    P = np.load(DERIVED / "monthly_panels.npz", allow_pickle=False)
    cl = np.vstack([P["cl"], P["ns_cl"]]).astype(float)
    use = np.vstack([P["use"], P["ns_use"]]).astype(float)
    ok = (cl > 300.0) & (use > 300.0)
    dc, du = [], []
    for t in range(cl.shape[1] - 1):
        m = ok[:, t] & ok[:, t + 1]
        dc.append(np.log(cl[m, t + 1] / cl[m, t]))
        du.append(np.log(use[m, t + 1] / use[m, t]))
    dc, du = np.concatenate(dc), np.concatenate(du)
    # centre on the year's common movement is not needed for a correlation of this size; report both forms
    calm = (np.abs(dc) < np.log(1.5)) & (np.abs(du) < np.log(1.5))
    rank = lambda x: np.argsort(np.argsort(x))
    return dict(home_year_changes=int(dc.size), correlation=float(np.corrcoef(dc, du)[0, 1]),
                rank_correlation=float(np.corrcoef(rank(dc), rank(du))[0, 1]),
                correlation_ordinary_years=float(np.corrcoef(dc[calm], du[calm])[0, 1]),
                share_ordinary_years=float(calm.mean()),
                sd_change_controlled_load=float(dc.std()), sd_change_general_use=float(du.std()),
                robust_sd_change_controlled_load=mad_sd(dc), robust_sd_change_general_use=mad_sd(du))


def main():
    H = np.load(DERIVED / "ausgrid_halfhour.npz", allow_pickle=False)
    cl, gc = H["cl"].astype(float), H["gc"].astype(float)
    ok = H["qc_pass"]
    cand = np.where(ok & H["has_cl"] & (np.nansum(cl, axis=(1, 2)) > 0))[0]
    grp = {int(i): group(cl[i]) for i in cand}
    counts = {}
    for g, _, _ in grp.values():
        counts[g] = counts.get(g, 0) + 1
    steady = np.array([i for i in cand if grp[int(i)][0] == "steady"])

    out = dict(run=RUN, homes_with_a_controlled_circuit=int(len(cand)), groups=counts,
               away_day_threshold=THETA, min_spell_days=MIN_SPELL, heater_on_min_kwh=ON_MIN)
    main_out, per, ell, hy, hy_any, size, extra = analyse(THETA, cl, gc, steady)
    out["steady"] = main_out
    out["other_thresholds"] = {}
    for th in THETA_ALT:
        o = analyse(th, cl, gc, steady)[0]
        out["other_thresholds"][str(th)] = {k: o[k] for k in (
            "homes_with_3_or_more_idle_nights_heater_on", "idle_nights", "standing_loss_kwh_per_day",
            "night_to_night", "year_to_year", "home_years", "far_from_own_median")}
    out["co_movement_of_hot_water_and_other_use"] = co_movement()

    # ---- the element, and when the circuit is live
    kw = np.array([np.nanpercentile(cl[i], 99.9) * 2 for i in steady])
    prof = np.array([np.nansum(cl[i], axis=0) / np.nansum(cl[i]) for i in steady])
    night = prof[:, list(range(0, 14)) + list(range(44, 48))].sum(axis=1)
    out["steady"]["element_kw"] = dict(median=float(np.median(kw)), iqr=pct(kw, [25, 75]),
                                       near_3p6=int(((kw > 3.2) & (kw <= 4.1)).sum()), near_4p8=int(((kw > 4.1) & (kw <= 5.4)).sum()),
                                       under_2=int((kw < 2.0).sum()))
    out["steady"]["share_of_energy_between_22h_and_07h"] = dict(median=float(np.median(night)),
                                                                at_least_0p9=int((night >= 0.9).sum()), under_0p5=int((night < 0.5).sum()))
    mean_heat = np.array([np.nanmean(p["e"]) for p in per])
    out["steady"]["heating_energy_kwh_per_day"] = dict(median=float(np.median(mean_heat)), iqr=pct(mean_heat, [25, 75]),
                                                       p10_p90=pct(mean_heat, [10, 90]))
    good = np.isfinite(ell)
    drawn = mean_heat[good] - ell[good]
    out["steady"]["hot_water_drawn_kwh_per_day"] = dict(homes=int(good.sum()), median=float(np.median(drawn)),
                                                        iqr=pct(drawn, [25, 75]))

    # ---- what the thermal world will read: daily heating energy on the 365-day calendar, idle nights by year
    ys = year_slices()
    heat = np.full((len(steady), 3, 365), np.nan, dtype=np.float32)
    idle_on = np.zeros((len(steady), 3, 365), dtype=bool)
    idle_off = np.zeros((len(steady), 3, 365), dtype=bool)
    for a, p in enumerate(per):
        for y, days in enumerate(ys):
            d = days[days < N_DAYS - 1]
            heat[a, y, : len(d)] = p["e"][d]
        pos = {int(d): (y, k) for y, days in enumerate(ys) for k, d in enumerate(days)}
        for d, on in zip(p["idx"], p["on"]):
            if int(d) in pos:
                y, k = pos[int(d)]
                (idle_on if on else idle_off)[a, y, k] = True
    np.savez_compressed(DERIVED / "tank_record.npz", customer=(steady + 1).astype(int), home_index=steady.astype(int),
                        standing_loss=ell.astype(np.float32), idle_nights_on=hy.astype(np.int16), idle_nights_any=hy_any.astype(np.int16),
                        heating_kwh=heat, idle_on=idle_on, idle_off=idle_off, size_class=size.astype(np.int16),
                        element_kw=kw.astype(np.float32), theta=THETA,
                        yearly_loss=extra["yearly"].astype(np.float32), low5=extra["low5"].astype(np.float32),
                        mean_heating=extra["mean_heat"].astype(np.float32),
                        night_home=np.concatenate([np.full(len(i), a) for a, (i, _) in enumerate(extra["nights"])]).astype(np.int16),
                        night_day=np.concatenate([i for i, _ in extra["nights"]]).astype(np.int16),
                        night_kwh=np.concatenate([e for _, e in extra["nights"]]).astype(np.float32))

    d = RUNS / RUN
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.json").write_text(json.dumps(out, indent=2))

    # ------------------------------------------------------------ report
    S = out["steady"]
    L = S["standing_loss_kwh_per_day"]
    print(f"controlled circuits among quality-controlled homes: {out['homes_with_a_controlled_circuit']}  {out['groups']}")
    print(f"\nSTEADY HOMES ({S['homes']}): an electric storage water heater")
    print(f"   heating energy {S['heating_energy_kwh_per_day']['median']:.1f} kWh a day (IQR {S['heating_energy_kwh_per_day']['iqr'][0]:.1f}-"
          f"{S['heating_energy_kwh_per_day']['iqr'][1]:.1f}); element {S['element_kw']['median']:.1f} kW; "
          f"{S['share_of_energy_between_22h_and_07h']['at_least_0p9']} homes take 90% or more of it between 22h and 07h")
    print("\nA. HOW OFTEN THE EXPERIMENT IS RUN")
    HY = S["home_years"]
    print(f"   homes with an idle night in three years: {S['homes_with_an_idle_night']} of {S['homes']}; "
          f"with three or more and the heater on: {S['homes_with_3_or_more_idle_nights_heater_on']}; "
          f"switched off every time: {S['homes_whose_every_idle_night_was_switched_off']}")
    print(f"   idle nights: {S['idle_nights']['heater_on']} with the heater on, {S['idle_nights']['heater_off']} with it off")
    print(f"   home-years with an idle night and the heater on: {HY['with_an_idle_night_heater_on']} of {HY['total']} "
          f"({100 * HY['share_with_heater_on']:.0f}%); homes by number of such years: {HY['homes_by_number_of_years_with_one']}")
    print("   spells by length, heater on / switched off: " + "  ".join(
        f"{k} d: {v['on']}/{v['off']}" for k, v in S["spells"]["by_length_days"].items()))
    print("\nB. WHAT IT GIVES")
    print(f"   standing loss, kWh a day: median {L['median']:.2f}, IQR {L['iqr'][0]:.2f}-{L['iqr'][1]:.2f}, "
          f"p10-p90 {L['p10_p90'][0]:.2f}-{L['p10_p90'][1]:.2f}, range {L['min']:.2f}-{L['max']:.2f}")
    print(f"   spread between homes: {100 * L['spread_sd_log']:.0f}% (robust {100 * L['spread_robust_sd_log']:.0f}%)")
    print(f"   share of the heater's energy: median {100 * S['share_of_heating_energy']['median']:.0f}% "
          f"(IQR {100 * S['share_of_heating_energy']['iqr'][0]:.0f}-{100 * S['share_of_heating_energy']['iqr'][1]:.0f}%); "
          f"hot water drawn {S['hot_water_drawn_kwh_per_day']['median']:.1f} kWh a day")
    N = S["night_to_night"]
    print(f"   one idle night against another in the same home: {100 * N['robust_cv_median']:.1f}% "
          f"(IQR {100 * N['robust_cv_iqr'][0]:.1f}-{100 * N['robust_cv_iqr'][1]:.1f}%), {N['homes']} homes")
    F = S["far_from_own_median"]
    print(f"   idle nights more than half above the home's own median: {100 * F['above_1p5']:.1f}%; "
          f"under half of it: {100 * F['below_0p5']:.1f}% ({F['nights']} nights)")
    print("\nC. IS A HOME'S ANSWER THE SAME FROM YEAR TO YEAR (each year's median, nights taken to the mean season)")
    for label, key in (("two or more idle nights in each year", "two_or_more_nights"),
                       ("five or more", "five_or_more_nights"),
                       ("two or more, season not removed", "two_or_more_nights_no_season_adjustment")):
        Y = S["year_to_year"][key]
        if "all_pairs" not in Y:
            continue
        P_ = Y["all_pairs"]
        I = Y["icc_log"]
        print(f"   {label}: {P_['n']} pairs of years; typical difference {100 * P_['median_abs_relative_difference']:.0f}%; "
              f"within 20% in {100 * P_['share_within_20pct']:.0f}%, beyond 50% in {100 * P_['share_beyond_50pct']:.0f}%; "
              f"rank correlation {P_['rank_correlation']:.2f}, correlation {P_['correlation']:.2f} (of logs {P_['correlation_log']:.2f})"
              + (f"; the home's own share of the spread {100 * I['icc']:.0f}%" if "icc" in I else ""))
    G = S["growth_three_years"]
    if "median_change_per_year" in G:
        print(f"   change from the first year to the third: {100 * G['median_change_per_year']:+.1f}% a year "
              f"[{100 * G['ci95'][0]:+.1f}, {100 * G['ci95'][1]:+.1f}], {G['homes']} homes")
    print("\nD. THE SEASON")
    E = S["season"]
    if "winter_over_summer_median" in E:
        print(f"   winter over summer within a home: {E['winter_over_summer_median']:.2f} "
              f"[{E['ci95'][0]:.2f}, {E['ci95'][1]:.2f}], {E['homes_with_both_seasons']} homes")
    print(f"   one sinusoid through the months: amplitude {100 * E['sinusoid']['amplitude']:.1f}%, highest in month "
          f"{E['sinusoid']['peak_month']:.1f}, coldest over warmest {E['sinusoid']['coldest_over_warmest']:.2f}")
    print("   by month, relative to the home's median: " + "  ".join(
        f"{m}:{v:.2f}" if v is not None else f"{m}:n/a" for m, v in E["by_month_relative_to_home_median"].items()))
    print("\nE. AGAINST THE LIMIT THE TANK WAS SOLD UNDER")
    A = S["against_the_limit"]
    print(f"   inferred size {A['litres_inferred_median']:.0f} L (median); classes {A['size_class_counts']}")
    print(f"   measured over the limit from 1999: {A['ratio_to_limit_from_1999']['median']:.2f} "
          f"(IQR {A['ratio_to_limit_from_1999']['iqr'][0]:.2f}-{A['ratio_to_limit_from_1999']['iqr'][1]:.2f}); "
          f"over the older limit: {A['ratio_to_limit_before_1999']['median']:.2f}; "
          f"homes above the older limit: {A['homes_above_the_older_limit']}")
    print("\nF. HOMES THAT NEVER GO AWAY")
    for k, v in S["stand_in"].items():
        print(f"   the {k} of ordinary heating days against the idle estimate: correlation {v['correlation']:.2f}, "
              f"ratio {v['median_ratio_to_idle_estimate']:.2f} (IQR {v['iqr_ratio'][0]:.2f}-{v['iqr_ratio'][1]:.2f}), {v['homes']} homes")
    print("\nG. OTHER THRESHOLDS FOR AN AWAY DAY")
    for th, o in out["other_thresholds"].items():
        pr = o["year_to_year"]["two_or_more_nights"].get("all_pairs", {})
        print(f"   {th}: homes {o['homes_with_3_or_more_idle_nights_heater_on']}, nights {o['idle_nights']['heater_on']}, "
              f"median {o['standing_loss_kwh_per_day']['median']:.2f}, night to night {100 * o['night_to_night']['robust_cv_median']:.1f}%, "
              f"year to year: typical difference {100 * pr.get('median_abs_relative_difference', float('nan')):.0f}%, "
              f"rank correlation {pr.get('rank_correlation', float('nan')):.2f}")
    C = out["co_movement_of_hot_water_and_other_use"]
    print("\nH. DO HOT WATER AND THE REST OF THE HOME MOVE TOGETHER (monthly record, annual changes)")
    print(f"   {C['home_year_changes']} home-year changes: correlation {C['correlation']:.2f} (rank {C['rank_correlation']:.2f}; "
          f"ordinary years {C['correlation_ordinary_years']:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
