#!/usr/bin/env python3
"""X04 (E1) --- what hidden condition looks like in real assets.

No solver and no constructed world. Three real quantities are read from the
Ausgrid billing and metering record, each the visible trace of a condition an
operator cannot see directly:

    pv_yield                photovoltaic yield, kWh per installed kW   (a generator)
    controlled_load         energy of an off-peak water heater          (a thermal store)
    household_consumption   general consumption                         (the site itself)

After removing what is common to an area in a year, a site's deviation z[i, t]
is described by five things an operator would want to know before trusting a
record:

    how much of the spread is a fixed property of the site      (ICC)
    how the rest moves from year to year                        (semivariogram)
        V(h) = 1/2 E[(z[t+h] - z[t])^2]; flat in h means noise that does not
        carry over, rising in h means change that stays
    how often a site jumps, and whether the jump stays          (jumps)
    how large the fleet-common year effect is                   (year effect)
    whether a common ageing trend can be told from calendar time (photovoltaics)

Two variograms are reported. The classical one is a mean square and is
dominated by rare large jumps; the robust one (Dowd's, from the median absolute
difference) describes an ordinary year. Nothing is deleted to make either.

Then, on real data, the fleet's "weight" role and its transfer:

    how far should a short record of a site be trusted, and does the weight
    learned on one kind of asset serve another?

and, for the water heater, how much of its energy is standing loss, from days
when nobody is home.

Writes data/runs/x04_anatomy/summary.json.
Run:  conda run --no-capture-output -n fleet python src/x04_anatomy.py
"""
from __future__ import annotations

import json
import sys
import warnings

import numpy as np
from scipy.optimize import least_squares, nnls

from xcommon import DERIVED, RUNS, load_hourly

warnings.filterwarnings("ignore", category=RuntimeWarning)
RNG = np.random.default_rng(20261113)
MIN_CELL = 30                      # homes needed in an area-year for its own common effect
JUMP = (np.log(1.3), np.log(1.5))  # a year-on-year change of more than 30%, 50%
BOOT = 300


# ------------------------------------------------------------------ helpers
def centre(logy, groups):
    """Remove the area-year median; fall back to the fleet-year median."""
    z = np.full_like(logy, np.nan)
    fleet = np.nanmedian(logy, axis=0)
    for g in np.unique(groups):
        m = groups == g
        sub = logy[m]
        nv = np.isfinite(sub).sum(axis=0)
        med = np.where(nv >= MIN_CELL, np.nanmedian(sub, axis=0), fleet)
        z[m] = sub - med
    return z, fleet


def rsd(x):
    """Robust standard deviation from the median absolute deviation."""
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if x.size else np.nan


def variograms(z, H):
    """Classical (mean square) and robust (Dowd) semivariograms, lags 1..H."""
    vc, vr, n = [], [], []
    for h in range(1, H + 1):
        d = z[:, h:] - z[:, :-h]
        d = d[np.isfinite(d)]
        vc.append(0.5 * np.mean(d ** 2))
        vr.append(0.5 * (1.4826 * np.median(np.abs(d))) ** 2)
        n.append(d.size)
    return np.array(vc), np.array(vr), np.array(n)


def fit_walk(v, n):
    """V(h) = s + (q/2) h: noise that does not carry over, plus a random walk."""
    h = np.arange(1, len(v) + 1, dtype=float)
    w = np.sqrt(n / n.sum())
    A = np.column_stack([np.ones_like(h), h / 2.0]) * w[:, None]
    coef = np.linalg.lstsq(A, v * w, rcond=None)[0]
    s, q = max(coef[0], 0.0), max(coef[1], 0.0)
    rmse = float(np.sqrt(np.mean((s + q / 2 * h - v) ** 2)))
    return float(s), float(q), rmse


def fit_three(v, n):
    """V(h) = s + (q/2) h + (b/2) h^2, all non-negative.

    s: noise that does not carry over. q: a random walk, change that stays.
    b: variance across sites of a slope that keeps going (a site-specific
    trend, which is what a site-specific rate of ageing would look like).
    """
    h = np.arange(1, len(v) + 1, dtype=float)
    w = np.sqrt(n / n.sum())
    A = np.column_stack([np.ones_like(h), h / 2.0, h ** 2 / 2.0]) * w[:, None]
    coef, _ = nnls(A, v * w)
    return coef


def fit_reverting(v, n):
    """V(h) = s + A (1 - phi^h): noise plus a component that drifts back."""
    h = np.arange(1, len(v) + 1, dtype=float)
    w = np.sqrt(n / n.sum())
    best = None
    for phi0 in (0.3, 0.6, 0.85, 0.97):
        r = least_squares(lambda p: w * (p[0] + p[1] * (1 - p[2] ** h) - v),
                          x0=[0.3 * v[0], v[-1], phi0],
                          bounds=([0, 0, 0], [np.inf, np.inf, 0.9995]))
        if best is None or r.cost < best.cost:
            best = r
    s, A, phi = best.x
    rmse = float(np.sqrt(np.mean((s + A * (1 - phi ** h) - v) ** 2)))
    return float(s), float(A), float(phi), rmse


def icc(z, cols):
    """One-way random effects on homes complete over the given year columns."""
    zb = z[:, cols]
    zb = zb[np.isfinite(zb).all(axis=1)]
    n, T = zb.shape
    if n < 10 or T < 2:
        return None
    gm = zb.mean()
    msb = T * ((zb.mean(axis=1) - gm) ** 2).sum() / (n - 1)
    msw = ((zb - zb.mean(axis=1, keepdims=True)) ** 2).sum() / (n * (T - 1))
    sb = max((msb - msw) / T, 0.0)
    return dict(icc=float(sb / (sb + msw)), sd_site=float(np.sqrt(sb)),
                sd_within=float(np.sqrt(msw)), homes=int(n), years=int(T))


def jumps(z):
    """Year-on-year changes beyond a threshold, and what happens the year after."""
    d1 = z[:, 1:] - z[:, :-1]
    out = {}
    for name, thr in zip(("over_30pct", "over_50pct"), JUMP):
        big = np.isfinite(d1) & (np.abs(d1) > thr)
        rate = big.sum() / max(np.isfinite(d1).sum(), 1)
        # follow-up needs the year after the jump
        j = big[:, :-1] & np.isfinite(z[:, 2:])
        dj = d1[:, :-1][j]
        after = (z[:, 2:] - z[:, :-2])[j]            # two-year change from before the jump
        stay = (z[:, 2:] - z[:, 1:-1])[j]            # movement after landing
        back = np.abs(after) < 0.5 * np.abs(dj)
        held = np.abs(stay) < 0.5 * np.abs(dj)
        out[name] = dict(rate_per_home_year=float(rate), followed=int(j.sum()),
                         reverts=float(back.mean()) if j.sum() else None,
                         stays=float((held & ~back).mean()) if j.sum() else None,
                         downward=float((dj < 0).mean()) if j.sum() else None)
    return out


def events(z, thr=JUMP[0]):
    """Spikes and steps, counted as events rather than as changes.

    spike  a year more than `thr` away from the mean of its two neighbours,
           while the neighbours agree with each other: it went and came back.
    step   a change of more than `thr` between two years, with the year before
           and the year after each staying put: the level moved and stayed.
    """
    a, b, c = z[:, :-2], z[:, 1:-1], z[:, 2:]
    ok3 = np.isfinite(a) & np.isfinite(b) & np.isfinite(c)
    spike = ok3 & (np.abs(b - (a + c) / 2) > thr) & (np.abs(c - a) < thr / 2)
    out = dict(spike_rate=float(spike.sum() / max(ok3.sum(), 1)), spike_years=int(ok3.sum()),
               spike_downward=float((b - (a + c) / 2 < 0)[spike].mean()) if spike.sum() else None)
    if z.shape[1] >= 4:
        p, q, r, s = z[:, :-3], z[:, 1:-2], z[:, 2:-1], z[:, 3:]
        ok4 = np.isfinite(p) & np.isfinite(q) & np.isfinite(r) & np.isfinite(s)
        step = ok4 & (np.abs(r - q) > thr) & (np.abs(q - p) < thr / 2) & (np.abs(s - r) < thr / 2)
        out.update(step_rate=float(step.sum() / max(ok4.sum(), 1)), step_transitions=int(ok4.sum()),
                   step_downward=float((r - q < 0)[step].mean()) if step.sum() else None)
    return out


def change_autocorr(z):
    d = np.diff(z, axis=1)
    a, b = d[:, :-1].ravel(), d[:, 1:].ravel()
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 30 else None


def boot_ci(z, fn, B=BOOT):
    n = z.shape[0]
    a = np.array([fn(z[RNG.integers(0, n, n)]) for _ in range(B)], dtype=float)
    return np.nanpercentile(a, [2.5, 97.5], axis=0)


def anatomy(name, y, groups, years, floor):
    """Decomposition of one annual panel (homes x years). Nothing is deleted."""
    y = np.where(np.isfinite(y) & (y > floor), y, np.nan)
    keep = np.isfinite(y).sum(axis=1) >= 2
    y, groups = y[keep], groups[keep]
    logy = np.log(y)
    z, fleet = centre(logy, groups)
    T = z.shape[1]
    H = T - 1
    vc, vr, n = variograms(z, H)
    res = dict(
        name=name, homes=int(keep.sum()), years=[int(x) for x in years],
        home_years=int(np.isfinite(z).sum()),
        spread_sd=float(np.nanstd(z)), spread_robust_sd=rsd(z),
        icc_last3=icc(z, list(range(T - 3, T))), icc_all=icc(z, list(range(T))),
        variogram_classical=[float(x) for x in vc],
        variogram_robust=[float(x) for x in vr],
        variogram_pairs=[int(x) for x in n],
        growth_classical=float(vc[min(2, H - 1)] / vc[0]),
        growth_robust=float(vr[min(2, H - 1)] / vr[0]),
        change_autocorr=change_autocorr(z),
        jumps=jumps(z), events=events(z),
        common_year_effect=[float(x) for x in (fleet - np.nanmean(fleet))],
        common_year_sd=float(np.nanstd(fleet - np.nanmean(fleet))),
    )
    # the ordinary year: components of the robust variogram
    s, q, e1 = fit_walk(vr, n)
    res["ordinary_year"] = dict(
        walk=dict(sd_noise=float(np.sqrt(s)), sd_walk_per_year=float(np.sqrt(q)),
                  share_of_change_that_stays=float(q / (q + 2 * s)) if q + s > 0 else None,
                  rmse=e1))
    lo, hi = boot_ci(z, lambda zz: fit_walk(*variograms(zz, H)[1:])[:2])
    res["ordinary_year"]["walk"]["ci95_var"] = dict(noise=[float(lo[0]), float(hi[0])],
                                                    walk=[float(lo[1]), float(hi[1])])
    s3, q3, b3 = fit_three(vr, n)
    lo3, hi3 = boot_ci(z, lambda zz: np.sqrt(fit_three(*variograms(zz, H)[1:])))
    res["ordinary_year"]["three"] = dict(
        sd_noise=float(np.sqrt(s3)), sd_walk_per_year=float(np.sqrt(q3)),
        sd_site_trend_per_year=float(np.sqrt(b3)),
        ci95_sd=dict(noise=[float(lo3[0]), float(hi3[0])], walk=[float(lo3[1]), float(hi3[1])],
                     site_trend=[float(lo3[2]), float(hi3[2])]))
    # of the spread between sites, how much is still there a year later
    res["ordinary_year"]["fixed_share_one_year"] = float(1.0 - vr[0] / res["spread_robust_sd"] ** 2)
    if H >= 5:
        s2, A, phi, e2 = fit_reverting(vr, n)
        res["ordinary_year"]["reverting"] = dict(
            sd_noise=float(np.sqrt(s2)), sd_component=float(np.sqrt(A)), phi=phi,
            half_life_years=float(np.log(0.5) / np.log(phi)) if 0 < phi < 1 else None,
            carried_to_next_year=float(A * phi / (A + s2)) if A + s2 > 0 else None,
            carried_three_years=float(A * phi ** 3 / (A + s2)) if A + s2 > 0 else None,
            rmse=e2)
    return res, z, keep


# ------------------------------------------------------- ageing of the fleet
def pv_ageing(yield_, cap, lga, first, years):
    """Can a common ageing trend be told from calendar time?"""
    ok = first >= 0
    inst = first // 12
    ly = np.log(np.where(np.isfinite(yield_) & (yield_ > 100.0), yield_, np.nan))
    age = (years[None, :] + 0.5) - (first[:, None] / 12.0)      # years in service at mid-year

    # cohort medians, as plain numbers
    coh = {}
    for c in (2010, 2011):
        m = ok & (inst == c)
        coh[str(c)] = dict(homes=int(m.sum()),
                           median_yield=[None if not np.isfinite(v) else float(v)
                                         for v in np.exp(np.nanmedian(ly[m], axis=0))])

    # (1) between installations inside an area-year
    rows = []
    for g in np.unique(lga):
        for j in range(len(years)):
            m = (lga == g) & ok & np.isfinite(ly[:, j])
            if m.sum() < MIN_CELL:
                continue
            idx = np.where(m)[0]
            a, l, c = age[idx, j], ly[idx, j], np.log(cap[idx])
            rows.append(np.column_stack([idx, a - a.mean(), c - c.mean(), l - l.mean()]))
    R = np.vstack(rows)
    hid, X, yy = R[:, 0].astype(int), R[:, 1:3], R[:, 3]
    XtX = np.linalg.inv(X.T @ X)
    beta = XtX @ X.T @ yy
    e = yy - X @ beta
    meat = np.zeros((2, 2))
    for h in np.unique(hid):
        m = hid == h
        g_ = X[m].T @ e[m]
        meat += np.outer(g_, g_)
    se = np.sqrt(np.diag(XtX @ meat @ XtX))
    between = dict(
        slope_per_year=float(beta[0]), se=float(se[0]),
        ci95=[float(beta[0] - 1.96 * se[0]), float(beta[0] + 1.96 * se[0])],
        min_detectable_per_year=float(2.8 * se[0]),
        age_sd_within_cell_years=float(X[:, 0].std()),
        homes=int(len(np.unique(hid))), home_years=int(len(yy)))

    # (2) within a site only the CURVATURE of ageing is identified: in the same
    # calendar transition, the 2010 installations are one year further on
    z, _ = centre(ly, lga)
    dz = np.diff(z, axis=1)
    curv = []
    for j in range(len(years) - 1):
        a = dz[(inst == 2010) & ok, j]
        b = dz[(inst == 2011) & ok, j]
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        if min(len(a), len(b)) < 100:
            continue
        # medians, with a bootstrap interval: one outage must not decide this
        diff = np.median(a) - np.median(b)
        bs = [np.median(RNG.choice(a, len(a))) - np.median(RNG.choice(b, len(b))) for _ in range(1000)]
        curv.append(dict(transition=f"{int(years[j])}->{int(years[j + 1])}",
                         older_minus_younger=float(diff),
                         ci95=[float(x) for x in np.percentile(bs, [2.5, 97.5])],
                         n_2010=int(len(a)), n_2011=int(len(b))))
    return dict(cohort_medians=coh, between_installations=between,
                curvature_within_site=curv, reference_rate_per_year=-0.005)


# ---------------------------------------- the weight, and its transfer
def weight_transfer_annual(panels, early, late, reps=200):
    """Estimate a site's later level from an early record; whose weight works?

    panels: name -> centred z (homes x years). Skill is 1 - MSE / MSE(ignore
    the site), on homes not used to fit the weight.
    """
    data = {}
    for k, z in panels.items():
        ok = np.isfinite(z[:, early]).all(axis=1) & np.isfinite(z[:, late]).all(axis=1)
        data[k] = (z[ok][:, early].mean(axis=1), z[ok][:, late].mean(axis=1))
    names = list(data)
    acc = {k: {s: [] for s in ["self", "own"] + [f"from_{o}" for o in names if o != k] + ["oracle"]}
           for k in names}
    wts = {k: [] for k in names}
    for _ in range(reps):
        w_train, split = {}, {}
        for k in names:
            e, l = data[k]
            p = RNG.permutation(len(e))
            tr, te = p[: len(e) // 2], p[len(e) // 2:]
            split[k] = (tr, te)
            w_train[k] = float((e[tr] * l[tr]).sum() / (e[tr] ** 2).sum())
            wts[k].append(w_train[k])
        for k in names:
            e, l = data[k]
            tr, te = split[k]
            mse0 = np.mean(l[te] ** 2)
            skill = lambda w: 1.0 - np.mean((l[te] - w * e[te]) ** 2) / mse0
            acc[k]["self"].append(skill(1.0))
            acc[k]["own"].append(skill(w_train[k]))
            for o in names:
                if o != k:
                    acc[k][f"from_{o}"].append(skill(w_train[o]))
            acc[k]["oracle"].append(skill(float((e[te] * l[te]).sum() / (e[te] ** 2).sum())))
    return {k: dict(homes=int(len(data[k][0])), weight=float(np.mean(wts[k])),
                    weight_ci95=[float(x) for x in np.percentile(wts[k], [2.5, 97.5])],
                    skill={s: dict(mean=float(np.mean(v)),
                                   ci95=[float(x) for x in np.percentile(v, [2.5, 97.5])])
                           for s, v in acc[k].items()})
            for k in names}


def weight_transfer_weekly(daily, weeks=(1, 2, 4, 8, 13, 26, 52), reps=40):
    """The same question at the scale of weeks, on the half-hourly homes.

    A window's estimate of a site is its total over the window divided by the
    fleet median's total over the same days; the target is the same ratio over
    all the days after the window. Windows start every four weeks through the
    first year, so every season is represented.

    Also checks a prediction made before looking: using a weight w instead of
    the right one w* should cost (w - w*)^2 Var(estimate) / Var(target) in
    skill, whatever asset w came from.
    """
    starts = list(range(0, 364, 28))
    names = list(daily)
    fleet = {k: np.median(d, axis=0) for k, d in daily.items()}
    out, pred, real, cells = {}, [], [], {}
    for n in weeks:
        L = 7 * n
        keys = ["r2", "weight", "self", "own", "oracle"]
        res = {k: {s: [] for s in keys + [f"from_{o}" for o in names if o != k]} for k in names}
        for s0 in starts:
            est = {k: d[:, s0:s0 + L].sum(axis=1) / fleet[k][s0:s0 + L].sum() for k, d in daily.items()}
            tgt = {k: d[:, s0 + L:].sum(axis=1) / fleet[k][s0 + L:].sum() for k, d in daily.items()}
            for _ in range(reps):
                fit, split = {}, {}
                for k in names:
                    e, t = est[k], tgt[k]
                    p = RNG.permutation(len(e))
                    tr, te = p[: len(e) // 2], p[len(e) // 2:]
                    split[k] = (tr, te)
                    ec, tc = e[tr] - e[tr].mean(), t[tr] - t[tr].mean()
                    fit[k] = (float((ec * tc).sum() / (ec ** 2).sum()), e[tr].mean(), t[tr].mean(),
                              float(ec.var() / tc.var()))
                for k in names:
                    e, t = est[k], tgt[k]
                    tr, te = split[k]
                    w, em, tm, ratio = fit[k]
                    mse0 = np.mean((t[te] - tm) ** 2)
                    skill = lambda wv: 1.0 - np.mean((t[te] - (tm + wv * (e[te] - em))) ** 2) / mse0
                    res[k]["r2"].append(np.corrcoef(e[te], t[te])[0, 1] ** 2)
                    res[k]["weight"].append(w)
                    res[k]["self"].append(skill(1.0))
                    own = skill(w)
                    res[k]["own"].append(own)
                    for o in names:
                        if o != k:
                            sk = skill(fit[o][0])
                            res[k][f"from_{o}"].append(sk)
                            pred.append((fit[o][0] - w) ** 2 * ratio)      # from training homes only
                            real.append(own - sk)
                            cells.setdefault((k, o, n), []).append((pred[-1], real[-1]))
                    ec, tc = e[te] - e[te].mean(), t[te] - t[te].mean()
                    res[k]["oracle"].append(skill(float((ec * tc).sum() / (ec ** 2).sum())))
        out[str(n)] = {k: {s: float(np.mean(v)) for s, v in res[k].items()} for k in names}
    pred, real = np.array(pred), np.array(real)
    cm = np.array([np.mean(v, axis=0) for v in cells.values()])      # one point per target, source, record length
    check = dict(cases=int(len(pred)), correlation=float(np.corrcoef(pred, real)[0, 1]),
                 slope=float((pred * real).sum() / (pred ** 2).sum()),
                 mean_predicted=float(pred.mean()), mean_realised=float(real.mean()),
                 cells=int(len(cm)), cell_correlation=float(np.corrcoef(cm[:, 0], cm[:, 1])[0, 1]),
                 cell_slope=float((cm[:, 0] * cm[:, 1]).sum() / (cm[:, 0] ** 2).sum()),
                 cell_points=[dict(target=k, source=o, weeks=int(n), predicted=float(np.mean(v, axis=0)[0]),
                                   realised=float(np.mean(v, axis=0)[1])) for (k, o, n), v in cells.items()])
    return out, check


# -------------------------------------------- standing loss of a water heater
def standing_loss(gc_d, cl_d):
    """Away spells: at least three consecutive days with general consumption
    under 40% of the home's median. The first day of a spell still reheats the
    previous day's draw and is dropped; what the heater takes on the rest is
    loss with nobody drawing."""
    n, D = cl_d.shape
    med = np.median(gc_d, axis=1, keepdims=True)
    away = gc_d < 0.4 * med
    est, days, per_year = np.full(n, np.nan), np.zeros(n, dtype=int), np.full((n, 3), np.nan)
    for i in range(n):
        a = away[i]
        use = np.zeros(D, dtype=bool)
        j = 0
        while j < D:
            if a[j]:
                k = j
                while k < D and a[k]:
                    k += 1
                if k - j >= 3:
                    use[j + 1:k] = True
                j = k
            else:
                j += 1
        days[i] = use.sum()
        if use.sum() >= 4:
            est[i] = cl_d[i, use].mean()
        for yv in range(3):
            u = use[yv * 365:(yv + 1) * 365]
            if u.sum() >= 3:
                per_year[i, yv] = cl_d[i, yv * 365:(yv + 1) * 365][u].mean()
    return est, days, per_year


def main():
    P = np.load(DERIVED / "monthly_panels.npz", allow_pickle=False)
    years = P["years"]
    cap, lga, first = P["capacity_kw"], P["lga"], P["first_gen"]
    out = {}

    # photovoltaic yield, 2011-2014; the calendar year of first generation is
    # partial for the system and is not a year of record
    yield_ = (P["gen"] / cap[:, None])[:, 4:]
    yrs_pv = years[4:]
    yield_ = np.where(yrs_pv[None, :] > (first // 12)[:, None], yield_, np.nan)
    pv, z_pv, _ = anatomy("pv_yield", yield_, lga, yrs_pv, floor=100.0)
    g_all = np.concatenate([lga, P["ns_lga"]])
    cl, z_cl, _ = anatomy("controlled_load", np.vstack([P["cl"], P["ns_cl"]]), g_all, years, floor=300.0)
    use, z_use, _ = anatomy("household_consumption", np.vstack([P["use"], P["ns_use"]]), g_all, years, floor=300.0)
    out["anatomy"] = dict(pv_yield=pv, controlled_load=cl, household_consumption=use)
    # 2014 is the last year of the release and carries fewer complete homes;
    # the same decomposition without it, as a check
    pv13, _, _ = anatomy("pv_yield_2011_2013", yield_[:, :3], lga, yrs_pv[:3], floor=100.0)
    out["anatomy_without_2014"] = dict(pv_yield=pv13)
    out["pv_ageing"] = pv_ageing(yield_, cap, lga, first, yrs_pv.astype(float))

    # the weight: one early year (2012) against the two that follow, the same
    # calendar years for all three quantities
    zc = {"pv_yield": z_pv[:, 1:4], "controlled_load": z_cl[:, 5:8],
          "household_consumption": z_use[:, 5:8]}
    out["weight_annual_1yr"] = weight_transfer_annual(zc, early=[0], late=[1, 2])

    H = load_hourly()
    ok = H["qc_pass"]
    day = lambda a: a.reshape(a.shape[0], 3 * 365, 24).sum(axis=2)
    gg = day(H["gg"].astype(float)) / H["capacity_kw"][:, None]
    gc = day(H["gc"].astype(float))
    cld = day(H["cl"].astype(float))
    has = ok & H["has_cl"] & (cld.sum(axis=1) > 3 * 300.0)
    daily = {"pv_yield": gg[ok], "controlled_load": cld[has], "household_consumption": gc[ok]}
    out["weight_weekly"], out["transfer_cost_check"] = weight_transfer_weekly(daily)
    out["weight_weekly_homes"] = {k: int(v.shape[0]) for k, v in daily.items()}

    annual = gg[ok].reshape(-1, 3, 365).sum(axis=2)
    za = np.log(annual) - np.median(np.log(annual), axis=0)
    out["halfhour_pv"] = dict(icc_3yr=icc(za, [0, 1, 2]), spread_sd=float(za.std()),
                              spread_robust_sd=rsd(za),
                              year_effect=[float(x) for x in np.median(np.log(annual), axis=0)
                                           - np.median(np.log(annual), axis=0).mean()])

    est, days, per_year = standing_loss(gc[has], cld[has])
    good = np.isfinite(est)
    on = good & (est >= 0.5)                     # heater evidently left on while away
    mean_cl = cld[has].mean(axis=1)
    pairs = []
    for a in range(3):
        for b in range(a + 1, 3):
            m = np.isfinite(per_year[:, a]) & np.isfinite(per_year[:, b]) & on
            if m.sum() >= 8:
                pairs.append(dict(years=[a, b], homes=int(m.sum()),
                                  correlation=float(np.corrcoef(per_year[m, a], per_year[m, b])[0, 1])))
    q = lambda v, ps: [float(x) for x in np.nanpercentile(v, ps)]
    out["standing_loss"] = dict(
        cl_homes=int(has.sum()), homes_with_away_spell=int(good.sum()),
        away_days_median=float(np.median(days[good])),
        heater_off_while_away=int((good & ~on).sum()), heater_on_while_away=int(on.sum()),
        loss_kwh_per_day=dict(median=float(np.median(est[on])), iqr=q(est[on], [25, 75]),
                              p10_p90=q(est[on], [10, 90])),
        share_of_heater_energy=dict(median=float(np.median(est[on] / mean_cl[on])),
                                    iqr=q(est[on] / mean_cl[on], [25, 75])),
        year_to_year=pairs,
        note="an upper bound on tank standing loss: it includes any other "
             "appliance on the controlled circuit and any draw by people still at home")

    d = RUNS / "x04_anatomy"
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.json").write_text(json.dumps(out, indent=2))

    # ------------------------------------------------------------ report
    pc = lambda x: "    n/a" if x is None else f"{100 * x:6.1f}%"
    print("\nA. ANATOMY (annual; deviation of a site from its area-year median; nothing removed)")
    print(f"{'':<23}{'homes':>6}{'spread':>8}{'robust':>8}{'ICC 3y':>8}{'ICC all':>8}"
          f"{'ac(d)':>7}{'>30%/yr':>9}{'reverts':>8}{'stays':>8}{'year sd':>8}")
    for r in (pv, cl, use):
        j = r["jumps"]["over_30pct"]
        print(f"{r['name']:<23}{r['homes']:>6}{pc(r['spread_sd']):>8}{pc(r['spread_robust_sd']):>8}"
              f"{pc(r['icc_last3']['icc']):>8}{pc(r['icc_all']['icc']):>8}{r['change_autocorr']:>7.2f}"
              f"{pc(j['rate_per_home_year']):>9}{pc(j['reverts']):>8}{pc(j['stays']):>8}"
              f"{pc(r['common_year_sd']):>8}")
    print("\n   semivariogram V(h) x 1e-4, lags in years")
    for r in (pv, cl, use):
        print(f"   {r['name']:<23} classical " + " ".join(f"{1e4 * x:7.1f}" for x in r["variogram_classical"]))
        print(f"   {'':<23} robust    " + " ".join(f"{1e4 * x:7.1f}" for x in r["variogram_robust"]))
    print("\n   the ordinary year (components of the robust variogram)")
    for r in (pv, cl, use):
        w = r["ordinary_year"]["walk"]
        line = (f"   {r['name']:<23} noise {pc(w['sd_noise'])}  walk {pc(w['sd_walk_per_year'])}/yr  "
                f"share of a change that stays {pc(w['share_of_change_that_stays'])}  rmse {1e4 * w['rmse']:.2f}")
        if "reverting" in r["ordinary_year"]:
            v = r["ordinary_year"]["reverting"]
            hl = "inf" if v["half_life_years"] is None else f"{v['half_life_years']:.1f}"
            line += (f"\n   {'':<23} or: noise {pc(v['sd_noise'])}  component {pc(v['sd_component'])}  "
                     f"phi {v['phi']:.2f}  half-life {hl} yr  carried 1y {pc(v['carried_to_next_year'])}  "
                     f"3y {pc(v['carried_three_years'])}  rmse {1e4 * v['rmse']:.2f}")
        print(line)
        t3 = r["ordinary_year"]["three"]
        c3 = t3["ci95_sd"]
        print(f"   {'':<23} three parts: noise {pc(t3['sd_noise'])} [{pc(c3['noise'][0])},{pc(c3['noise'][1])}]  "
              f"walk {pc(t3['sd_walk_per_year'])}/yr [{pc(c3['walk'][0])},{pc(c3['walk'][1])}]  "
              f"site trend {pc(t3['sd_site_trend_per_year'])}/yr [{pc(c3['site_trend'][0])},{pc(c3['site_trend'][1])}]  "
              f"still there after a year {pc(r['ordinary_year']['fixed_share_one_year'])}")
    p13 = out["anatomy_without_2014"]["pv_yield"]
    print(f"   pv_yield without 2014: robust V " + " ".join(f"{1e4 * x:.1f}" for x in p13["variogram_robust"])
          + f"; ICC {pc(p13['icc_all']['icc'])}; >30% jumps {pc(p13['jumps']['over_30pct']['rate_per_home_year'])}")
    print("\n   jumps, year on year")
    for r in (pv, cl, use):
        for kk in ("over_30pct", "over_50pct"):
            j = r["jumps"][kk]
            print(f"   {r['name']:<23} {kk:<11} rate {pc(j['rate_per_home_year'])}  reverts {pc(j['reverts'])}  "
                  f"stays {pc(j['stays'])}  downward {pc(j['downward'])}  (followed {j['followed']})")
    print("\n   events (threshold 30%): a spike goes and comes back, a step moves and stays")
    for r in (pv, cl, use):
        ev = r["events"]
        print(f"   {r['name']:<23} spikes {pc(ev['spike_rate'])} of years (downward {pc(ev['spike_downward'])})   "
              f"steps {pc(ev.get('step_rate'))} of transitions (downward {pc(ev.get('step_downward'))})")
    hp = out["halfhour_pv"]
    print(f"\n   half-hourly homes, PV yield over the 3 metered years: ICC {pc(hp['icc_3yr']['icc'])}, "
          f"spread {pc(hp['spread_sd'])} (robust {pc(hp['spread_robust_sd'])}), "
          f"year effect " + " ".join(f"{100 * x:+.1f}%" for x in hp["year_effect"]))
    for r in (pv, cl, use):
        print(f"   {r['name']:<23} year effect " + " ".join(f"{100 * x:+.1f}%" for x in r["common_year_effect"]))

    a = out["pv_ageing"]
    b = a["between_installations"]
    print("\nB. PV AGEING AGAINST CALENDAR TIME (reference rate -0.5%/yr)")
    for c, v in a["cohort_medians"].items():
        print(f"   installed {c}: {v['homes']} homes, median yield by year "
              + " ".join("   n/a" if x is None else f"{x:6.0f}" for x in v["median_yield"]))
    print(f"   between installations inside an area-year: {100 * b['slope_per_year']:+.2f}%/yr "
          f"(95% CI {100 * b['ci95'][0]:+.2f} to {100 * b['ci95'][1]:+.2f}); "
          f"minimum detectable {100 * b['min_detectable_per_year']:.2f}%/yr; "
          f"age spread {b['age_sd_within_cell_years']:.2f} yr; {b['homes']} homes")
    for c in a["curvature_within_site"]:
        print(f"   curvature {c['transition']}: older minus younger {100 * c['older_minus_younger']:+.2f}% "
              f"(95% CI {100 * c['ci95'][0]:+.2f} to {100 * c['ci95'][1]:+.2f})  n={c['n_2010']}/{c['n_2011']}")

    print("\nC. THE WEIGHT")
    print("   one year of record (2012) -> level over 2013-14; skill on held-out homes")
    for k, r in out["weight_annual_1yr"].items():
        print(f"   {k:<23} n={r['homes']:<5} weight {r['weight']:.2f}  "
              + "  ".join(f"{n_}={100 * v['mean']:.1f}%" for n_, v in r["skill"].items()))
    names = list(out["weight_weekly_homes"])
    print(f"   weeks of record (half-hourly homes {out['weight_weekly_homes']}); skill in %")
    for k in names:
        others = [o for o in names if o != k]
        print(f"   {k}")
        print(f"   {'weeks':>7}{'R2':>7}{'weight':>8}{'self':>8}{'own':>8}"
              + "".join(f"{('from ' + o[:10]):>17}" for o in others))
        for n_, rr in out["weight_weekly"].items():
            r = rr[k]
            print(f"   {n_:>7}{r['r2']:>7.2f}{r['weight']:>8.2f}{100 * r['self']:>8.1f}{100 * r['own']:>8.1f}"
                  + "".join(f"{100 * r['from_' + o]:>17.1f}" for o in others))
    t = out["transfer_cost_check"]
    print(f"   cost of a borrowed weight, predicted from training homes against realised: "
          f"correlation {t['correlation']:.3f}, slope {t['slope']:.2f}, "
          f"mean predicted {100 * t['mean_predicted']:.1f} points, realised {100 * t['mean_realised']:.1f} "
          f"({t['cases']} cases)")
    print(f"   the same by target, source and record length ({t['cells']} cells): "
          f"correlation {t['cell_correlation']:.3f}, slope {t['cell_slope']:.2f}")

    sl = out["standing_loss"]
    print("\nD. STANDING LOSS OF THE WATER HEATER (away spells, half-hourly homes)")
    print(f"   {sl['homes_with_away_spell']} of {sl['cl_homes']} homes have a usable away spell "
          f"(median {sl['away_days_median']:.0f} days); heater left on in {sl['heater_on_while_away']}, "
          f"off in {sl['heater_off_while_away']}")
    print(f"   where left on: {sl['loss_kwh_per_day']['median']:.2f} kWh/day "
          f"(IQR {sl['loss_kwh_per_day']['iqr'][0]:.2f}-{sl['loss_kwh_per_day']['iqr'][1]:.2f}), "
          f"{100 * sl['share_of_heater_energy']['median']:.0f}% of the heater's energy "
          f"(IQR {100 * sl['share_of_heater_energy']['iqr'][0]:.0f}-{100 * sl['share_of_heater_energy']['iqr'][1]:.0f}%)")
    print(f"   year-to-year: {sl['year_to_year']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
