#!/usr/bin/env python3
"""X06 (E2) --- the ladder for the battery world, under factual feedback.

THE DECISION, once a year, for a home holding a pack of size b at age a:
    KEEP        carry on; costs nothing new
    BUY(b')     a new pack of size b' at age 0; costs its annuity
    RETIRE      go to zero capacity
Value of an action is the mean annual saving over the next K years less the
annuity of any purchase. Every rule below maximises the value it BELIEVES.

WHAT A RULE MAY READ AT DECISION YEAR t
    metered profiles up to year t-1; the forecast for every year of the
    valuation window is the last metered year, re-solved for an as-new pack
    settlements up to year t-1, ONE per home per year, for the pack that home
    actually held: its realised bill, and so the shortfall
        D = (saving an as-new pack of that size would have made that year)
          - (saving actually realised)
    which the operator can compute after the fact from the gross meter
Nothing from year t or later, and no bill for a pack that was not held.

THE RULES
    L0  frozen        the as-new saving from the year before installation, for ever
    L1  re-solved     the as-new saving from the last metered year
    L2  own outcomes  L1 less a shortfall extrapolated from this home's own settlements
    L3  fleet         L1 less a shortfall learned from the pool's settlements,
                      not extrapolated past the oldest pack in the record
    L3x               the same, extrapolated
    L3o               L3's curve rescaled to this home's own settlements, shrunk towards
                      the fleet. ADDED AFTER THE FIRST RUN, when the home's own record
                      was seen to beat the fleet; it is exploratory, not pre-specified.
    and beside them, rules that do not learn from outcomes:
    nom90 .. nom60    L1 with a supplied straight-line fade curve: 90%, 80%, 70% or 60%
                      of capacity left at ten years
    sensor            L1 told its own pack's true capacity today
    sensor_law        L1 told the true fade law of every pack, but not efficiency
    truth             full information; the benchmark, never a rule

A DIAGNOSTIC, NOT A RULE
    "dense" fits the same correction to every size, age and year in the label
    store, including years that have not happened. It shows what the
    information protocol costs; it could not be deployed.

TWO EVALUATIONS
    one step      Every home installs, in its own installation year, the size
                  the re-solved rule would pick at 300 A$/kWh, and holds it.
                  Each later year is one decision scored from that state:
                  regret = true value of the best action - true value of the
                  action chosen. Money missed, A$ per home per year.
    closed loop   From the same installation, each rule's own choices change
                  the state: a purchase resets size and age and commits ten
                  years of annuity. A rule is scored by what it actually
                  nets over the horizon, against the full-information rule
                  run the same way. The pool that supplies the fleet's record
                  holds its packs, so the record does not depend on the rule.

Writes data/runs/x06_ladder/summary.json.
Run:  conda run --no-capture-output -n fleet python src/x06_evaluate.py [--n-eval N]
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from x05_world import CRF, K_LIFE, PACKS, PRICES, RUN, SIZES, SOH_FLOOR, T_YEARS
from xcommon import RUNS

REF_PRICE = 300
RIDGE = 1.0
ANNUITY_YEARS = 10
BANDS = (("young", 1, 5), ("middle", 6, 10), ("old", 11, 15))
# supplied curves: capacity retained at ten years, as a straight line from new
NOMINAL = {"nom90": 0.90, "nom80": 0.80, "nom70": 0.70, "nom60": 0.60}
RULES = ("L0", "L1", "L2", "L3", "L3x", "L3o") + tuple(NOMINAL) + ("sensor", "sensor_law", "dense")
OWN_PRIOR = 1.0          # L3o: the fleet's curve counts as this many of the home's own settlements
NS = len(SIZES)
KEEP = NS + 1                                       # action index: 0 retire, 1..NS buy, NS+1 keep
ACTS = ["RETIRE"] + [f"BUY{s:g}" for s in SIZES] + ["KEEP"]
G = np.array((0.0,) + SIZES)                        # capacity grid for interpolation


def nominal_soh(rule, a):
    """A supplied curve: a straight line to the stated capacity at ten years."""
    return max(SOH_FLOOR, 1.0 - (1.0 - NOMINAL[rule]) * a / 10.0)


class Store:
    def __init__(self, path):
        L = np.load(path, allow_pickle=False)
        self.cust = L["customer"]
        self.H = len(self.cust)
        self.install = L["install"].astype(int)
        self.kappa = L["kappa"]
        self.efc = L["efc"]
        self.n60 = np.array([PACKS[str(p)][2] for p in L["pack"]], dtype=float)
        self.pack = [str(p) for p in L["pack"]]
        j0, jb, jt = L["j0"], L["jb"], L["jt"]
        self.s_new = j0[:, :, None] - jb                       # (H, T, S)
        self.s_true = j0[:, :, None, None] - jt                # (H, T, S, A), NaN where unreachable
        self.home_index = L["home_index"]

    def soh(self, h, si, a):
        return max(SOH_FLOOR, 1.0 - 0.40 * self.kappa[h] * a * self.efc[h, si] / self.n60[h])

    def init_size(self, h):
        t = max(self.install[h] - 1, 0)
        return int(np.argmax([self.s_new[h, t, si] - REF_PRICE * CRF * SIZES[si] for si in range(NS)]))


def ridge_fit(X, y):
    sd = X.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = X / sd
    return np.linalg.solve(Z.T @ Z + RIDGE * np.eye(Z.shape[1]), Z.T @ y) / sd


def phi(S, a):
    S, a = np.asarray(S, dtype=float), np.asarray(a, dtype=float)
    return np.stack([S * a, S * a * a, a, a * a], axis=-1)


def shortfall(model, S, a, clamp):
    w, amax, _ = model
    aa = np.minimum(a, amax) if clamp else a
    return np.clip(phi(S, aa) @ w, 0.0, None)


def window(t):
    return list(range(t, min(t + K_LIFE, T_YEARS)))


class Ladder:
    """Everything the rules need, built once from the pool's factual record."""

    def __init__(self, st: Store, pool):
        self.st = st
        self.S0 = {h: st.init_size(h) for h in range(st.H)}
        log = []
        for p in pool:
            b = self.S0[p]
            for s in range(st.install[p] + 1, T_YEARS):
                a = s - st.install[p]
                S = st.s_new[p, s, b]
                log.append((s, S, a, S - st.s_true[p, s, b, a]))
        self.log = np.array(log)
        self.models = {}
        for t in range(1, T_YEARS):
            m = self.log[:, 0] <= t - 1
            if m.sum() >= 12:
                self.models[t] = (ridge_fit(phi(self.log[m, 1], self.log[m, 2]), self.log[m, 3]),
                                  float(self.log[m, 2].max()), int(m.sum()))
        X, y = [], []
        for p in pool:
            for t in range(T_YEARS):
                for si in range(NS):
                    for a in range(1, t - st.install[p] + 1):
                        S = st.s_new[p, t, si]
                        X.append((S, a))
                        y.append(S - st.s_true[p, t, si, a])
        X = np.array(X)
        self.dense = (ridge_fit(phi(X[:, 0], X[:, 1]), np.array(y)), float(X[:, 1].max()), len(y))

    # -- what each rule believes; returns values for [RETIRE, BUY x sizes, (KEEP)]
    def believed(self, rule, h, t, b0, a0, price, own):
        """`own` is the home's settlements so far: (as-new saving, age, shortfall)."""
        st = self.st
        win = window(t)
        ages_buy = np.array([s - t for s in win])
        Sh = st.s_new[h, t - 1]
        Sh0 = st.s_new[h, max(st.install[h] - 1, 0)]
        mod = self.dense if rule == "dense" else self.models.get(t)
        interp = lambda cap: float(np.interp(cap, G, np.concatenate([[0.0], Sh])))
        beta = self.own_slope(own) if rule == "L2" else 0.0
        rho = 1.0
        if rule == "L3o" and mod is not None and own:
            # the fleet's curve, rescaled to this home's own settlements, shrunk towards the fleet
            pred = float(sum(shortfall(mod, S, np.array([a]), True)[0] for S, a, _ in own))
            if pred > 1e-9:
                n = len(own)
                rho = (sum(d for _, _, d in own) / pred * n + OWN_PRIOR) / (n + OWN_PRIOR)
                rho = float(np.clip(rho, 0.0, 5.0))

        def aged_value(si, ages):
            if rule == "L0":
                return float(Sh0[si])
            if rule == "L1":
                return float(Sh[si])
            if rule == "L2":
                return float(np.mean(Sh[si] - beta * Sh[si] * ages))
            if rule in ("L3", "L3x", "L3o", "dense"):
                if mod is None:
                    return float(Sh[si])
                d = np.where(ages > 0, rho * shortfall(mod, Sh[si], ages, clamp=(rule != "L3x")), 0.0)
                return float(np.mean(Sh[si] - d))
            if rule in NOMINAL:
                return float(np.mean([interp(SIZES[si] * nominal_soh(rule, a)) for a in ages]))
            if rule == "sensor_law":
                return float(np.mean([interp(SIZES[si] * st.soh(h, si, a)) for a in ages]))
            raise KeyError(rule)

        v = [0.0]
        for si in range(NS):
            base = float(Sh[si]) if rule == "sensor" else aged_value(si, ages_buy)
            v.append(base - price * CRF * SIZES[si])
        if b0 is not None:
            ages_keep = np.array([a0 + (s - t) for s in win])
            if rule == "sensor":
                v.append(interp(SIZES[b0] * st.soh(h, b0, a0)))       # today's capacity, held
            else:
                v.append(aged_value(b0, ages_keep))
        return np.array(v)

    def truth(self, h, t, b0, a0, price):
        st = self.st
        win = window(t)
        v = [0.0]
        for si in range(NS):
            v.append(float(np.mean([st.s_true[h, s, si, s - t] for s in win])) - price * CRF * SIZES[si])
        if b0 is not None:
            v.append(float(np.mean([st.s_true[h, s, b0, a0 + (s - t)] for s in win])))
        v = np.array(v)
        assert np.all(np.isfinite(v)), (h, t, b0, a0)
        return v

    def lifecycle_optimum(self, h, price):
        """Full information AND full foresight: the most a home could net from the
        year after installation to the horizon, by backward induction over
        (size held, year bought). A purchase is charged its remaining annuities
        when made, which is the same money the closed loop charges year by year."""
        st = self.st
        inst = st.install[h]
        memo = {}

        def V(t, b, tb):
            if t >= T_YEARS:
                return 0.0
            key = (t, b, tb)
            if key in memo:
                return memo[key]
            best = V(t + 1, None, None)                                   # retire, or stay without
            for si in range(NS):
                cost = price * CRF * SIZES[si] * min(ANNUITY_YEARS, T_YEARS - t)
                best = max(best, float(st.s_true[h, t, si, 0]) - cost + V(t + 1, si, t))
            if b is not None:
                best = max(best, float(st.s_true[h, t, b, t - tb]) + V(t + 1, b, tb))
            memo[key] = best
            return best

        return V(inst + 1, self.S0[h], inst)

    @staticmethod
    def own_slope(records):
        """Shortfall per unit of as-new saving per year of age, from own settlements."""
        den = sum(a * a for _, a, _ in records)
        if not den:
            return 0.0
        return max(sum(d / S * a for S, a, d in records if S > 0) / den, 0.0)


def one_step(lad: Ladder, ev, prices):
    st = lad.st
    rows = []
    for h in ev:
        inst, b0 = st.install[h], lad.S0[h]
        own = []
        for t in range(inst + 1, T_YEARS):
            a0 = t - inst
            for price in prices:
                vt = lad.truth(h, t, b0, a0, price)
                best = int(np.argmax(vt))
                rec = dict(h=int(h), t=t, age=a0, price=price, best=best, vbest=float(vt[best]))
                for rule in RULES:
                    k = int(np.argmax(lad.believed(rule, h, t, b0, a0, price, own)))
                    rec[rule] = k
                    rec["r_" + rule] = float(vt[best] - vt[k])
                rows.append(rec)
            S = st.s_new[h, t, b0]                       # this year's settlement, readable next year
            own.append((S, a0, S - st.s_true[h, t, b0, a0]))
    return rows


def closed_loop(lad: Ladder, ev, prices):
    """Each rule lives with its own choices. Returns per home, price and rule:
    mean annual net value from the year after installation to the horizon."""
    st = lad.st
    res = []
    for h in ev:
        inst = st.install[h]
        years = T_YEARS - inst - 1
        if years <= 0:
            continue
        for price in prices:
            rec = dict(h=int(h), price=price, years=years,
                       optimum=lad.lifecycle_optimum(h, price) / years)
            for rule in RULES + ("truth",):
                b, tb = lad.S0[h], inst                  # size held and year bought
                own, buys, net, nbuy = [], [], 0.0, 0
                for t in range(inst + 1, T_YEARS):
                    a0 = None if b is None else t - tb
                    v = lad.truth(h, t, b, a0, price) if rule == "truth" else \
                        lad.believed(rule, h, t, b, a0, price, own)
                    k = int(np.argmax(v))
                    if k == 0:
                        b = None
                    elif k <= NS:
                        b, tb = k - 1, t
                        buys.append((t, SIZES[b]))
                        nbuy += 1
                    age = None if b is None else t - tb
                    s_real = 0.0 if b is None else float(st.s_true[h, t, b, age])
                    assert np.isfinite(s_real), (h, t, b, age)
                    net += s_real - sum(price * CRF * kwh for tj, kwh in buys if t - tj < ANNUITY_YEARS)
                    if b is not None and age >= 1:
                        S = st.s_new[h, t, b]
                        own.append((S, age, S - s_real))
                rec[rule] = net / years
                rec["n_" + rule] = nbuy
            res.append(rec)
    return res


def boot_mean(values, clusters, rng, B=2000):
    ids, inv = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inv, weights=values, minlength=len(ids))
    cnts = np.bincount(inv, minlength=len(ids)).astype(float)
    pick = rng.integers(0, len(ids), size=(B, len(ids)))
    bs = sums[pick].sum(axis=1) / cnts[pick].sum(axis=1)
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def summarise(st, lad, ev, pool, rows, loop, prices):
    rng = np.random.default_rng(20261113)
    out = dict(rules=list(RULES), actions=ACTS, prices=list(prices),
               homes_scored=int(len(ev)), homes_pool=int(len(pool)),
               pool_settlements=int(len(lad.log)), dense_records=int(lad.dense[2]),
               pool_settlements_by_year={str(t): m[2] for t, m in lad.models.items()},
               init_size_mix={f"{SIZES[k]:g}": int(sum(1 for h in ev if lad.S0[h] == k)) for k in range(NS)},
               one_step={}, closed_loop={})

    def cell(sel):
        if not sel:
            return None
        hid = np.array([r["h"] for r in sel])
        d = dict(n=len(sel), value_at_stake=float(np.mean([r["vbest"] for r in sel])),
                 truth_keep_share=float(np.mean([r["best"] == KEEP for r in sel])),
                 truth_mix={ACTS[k]: int(sum(1 for r in sel if r["best"] == k)) for k in range(len(ACTS))})
        for rule in RULES:
            reg = np.array([r["r_" + rule] for r in sel])
            d[rule] = dict(regret=float(reg.mean()), ci95=boot_mean(reg, hid, rng),
                           disagree=float(np.mean([r[rule] != r["best"] for r in sel])),
                           keep_share=float(np.mean([r[rule] == KEEP for r in sel])))
        base = d["L1"]["regret"]
        d["removed_vs_L1"] = {rule: (float(1 - d[rule]["regret"] / base) if base > 1e-9 else None)
                              for rule in RULES}
        return d

    for price in prices:
        sel = [r for r in rows if r["price"] == price]
        out["one_step"][f"{price}_all"] = cell(sel)
        for name, lo, hi in BANDS:
            out["one_step"][f"{price}_{name}"] = cell([r for r in sel if lo <= r["age"] <= hi])
    out["one_step"]["all_prices"] = cell(rows)

    for price in list(prices) + ["all"]:
        sel = [r for r in loop if price == "all" or r["price"] == price]
        if not sel:
            continue
        hid = np.array([r["h"] for r in sel])
        wts = np.array([r["years"] for r in sel], dtype=float)
        d = dict(n=len(sel))
        opt = np.array([r["optimum"] for r in sel])                  # full information, full foresight
        d["optimum_net"] = float(np.average(opt, weights=wts))
        ids, inv = np.unique(hid, return_inverse=True)
        den = np.bincount(inv, weights=wts, minlength=len(ids))
        for rule in RULES + ("truth",):
            gap = opt - np.array([r[rule] for r in sel])             # per home-year, never negative
            num = np.bincount(inv, weights=gap * wts, minlength=len(ids))
            pick = rng.integers(0, len(ids), size=(2000, len(ids)))
            bs = num[pick].sum(axis=1) / den[pick].sum(axis=1)       # home-clustered, year-weighted
            d[rule] = dict(net=float(np.average([r[rule] for r in sel], weights=wts)),
                           regret=float(np.average(gap, weights=wts)),
                           ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                           buys_per_home=float(np.mean([r["n_" + rule] for r in sel])))
        base = d["L1"]["regret"]
        d["removed_vs_L1"] = {rule: (float(1 - d[rule]["regret"] / base) if abs(base) > 1e-9 else None)
                              for rule in RULES + ("truth",)}
        # the information gap proper: against the full-information rule with the SAME window
        tv = np.array([r["truth"] for r in sel])
        d["vs_truth"] = {}
        for rule in RULES:
            gap = tv - np.array([r[rule] for r in sel])
            num = np.bincount(inv, weights=gap * wts, minlength=len(ids))
            pick = rng.integers(0, len(ids), size=(2000, len(ids)))
            bs = num[pick].sum(axis=1) / den[pick].sum(axis=1)
            d["vs_truth"][rule] = dict(gap=float(np.average(gap, weights=wts)),
                                       ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
        out["closed_loop"][str(price)] = d

    # how much of an as-new pack's saving is gone, by age, for the packs the scored homes hold
    share = {a: [] for a in range(1, T_YEARS)}
    for h in ev:
        b0 = lad.S0[h]
        for t in range(st.install[h] + 1, T_YEARS):
            a = t - st.install[h]
            share[a].append(1.0 - st.s_true[h, t, b0, a] / st.s_new[h, t, b0])
    out["shortfall_share_by_age"] = {str(a): dict(median=float(np.median(v)),
                                                  p10=float(np.percentile(v, 10)),
                                                  p90=float(np.percentile(v, 90)), n=len(v))
                                     for a, v in share.items() if v}

    # per-home mean one-step regret at the contested prices, for distributions
    out["per_home"] = {}
    for price in prices:
        sel = [r for r in rows if r["price"] == price]
        hs = sorted({r["h"] for r in sel})
        out["per_home"][str(price)] = {
            rule: [float(np.mean([r["r_" + rule] for r in sel if r["h"] == h])) for h in hs]
            for rule in ("L1", "L2", "L3", "nom70", "nom90", "sensor_law")}
    out["fit"] = dict(last_weights=[float(x) for x in lad.models[max(lad.models)][0]] if lad.models else None,
                      dense_weights=[float(x) for x in lad.dense[0]])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-eval", type=int, default=199)
    ap.add_argument("--run", default="x06_ladder")
    a = ap.parse_args()
    st = Store(RUNS / RUN / "labels.npz")
    from x05_world import World
    W = World()
    ev_i, pool_i = W.split(a.n_eval)
    row = {int(hi): k for k, hi in enumerate(st.home_index)}
    ev = [row[int(i)] for i in ev_i if int(i) in row]
    pool = [row[int(i)] for i in pool_i if int(i) in row]
    print(f"[x06] labels for {st.H} homes; scoring {len(ev)}, fitting on {len(pool)}", flush=True)
    lad = Ladder(st, pool)
    rows = one_step(lad, ev, PRICES)
    print(f"[x06] one-step: {len(rows):,} decisions", flush=True)
    loop = closed_loop(lad, ev, PRICES)
    out = summarise(st, lad, ev, pool, rows, loop, PRICES)
    d = RUNS / a.run
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.json").write_text(json.dumps(out, indent=2))

    print(f"\npool settlements {out['pool_settlements']:,} (dense diagnostic: {out['dense_records']:,}); "
          f"initial sizes {out['init_size_mix']}")
    print("\nONE STEP: money missed, A$ per home per year; keep* is how often the truth keeps")
    print(f"{'price':>6}{'band':>8}{'n':>6}{'stake':>8}{'keep*':>7}" + "".join(f"{r:>11}" for r in RULES))
    for price in PRICES:
        for band in ("all",) + tuple(b[0] for b in BANDS):
            c = out["one_step"].get(f"{price}_{band}")
            if c:
                print(f"{price:>6}{band:>8}{c['n']:>6}{c['value_at_stake']:>8.0f}"
                      f"{100 * c['truth_keep_share']:>6.0f}%" + "".join(f"{c[r]['regret']:>11.2f}" for r in RULES))
    c = out["one_step"]["all_prices"]
    print(f"{'all':>6}{'all':>8}{c['n']:>6}{c['value_at_stake']:>8.0f}{100 * c['truth_keep_share']:>6.0f}%"
          + "".join(f"{c[r]['regret']:>11.2f}" for r in RULES))
    print("share of the re-solved rule's loss removed: "
          + "  ".join(f"{r} {100 * v:.0f}%" for r, v in c["removed_vs_L1"].items() if v is not None))
    print("keep share: " + "  ".join(f"{r} {100 * c[r]['keep_share']:.0f}%" for r in RULES)
          + f"  truth {100 * c['truth_keep_share']:.0f}%")

    print("\nCLOSED LOOP: net value lost against the lifecycle optimum (full information, full foresight),")
    print("A$ per home per year; `truth` is the full-information rule with the same five-year window")
    cols = RULES + ("truth",)
    print(f"{'price':>6}{'optimum':>9}" + "".join(f"{r:>11}" for r in cols))
    for price in [str(p) for p in PRICES] + ["all"]:
        c = out["closed_loop"].get(price)
        if c:
            print(f"{price:>6}{c['optimum_net']:>9.0f}" + "".join(f"{c[r]['regret']:>11.2f}" for r in cols))
    c = out["closed_loop"]["all"]
    print("share of the re-solved rule's loss removed: "
          + "  ".join(f"{r} {100 * v:.0f}%" for r, v in c["removed_vs_L1"].items() if v is not None))
    print("purchases per home: " + "  ".join(f"{r} {c[r]['buys_per_home']:.2f}" for r in cols))
    print("\nTHE INFORMATION GAP IN CLOSED LOOP: against the full-information rule with the same window")
    for price in ("100", "200", "300", "all"):
        c = out["closed_loop"][price]
        print(f"{price:>6}  " + "  ".join(f"{r} {v['gap']:+.2f} [{v['ci95'][0]:+.2f},{v['ci95'][1]:+.2f}]"
                                         for r, v in c["vs_truth"].items()
                                         if r in ("L1", "L2", "L3", "L3o", "nom90", "nom70", "nom60", "sensor")))
    c = out["one_step"]["all_prices"]
    print("\nONE STEP, all prices, with home-clustered 95% intervals")
    print("  " + "  ".join(f"{r} {c[r]['regret']:.2f} [{c[r]['ci95'][0]:.2f},{c[r]['ci95'][1]:.2f}]" for r in RULES))
    sh = out["shortfall_share_by_age"]
    print("\nshare of an as-new pack's saving that is gone, by age (median, p10-p90): "
          + "  ".join(f"age {a}: {100 * sh[a]['median']:.0f}% ({100 * sh[a]['p10']:.0f}-{100 * sh[a]['p90']:.0f})"
                      for a in ("3", "5", "8", "10", "12", "15") if a in sh))
    return 0


if __name__ == "__main__":
    sys.exit(main())
