#!/usr/bin/env python3
"""X31 (E10) --- the battery's ladder when the record is a net-metered bill.

x08 scores the ladder under views whose profile depends on the site alone. A
net-metered bill is read with the pack in place, so the year an operator
rebuilds from it depends on what the home held that year (x30_net_views.py).
This module scores the same rules, by the same planning and the same
summaries, with that one thing changed: wherever x08 reads "the view's profile
of year s", this reads "the view's profile of year s given what was held in
year s". The protocol is analysis/WORLD_SPEC.md section 14, written before
anything here was scored.

    a settlement    uses the profile of its own year under the pack it settles
    a forecast      at decision year t uses the profile of year t-1 under the
                    pack held in year t-1; in closed loop that is the pack the
                    rule being scored chose

Nothing in x08_evaluate.py is edited. Its rules (`beliefs`), its planning, its
fleet fit and its summaries are called as they are; only `settlement`, the
loop of `score_home` and the bookkeeping around them are restated here.

THE CHECK THAT COMES FIRST
    The views that do not depend on the pack (monthly and annual totals, from
    x10) are scored through this module in the same run. Their closed-loop
    and one-step numbers must be those of data/runs/x08_views_folds3, entry
    for entry, for every rule scored here. If they are not, the net-metered
    numbers are not to be read (`reference_check` in the summary; the run
    exits with an error).

RULES  base, own, own_level, fleet, fleet_median (exploratory, as in x08), fleet_own, truth.
       The rules that are told something need the quote against capacity, which x30 does not solve.

Writes data/runs/x31_net_folds3/summary.json and report.txt. `--tables` reads that summary and writes
outputs/tables/e10_net.tex (no scoring; run it on the workstation).
Run:  conda run --no-capture-output -n fleet python src/x31_net_evaluate.py --jobs 12
      conda run --no-capture-output -n fleet python src/x31_net_evaluate.py --tables
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

import x08_evaluate as E8
from x05_world import PRICES, T_YEARS, World
from x30_net_views import A, NS, RECORDS, state_of
from xcommon import OUTPUTS, RUNS
from xladder import ANNUITY_YEARS, KEEP, RETIRE

RULES = ("base", "own", "own_level", "fleet", "fleet_median", "fleet_own", "truth")
LEARNERS = ("own", "fleet", "fleet_own")
REFERENCE = ("monthly", "annual", "monthly_strict")            # scored by x08 as well: the check
LABEL = {"monthly": "monthly totals (gross)", "annual": "annual totals (gross)", "net2m": "net energy and generation, monthly",
         "net2q": "net energy and generation, quarterly", "net1m": "net energy alone, monthly", "net1q": "net energy alone, quarterly",
         "net2cm": "net energy and generation, monthly", "net2cq": "net energy and generation, quarterly",
         "net1cm": "net energy alone, monthly", "net1cq": "net energy alone, quarterly"}
ORDER = ("net2m", "net2q", "net1m", "net1q", "net2cm", "net2cq", "net1cm", "net1cq")


def source(regime):
    return regime[:-7] if regime.endswith("_strict") else regime


def seen(regime, hm, s):
    """x08's rule, for any view: a strict view learns nothing from a year that replays the survey year's own metered year."""
    return not (regime.endswith("_strict") and hm["replay"][s])


def view_at(hm, regime, s, b, a):
    """(bill without a pack, as-new quote by size, true-condition saving by size and age) on year s as the operator of
    `regime` rebuilds it, the home holding size b at age a that year (b None: nothing)."""
    src = source(regime)
    if src in hm["view"]:
        v = hm["view"][src]
        return v["j0"][s], v["sq"][s], v["tr"][s]
    n = hm["net"][src]
    st = state_of(b, a)
    return n["j0"][s, st], n["sq"][s, st], n["tr"][s, st]


def settlement(regime, hm, s, b, a):
    """(quoted as-new saving, age, shortfall) for the pack held in year s: x08's, on the profile of that year and pack."""
    j0, sq, _ = view_at(hm, regime, s, b, a)
    S = sq[b]
    return S, a, S - (j0 - hm["jc"][s, b, a])


def beliefs(rule, regime, hm, t, b, a0, own, model):
    """x08's beliefs, handed the profile of year t-1 as rebuilt under what was held in year t-1."""
    q = t - 1
    _, sq, tr = view_at(hm, regime, q, b, None if b is None else a0 - 1)
    box = hm["_box"]
    box["sq"][q] = sq
    box["tr"][q] = tr
    hm["_as"]["view"] = {regime: box}
    Rn, Rk = E8.beliefs(rule, regime, hm["_as"], t, b, a0, own, model)
    return np.array(Rn), (None if Rk is None else np.array(Rk))      # copies: the box is written again at the next call


def score_home(hm, models, prices, regimes, rules=RULES):
    """x08_evaluate.score_home, with the settlement and the beliefs above."""
    hm["_box"] = dict(sq=np.full((T_YEARS, NS), np.nan), tr=np.full((T_YEARS, NS, A), np.nan))
    hm["_as"] = {k: v for k, v in hm.items() if not k.startswith("_")}
    inst, b0 = hm["inst"], hm["b0"]
    cap, crf = hm["cap"], hm["crf"]
    years = T_YEARS - inst - 1
    step, loop = [], []
    if years <= 0:
        return step, loop
    tabs = {p: E8.oracle(hm, p) for p in prices}
    for regime in regimes:
        mods = models[regime]
        # ---- one step, holding the first pack
        own = [settlement(regime, hm, inst, b0, 0)] if seen(regime, hm, inst) else []
        for t in range(inst + 1, T_YEARS):
            a0 = t - inst
            bel = {rule: beliefs(rule, regime, hm, t, b0, a0, own, mods.get(t)) for rule in rules}
            for p in prices:
                tab = tabs[p]
                vbest = float(tab[1][t][b0, a0])
                rec = dict(h=hm["row"], t=t, age=a0, price=p, regime=regime, vbest=vbest)
                for rule in rules:
                    act = E8.plan(*bel[rule], p, hm)
                    rec[rule] = vbest - E8.q_star(tab, t, b0, a0, act, p, hm)
                    rec["k_" + rule] = act == KEEP
                rec["k_oracle"] = abs(E8.q_star(tab, t, b0, a0, KEEP, p, hm) - vbest) < 1e-9
                step.append(rec)
            if seen(regime, hm, t):
                own.append(settlement(regime, hm, t, b0, a0))
        # ---- closed loop
        for p in prices:
            rec = dict(h=hm["row"], price=p, regime=regime, years=years, oracle=float(tabs[p][1][inst + 1][b0, 1]) / years)
            for rule in rules:
                b, tb = b0, inst
                own = [settlement(regime, hm, inst, b0, 0)] if seen(regime, hm, inst) else []
                net, buys, nbuy = 0.0, [], 0
                for t in range(inst + 1, T_YEARS):
                    a0 = None if b is None else t - tb
                    act = E8.plan(*beliefs(rule, regime, hm, t, b, a0, own, mods.get(t)), p, hm)
                    if act == RETIRE:
                        b = None
                    elif act != KEEP:
                        b, tb = int(act), t
                        buys.append((t, cap[b]))
                        nbuy += 1
                    if b is not None:
                        age = t - tb
                        net += hm["j0"][t] - hm["jc"][t, b, age]
                        if seen(regime, hm, t):
                            own.append(settlement(regime, hm, t, b, age))
                    net -= sum(p * crf * kwh for tj, kwh in buys if t - tj < ANNUITY_YEARS)
                rec[rule] = net / years
                rec["n_" + rule] = nbuy
            loop.append(rec)
    return step, loop


def line_fit(per_home):
    """Level and slope of the fleet's whole record, D ~ S (g + beta a), by least squares (x21's `line`)."""
    rec = np.array([x for h in per_home for x in h])
    S, a, D = rec[:, 1], rec[:, 2], rec[:, 3]
    g, beta = np.linalg.lstsq(np.column_stack([S, S * a]), D, rcond=None)[0]
    return dict(level=float(g), slope=float(beta), settlements=int(len(rec)))


def evaluate(homes, splits, regimes, prices, jobs=12):
    """x08_evaluate.evaluate, with this module's settlement and score_home."""
    from joblib import Parallel, delayed
    t0 = time.perf_counter()
    step, loop, first, n_ev = [], [], None, 0
    for k, (ev, pool) in enumerate(splits):
        logs = {regime: [[(s,) + settlement(regime, homes[r], s, homes[r]["b0"], s - homes[r]["inst"])
                          for s in range(homes[r]["inst"], T_YEARS) if seen(regime, homes[r], s)] for r in pool] for regime in regimes}
        models = E8.fit_fleet(logs)
        print(f"[x31] split {k + 1} of {len(splits)}: fleet models fitted, {time.perf_counter() - t0:.0f} s; scoring {len(ev)} homes "
              f"against a pool of {len(pool)}", flush=True)
        res = Parallel(n_jobs=jobs, backend="loky")(delayed(score_home)(homes[r], models, prices, regimes, RULES) for r in ev)
        step += [x for s, _ in res for x in s]
        loop += [x for _, l in res for x in l]
        n_ev += len(ev)
        if first is None:
            replay = [[bool(homes[r]["replay"][s]) for s in range(homes[r]["inst"], T_YEARS)] for r in pool]
            first = (models, logs, replay, len(pool))
    models, logs, replay, n_pool = first
    out = E8.summarise(step, loop, models, logs, prices, n_ev, n_pool, regimes, RULES, replay, legacy=False)
    out["folds"] = len(splits) if len(splits) > 1 else 0
    out["line_fit"] = {regime: line_fit(logs[regime]) for regime in regimes}
    return out


def numbers(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from numbers(v, f"{path}/{k}")
    elif isinstance(x, (list, tuple)):
        for k, v in enumerate(x):
            yield from numbers(v, f"{path}[{k}]")
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield path, float(x)


def reference_check(out, ref):
    """Every number this run has for a reference view and a scored rule, against x08's own run."""
    worst, where, n = 0.0, "", 0
    for block in ("closed_loop", "one_step"):
        for key, d in out[block].items():
            if key not in ref[block]:                            # a net-metered view: x08 has no such entry
                continue
            for name, v in d.items():
                if name in ref[block][key]:
                    mine, theirs = dict(numbers(v)), dict(numbers(ref[block][key][name]))
                    for p, x in mine.items():
                        if p in theirs:
                            n += 1
                            if abs(x - theirs[p]) > worst:
                                worst, where = abs(x - theirs[p]), f"{block}/{key}/{name}{p}"
    for g in REFERENCE:
        for name, v in out["contrasts"].get(g, {}).items():
            if name in ref["contrasts"].get(g, {}):
                for p, x in numbers(v):
                    y = dict(numbers(ref["contrasts"][g][name])).get(p)
                    if y is not None:
                        n += 1
                        if abs(x - y) > worst:
                            worst, where = abs(x - y), f"contrasts/{g}/{name}{p}"
    return dict(numbers_compared=n, worst_difference=worst, where=where)


def digest(out):
    """What the write-up reads, by view: the cost of not knowing, what each rule removes, the paired gains."""
    D = {}
    for regime in out["regimes"]:
        c = out["closed_loop"][f"{regime}_all"]
        base = c["base"]["lost_to_truth"]
        con = out["contrasts"][regime]
        D[regime] = dict(
            cost=base, cost_ci95=c["base"]["ci95_truth"],
            removed={r: 1 - c[r]["lost_to_truth"] / base for r in RULES if r not in ("base", "truth")},
            loses_times_the_quote={r: c[r]["lost_to_truth"] / base for r in LEARNERS},
            gain_over_the_quote={r: con.get(f"{r}_minus_base") for r in LEARNERS}, fleet_minus_own=con.get("fleet_minus_own"),
            reference_rule_short_of_the_optimum=c["truth"]["lost_to_oracle"], level=out["line_fit"][regime]["level"],
            slope=out["line_fit"][regime]["slope"], buys={r: c[r]["buys"] for r in ("base",) + LEARNERS})
    return D


def criteria(D):
    """analysis/WORLD_SPEC.md section 14.5."""
    C = {}
    net = [g for g in RECORDS if g in D]
    if len(net) < len(RECORDS) or "monthly" not in D:
        return C
    up = lambda c: bool(c["ci95"][0] > 0)
    C["N1"] = dict(holds=all(up(D[g]["gain_over_the_quote"]["fleet"]) for g in net), fleet_gain={g: D[g]["gain_over_the_quote"]["fleet"] for g in net})
    C["N2"] = dict(holds=all(D[g]["loses_times_the_quote"][r] <= 1.0 for g in net for r in ("fleet", "fleet_own")),
                   loses_times_the_quote={g: D[g]["loses_times_the_quote"] for g in net})
    d = D["net2m"]["removed"]["fleet"] - D["monthly"]["removed"]["fleet"]
    C["N3"] = dict(holds=bool(abs(d) <= 0.10), net2m=D["net2m"]["removed"]["fleet"], monthly=D["monthly"]["removed"]["fleet"], difference=d)
    ratio = D["net2m"]["slope"] / D["monthly"]["slope"]
    C["N4"] = dict(holds=bool(1.0 < ratio <= 1.2), slope_net2m=D["net2m"]["slope"], slope_monthly=D["monthly"]["slope"], ratio=ratio)
    C["N5"] = dict(holds=bool(D["net1m"]["removed"]["fleet"] < D["net2m"]["removed"]["fleet"]
                              and D["net1m"]["removed"]["own"] <= D["net1m"]["removed"]["fleet"] - 0.15),
                   fleet_net1m=D["net1m"]["removed"]["fleet"], fleet_net2m=D["net2m"]["removed"]["fleet"], own_net1m=D["net1m"]["removed"]["own"])
    drop = {k: D[k + "m"]["removed"]["fleet"] - D[k + "q"]["removed"]["fleet"] for k in ("net1", "net2")}
    C["N6"] = dict(holds=bool(all(0.0 <= v < 0.10 for v in drop.values())), monthly_minus_quarterly=drop)
    if "net1m_strict" in D and "monthly_strict" in D:
        a_ = D["net1m"]["removed"]["fleet"] - D["net1m_strict"]["removed"]["fleet"]
        b_ = D["monthly"]["removed"]["fleet"] - D["monthly_strict"]["removed"]["fleet"]
        C["N7"] = dict(holds=bool(a_ > 0 and a_ > b_), drop_net1m=a_, drop_monthly=b_)
    t2, t1, tm = (D[g]["reference_rule_short_of_the_optimum"] for g in ("net2m", "net1m", "monthly"))
    C["N8"] = dict(holds=bool(abs(t2 - tm) <= 0.3 and tm < t1 < 2.70), net2m=t2, net1m=t1, monthly=tm)
    return C


def criteria_corrected(D, plain, truth_c, truth_plain):
    """analysis/WORLD_SPEC.md section 14.8: the records with an as-new pack's losses taken out, against the records
    without (`plain`: the digest of x31_net_folds3; the two label summaries for what the labels alone say)."""
    C = {}
    if "net2cm" not in D or plain is None:
        return C
    if truth_c and truth_plain:
        a_ = truth_c["rebuilt_consumption_over_true_first_pack"]["by_age_of_the_pack"]["net2cm"]
        b_ = truth_plain["rebuilt_consumption_over_true_first_pack"]["by_age_of_the_pack"]["net2m"]
        C["K1"] = dict(holds=bool(abs(a_["0"]) < 0.01 and all(abs(a_[k]) < abs(b_[k]) for k in a_ if k in b_)), corrected=a_, uncorrected=b_)
    lvl, lvl_m = D["net2cm"]["level"], D["monthly"]["level"]
    C["K2"] = dict(holds=bool(abs(lvl - lvl_m) <= 0.02), level_net2cm=lvl, level_monthly=lvl_m, level_net2m=plain["net2m"]["level"])
    ratio = D["net2cm"]["slope"] / D["monthly"]["slope"]
    C["K3"] = dict(holds=bool(ratio < 0.75), slope_net2cm=D["net2cm"]["slope"], slope_monthly=D["monthly"]["slope"], ratio=ratio,
                   ratio_net2m=plain["net2m"]["slope"] / plain["monthly"]["slope"])
    d = D["net2cm"]["removed"]["fleet"] - plain["net2m"]["removed"]["fleet"]
    C["K4"] = dict(holds=bool(abs(d) <= 0.08), net2cm=D["net2cm"]["removed"]["fleet"], net2m=plain["net2m"]["removed"]["fleet"], difference=d)
    net = [g for g in ("net2cm", "net2cq", "net1cm", "net1cq") if g in D]
    C["K5"] = dict(holds=bool(all(D[g]["gain_over_the_quote"]["fleet"]["ci95"][0] > 0 for g in net)
                              and all(D[g]["loses_times_the_quote"][r] <= 1.0 for g in net for r in ("fleet", "fleet_own"))),
                   fleet_gain={g: D[g]["gain_over_the_quote"]["fleet"] for g in net},
                   loses_times_the_quote={g: D[g]["loses_times_the_quote"] for g in net})
    return C


def report(out):
    L = []
    P = L.append
    pc = lambda x: f"{100 * x:+6.0f}%"
    g = lambda c: "n/a" if c is None else f"{c['gain']:+.2f} [{c['ci95'][0]:+.2f},{c['ci95'][1]:+.2f}]"
    P("E10: the battery's ladder under a net-metered bill (base world, closed loop, three folds, whole life; A$ per home per year)")
    rc = out["reference_check"]
    P(f"\nthe check: the views that do not depend on the pack, scored through this module, against x08_views_folds3: "
      f"{rc['numbers_compared']} numbers, worst difference {rc['worst_difference']:.2e}" + (f" at {rc['where']}" if rc["worst_difference"] else ""))
    P(f"\n{'view':>16}  cost of not knowing        own   own lvl   fleet  fl.med  fl+own   reference short   level   slope   gain of the fleet's record over the quote alone")
    for regime, d in out["digest"].items():
        r = d["removed"]
        P(f"{regime:>16}  {d['cost']:.2f} [{d['cost_ci95'][0]:.2f},{d['cost_ci95'][1]:.2f}]   {pc(r['own'])} {pc(r['own_level'])} {pc(r['fleet'])} {pc(r['fleet_median'])} "
          f"{pc(r['fleet_own'])}   {d['reference_rule_short_of_the_optimum']:8.2f}      {100 * d['level']:5.1f}%  {100 * d['slope']:5.2f}   "
          f"{g(d['gain_over_the_quote']['fleet'])}   own {g(d['gain_over_the_quote']['own'])}   fleet-own {g(d['fleet_minus_own'])}")
    for name, where in (("criteria", "14.5"), ("criteria_corrected", "14.8")):
        if out.get(name):
            P(f"\nwhat was written down beforehand (WORLD_SPEC.md {where})")
            for k, v in out[name].items():
                P(f"   {k}: {'holds' if v['holds'] else 'FAILS'}   " + json.dumps({a: b for a, b in v.items() if a != 'holds'})[:420])
    return "\n".join(L)


def tables(run):
    """outputs/tables/e10_net.tex from the summary; no number is typed."""
    from x26_tables import ci, num, pct, signed, tabular
    out = json.loads((RUNS / run / "summary.json").read_text(encoding="utf-8"))
    D = out["digest"]
    rows = []
    recs = [g for g in ORDER if g in D]
    name = "e10_netc" if any(g in D for g in ("net2cm", "net1cm")) else "e10_net"
    for regime in ["monthly"] + recs + ["annual"]:
        d = D[regime]
        s = D.get(regime + "_strict")
        f = d["gain_over_the_quote"]["fleet"]
        rows.append([LABEL[regime], f"{num(d['cost'])} {ci(d['cost_ci95'])}", pct(d["removed"]["own"]), pct(d["removed"]["fleet"]), pct(d["removed"]["fleet_own"]),
                     f"{signed(f['gain'])} {ci(f['ci95'], sign=True)}", "--" if s is None else pct(s["removed"]["fleet"]),
                     num(d["reference_rule_short_of_the_optimum"]), num(100 * d["level"], 1) + "\\%", num(100 * d["slope"])])
        if regime in ("monthly", recs[-1]):
            rows.append("\\midrule")
    head = [" & cost of & own & fleet & fleet & gain of the fleet's record & fleet record, & reference rule & \\multicolumn{2}{c}{fleet's whole record} \\\\",
            "record & not knowing & record & record & and own & over the quote alone & strict & short of the optimum & level & slope \\\\"]
    d = OUTPUTS / "tables"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.tex").write_text(tabular("lrrrrrrrrr", head, rows), encoding="utf-8")
    print(f"[x31] wrote {d / name}.tex")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--folds", type=int, default=3, help="K > 1: every home scored once against the other folds (the run the analysis uses); 0: the reserved split")
    ap.add_argument("--limit", type=int, default=0, help="score only the first N homes of each split (for testing)")
    ap.add_argument("--labels", default="x30_net", help="the run that holds x30's labels")
    ap.add_argument("--run", default=None, help="run name; x31_net_foldsK, or x31_net for the reserved split")
    ap.add_argument("--reference-only", action="store_true", help="score only the views x08 scores as well, and compare (needs no x30 labels)")
    ap.add_argument("--only-labelled", action="store_true", help="for a test: score among the homes x30's labels hold, whichever they are")
    ap.add_argument("--tolerance", type=float, default=0.0, help="allowed difference from x08's run in the check (0 on the machine that made the record)")
    ap.add_argument("--tables", action="store_true", help="write outputs/tables/e10_net.tex from the summary and stop")
    a = ap.parse_args()
    stem = "x31_" + (a.labels[4:] if a.labels.startswith("x30_") else a.labels)       # x30_net -> x31_net, x30_netc -> x31_netc
    run = a.run or (stem + (f"_folds{a.folds}" if a.folds > 1 else ""))
    if a.tables:
        return tables(run)
    t0 = time.perf_counter()
    V = np.load(RUNS / "x05_battery" / "labels.npz", allow_pickle=False)
    C = np.load(RUNS / "x07_causal" / "labels.npz", allow_pickle=False)
    Q = np.load(RUNS / "x09_quote_grid" / "labels.npz", allow_pickle=False)
    X = np.load(RUNS / "x10_views" / "labels.npz", allow_pickle=False)
    assert np.array_equal(V["home_index"], C["home_index"]) and np.array_equal(V["home_index"], Q["home_index"]) and np.array_equal(V["home_index"], X["home_index"])
    X = {k: X[k] for k in X.files}
    regimes = REFERENCE
    N, recs = None, ()
    if not a.reference_only:
        N = np.load(RUNS / a.labels / "labels.npz", allow_pickle=False)
        N = {k: N[k] for k in N.files}
        recs = tuple(str(x) for x in N["records"])
        assert a.labels != "x30_net" or recs == RECORDS
        regimes = REFERENCE + recs + tuple(r + "_strict" for r in recs)
    W = World()
    row = {int(hi): k for k, hi in enumerate(V["home_index"])}
    ev_i, pool_i = W.split()
    order = [row[int(i)] for i in W.order]
    ev, pool = [row[int(i)] for i in ev_i], [row[int(i)] for i in pool_i]
    nrow = None
    if N is not None:
        nrow = {int(hi): k for k, hi in enumerate(N["home_index"])}
        if a.only_labelled:
            keep = {row[h] for h in nrow}
            order, ev, pool = ([r for r in x if r in keep] for x in (order, ev, pool))
        else:
            assert np.array_equal(N["home_index"], V["home_index"]), "x30's labels do not hold every home"
    splits = E8.splits_of(order, ev, pool, a.folds, a.limit)
    homes = {}
    for r in sorted(set(order) | set(ev) | set(pool)):
        hm = E8.home_data(V, C, Q, r, X, ("monthly", "annual"))
        if N is not None:
            k = nrow[int(V["home_index"][r])]
            assert int(N["b0"][k]) == hm["b0"] and int(N["install"][k]) == hm["inst"]
            hm["net"] = {rec: dict(j0=N["j0"][k, ri], sq=N["sq"][k, ri], tr=N["tr"][k, ri]) for ri, rec in enumerate(recs)}
        homes[r] = hm
    out = evaluate(homes, splits, regimes, PRICES, a.jobs)
    out["rules"], out["labels"] = list(RULES), a.labels
    ref_path = RUNS / ("x08_views_folds3" if a.folds == 3 else "x08_views") / "summary.json"
    comparable = ref_path.exists() and not a.limit and not a.only_labelled and a.folds in (0, 3)
    out["reference_check"] = (reference_check(out, json.loads(ref_path.read_text())) if comparable
                              else dict(numbers_compared=0, worst_difference=0.0, where="not compared: a partial run"))
    out["digest"] = digest(out)
    out["criteria"] = criteria(out["digest"])
    if "net2cm" in recs:                                         # section 14.8: against the records without the correction
        read = lambda p: json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
        plain = read(RUNS / f"x31_net_folds{a.folds}" / "summary.json") if a.folds > 1 else read(RUNS / "x31_net" / "summary.json")
        out["criteria_corrected"] = criteria_corrected(out["digest"], None if plain is None else plain["digest"],
                                                       read(RUNS / a.labels / "summary.json"), read(RUNS / "x30_net" / "summary.json"))
    out["seconds"] = time.perf_counter() - t0
    d = RUNS / run
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    text = report(out)
    (d / "report.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"\n[x31] {out['seconds']:.0f} s, written to {d}")
    if comparable and (out["reference_check"]["numbers_compared"] == 0 or out["reference_check"]["worst_difference"] > a.tolerance):
        print("[x31] THE CHECK FAILED: the reference views do not come back as x08 scored them; do not read the net-metered numbers")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
