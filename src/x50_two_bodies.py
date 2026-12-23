"""E19: one agent with two storage bodies behind one meter (analysis/WORLD_SPEC.md section 24).

A battery and a hot-water tank at each of the 81 homes of thermal world 3.1, three replayed years.
    S      two meters, as today: the battery planned alone, the heater on controlled load
    B      one meter, two agents: the battery as in S, the tank planning on what the battery leaves
    Jown   one meter, one agent that plans both bodies from its own record
    Jkin   the same agent planning from its kind's record (battery losses and the tank's outflow)
    Jkb    the same with only the battery's losses taken from its kind
    D      the ceiling: both bodies in one perfect-foresight year
Every planner rolls hour by hour: the present hour is known, the next 23 are forecast, one linear
programme is solved and its first hour carried out on the true bodies.

    conda run --no-capture-output -n fleet python src/x50_two_bodies.py --bodies PATH --jobs 12
    ... --homes 2 --days 20 --run x50_try      # a trial on a few homes and days: read the checks only

--bodies is the per-series table of E17 (series_e17.csv), which holds the loss terms fitted to the
100 ACT home batteries. Nothing frozen is edited: the world is TankWorld31 as it stands.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from x02_dispatch import Storage, dispatch
from x12_tank_world import ELEMENT_KW, capacity_kwh, leak, tank
from x15_tank_world import TankWorld31
from xcommon import DEFAULT_TARIFF, H, RUNS, TARIFF

HORIZON, YEARS, SEED, DRAWS, EPS = 24, (0, 1, 2), 20261211, 2000, 1e-6
ARMS = ("S", "B", "Jown", "Jkin", "Jkb", "D")
CONTRASTS = (("S", "Jown", "stake"), ("B", "Jown", "coordination"), ("Jown", "D", "foresight"),
             ("Jkin", "Jown", "kin_for_both"), ("Jkb", "Jown", "kin_for_battery"), ("S", "B", "second_body_alone"),
             ("S", "D", "one_meter_with_foresight"))
ONE_METER = ("B", "Jown", "Jkin", "Jkb")       # the arms the ceiling D bounds; S buys the heater's energy at another price


def home_bodies(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["family"] == "home lithium-ion (ACT)" and r["alpha"] not in ("", None)]
    rows.sort(key=lambda r: r["series"])
    return np.array([[float(r["alpha"]), float(r["beta"])] for r in rows])


class Programme:
    """Grid, and optionally a battery and a tank, over n hours; the first hour starts from given stores
    (rolling) or the last hour feeds the first (a whole year)."""

    def __init__(self, n, battery, tank_, eta=1.0, cyclic=False):
        self.n, self.battery, self.tank = n, battery, tank_
        k = np.arange(n)
        prev = (k - 1) % n
        link = np.ones(n, dtype=bool) if cyclic else k > 0
        self.GI, self.GE = 0, n
        nv = 2 * n
        rows, cols, vals = [k, k], [self.GI + k, self.GE + k], [np.ones(n), -np.ones(n)]
        nr = n
        if battery:
            self.C, self.Dd, self.XB = nv, nv + n, nv + 2 * n
            nv += 3 * n
            rows += [k, k, nr + k, nr + k, nr + k, nr + k[link]]
            cols += [self.C + k, self.Dd + k, self.XB + k, self.C + k, self.Dd + k, self.XB + prev[link]]
            vals += [-np.ones(n), np.ones(n), np.ones(n), -eta * np.ones(n), np.ones(n) / eta, -np.ones(link.sum())]
            self.row_b = nr
            nr += n
        if tank_:
            self.Q, self.S, self.XT = nv, nv + n, nv + 2 * n
            nv += 3 * n
            rows += [k, k, nr + k, nr + k, nr + k, nr + k[link]]
            cols += [self.Q + k, self.S + k, self.XT + k, self.Q + k, self.S + k, self.XT + prev[link]]
            vals += [-np.ones(n), -np.ones(n), np.ones(n), -np.ones(n), -np.ones(n), -np.ones(link.sum())]
            self.row_t = nr
            nr += n
        self.nv, self.nr = nv, nr
        self.A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nr, nv)).tocsc()

    def solve(self, net, out, p_imp, p_exp, eb=0.0, pb=0.0, et=0.0, pt=0.0, xb0=None, xt0=None, vb=0.0, vt=0.0):
        n = self.n
        c = np.zeros(self.nv)
        c[self.GI:self.GI + n], c[self.GE:self.GE + n] = p_imp, -p_exp
        lo, hi = np.zeros(self.nv), np.full(self.nv, np.inf)
        b = np.zeros(self.nr)
        b[:n] = net
        if self.battery:
            c[self.C:self.C + 2 * n] = EPS
            hi[self.C:self.C + 2 * n] = pb
            hi[self.XB:self.XB + n] = eb
            if xb0 is not None:
                b[self.row_b] = xb0
                c[self.XB + n - 1] = -vb
        if self.tank:
            c[self.Q:self.Q + n] = EPS
            hi[self.Q:self.Q + n] = pt
            hi[self.S:self.S + n] = out
            hi[self.XT:self.XT + n] = et
            b[self.row_t:self.row_t + n] = -out
            if xt0 is not None:
                b[self.row_t] += xt0
                c[self.XT + n - 1] = -vt
        r = linprog(c, A_eq=self.A, b_eq=b, bounds=np.column_stack([lo, hi]), method="highs")
        if r.status != 0:
            raise RuntimeError(f"linear programme not solved: {r.message}")
        return r.x


def roll_plan(prog, net, out, fc_net, fc_out, p_imp, p_exp, true, model, hours, v_tank=None):
    """Carry out the first hour of each plan on the true bodies. Returns the bill and the hourly flows.
    v_tank is what the planner counts a kWh of heat left at its horizon as worth (the off-peak price unless
    given); what is left at the end of the year is credited at the off-peak price whatever the planner thinks."""
    n = prog.n
    eb, pb, et, pt = true["eb"], true["pb"], true["et"], true["pt"]
    xb, xt = 0.0, et
    v_off = float(p_imp.min())
    flows = np.zeros((hours, 5))                                    # battery in, battery out, tank store, tank port, grid
    worst = 0.0
    for h in range(hours):
        idx = (h + np.arange(n)) % len(net)
        f_net = fc_net[idx] + (model["par"] if prog.battery else 0.0)
        f_net[0] = net[h] + (model["par"] if prog.battery else 0.0)
        f_out = None
        if prog.tank:
            f_out = fc_out[idx].copy()
            f_out[0] = out[h]
        x = prog.solve(f_net, f_out, p_imp[idx], p_exp[idx], eb, pb, et, pt, xb0=xb if prog.battery else None,
                       xt0=xt if prog.tank else None, vb=v_off * model["eta"], vt=v_off if v_tank is None else v_tank)
        cin = dout = q = s = 0.0
        if prog.battery:
            cin = min(max(x[prog.C], 0.0), pb, (eb - xb) / true["eta"])
            dout = min(max(x[prog.Dd], 0.0), pb, xb * true["eta"])
            xb = xb + true["eta"] * cin - dout / true["eta"]
            worst = max(worst, -xb, xb - eb)
            xb = min(max(xb, 0.0), eb)
        if prog.tank:
            q, s = max(x[prog.Q], 0.0), min(max(x[prog.S], 0.0), out[h])
            xt = xt + q + s - out[h]
            worst = max(worst, -xt, xt - et)
            xt = min(max(xt, 0.0), et)
        grid = net[h] + (true["par"] if prog.battery else 0.0) + cin - dout + q + s
        flows[h] = cin, dout, q, s, grid
    g = flows[:, 4]
    bill = float((p_imp[:hours] * np.clip(g, 0, None)).sum() - (p_exp[:hours] * np.clip(-g, 0, None)).sum())
    # what is left in the stores at the end is valued as the planner values it; the year began empty and full
    credit = (v_off * true["eta"] * xb if prog.battery else 0.0) - (v_off * (et - xt) if prog.tank else 0.0)
    return bill, flows, worst, credit


def kin_outflow(out_all, cap, a):
    """Median across the other homes of yesterday's outflow per kWh of tank, times this home's tank."""
    ratio = np.roll(out_all / cap[:, None], 24, axis=1)
    return np.median(np.delete(ratio, a, axis=0), axis=0) * cap[a]


def checks(T, bodies_of, battery):
    """The year programme against the reference solver, battery alone and tank alone, on two home-years."""
    worst = 0.0
    for a, t in ((0, 0), (1, 1)):
        net, out = T.net(a, t), T.service(a, t) + leak(T.loss(a, int(T.size0[a]), 0))
        alpha, beta = bodies_of[a]
        eta = alpha ** -0.5
        ref = dispatch(net, T.p_imp, T.p_exp, Storage(battery[0], battery[1], battery[1], eta, eta, parasitic_kw=beta),
                       sensitivities=False).J
        x = Programme(H, True, False, eta, cyclic=True).solve(net + beta, None, T.p_imp, T.p_exp, battery[0], battery[1])
        mine = float(T.p_imp @ x[:H] - T.p_exp @ x[H:2 * H])
        worst = max(worst, abs(ref - mine))
        size = int(T.size0[a])
        ref = dispatch(net, T.p_imp, T.p_exp, tank(size), service=out, sensitivities=False).J
        x = Programme(H, False, True, cyclic=True).solve(net, out, T.p_imp, T.p_exp, et=capacity_kwh(size), pt=ELEMENT_KW[size])
        mine = float(T.p_imp @ x[:H] - T.p_exp @ x[H:2 * H])
        worst = max(worst, abs(ref - mine))
    return worst


def one_home(a, bodies, battery, days, v_tank=None):
    T = TankWorld31()
    tar = TARIFF[DEFAULT_TARIFF]
    hours = H if days is None else 24 * days
    cap = np.array([capacity_kwh(int(s)) for s in T.size0])
    pick = np.array([int(np.random.default_rng([SEED, int(c)]).integers(len(bodies))) for c in T.customers])
    mine = bodies[pick]
    alpha, beta = mine[a]
    others = np.delete(mine, a, axis=0)
    own = dict(eta=alpha ** -0.5, par=beta)
    kin = dict(eta=float(np.median(others[:, 0])) ** -0.5, par=float(np.median(others[:, 1])))
    size = int(T.size0[a])
    true = dict(eb=battery[0], pb=battery[1], et=cap[a], pt=ELEMENT_KW[size], eta=own["eta"], par=own["par"])
    p_imp, p_exp = T.p_imp, T.p_exp
    rows = []
    for t in YEARS:
        t0 = time.perf_counter()
        net = T.net(a, t)
        out_all = np.stack([T.service(b, t) + leak(T.loss(b, int(T.size0[b]), 0)) for b in range(T.n)])
        out = out_all[a]
        fc_net, fc_own, fc_kin = np.roll(net, 24), np.roll(out, 24), kin_outflow(out_all, cap, a)
        res = dict(home=int(T.customers[a]), year=t, measured=bool(T.measured[a]), alpha=float(alpha), beta=float(beta),
                   loss_per_day=float(T.loss(a, size, 0)), outflow_kwh=float(out[:hours].sum()))
        if v_tank is not None:                                   # the post hoc variant of section 24.6: the single planner only
            for name, model, fc_out in (("Jown", own, fc_own), ("Jkin", kin, fc_kin)):
                raw, flows, w, credit = roll_plan(Programme(HORIZON, True, True, model["eta"]), net, out, fc_net, fc_out,
                                                  p_imp, p_exp, true, model, hours, v_tank=v_tank)
                res[name] = raw - credit
            res.update(store_violation=float(w), seconds=time.perf_counter() - t0)
            rows.append(res)
            continue
        # S: the battery planned alone; the heater on controlled load
        s_raw, s_flows, w, s_credit = roll_plan(Programme(HORIZON, True, False, own["eta"]), net, None, fc_net, None,
                                                p_imp, p_exp, true, own, hours)
        s_bill = s_raw - s_credit
        cl = float(out[:hours].sum()) * tar["controlled_load_1"] + hours / 24 * tar["controlled_load_1_supply_per_day"]
        res.update(S=s_bill + cl, S_general=s_bill, S_controlled=cl)
        # B: the tank plans on what the battery leaves
        left = net[:hours] + true["par"] + s_flows[:, 0] - s_flows[:, 1]
        left_year = np.concatenate([left, net[hours:]])
        b_raw, b_flows, w2, b_credit = roll_plan(Programme(HORIZON, False, True), left_year, out, np.roll(left_year, 24),
                                                 fc_own, p_imp, p_exp, true, own, hours)
        res["B"] = b_raw - b_credit - s_credit          # the battery is the one of S and ends the year as it did there
        worst = max(w, w2)
        # J: one agent, by whose record it plans
        for name, model, fc_out in (("Jown", own, fc_own), ("Jkin", kin, fc_kin), ("Jkb", kin, fc_own)):
            raw, flows, w, credit = roll_plan(Programme(HORIZON, True, True, model["eta"]), net, out, fc_net, fc_out,
                                              p_imp, p_exp, true, model, hours)
            res[name] = raw - credit
            res[name + "_port_kwh"] = float(flows[:, 3].sum())
            res[name + "_export_kwh"] = float(np.clip(-flows[:, 4], 0, None).sum())
            worst = max(worst, w)
        # D: both bodies, the whole period known
        x = Programme(hours, True, True, own["eta"], cyclic=True).solve(net[:hours] + true["par"], out[:hours], p_imp[:hours],
                                                                      p_exp[:hours], true["eb"], true["pb"], true["et"], true["pt"])
        res["D"] = float(p_imp[:hours] @ x[:hours] - p_exp[:hours] @ x[hours:2 * hours])
        res.update(store_violation=float(worst), seconds=time.perf_counter() - t0)
        rows.append(res)
    return rows


def summarise(rows, tar, days):
    homes = sorted({r["home"] for r in rows})
    scale = 1.0 if days is None else 365.0 / days
    per = {k: np.array([np.mean([r[k] for r in rows if r["home"] == h]) for h in homes]) * scale for k in ARMS}
    rng = np.random.default_rng(SEED)
    pick = rng.integers(0, len(homes), size=(DRAWS, len(homes)))
    supply = 365.0 * tar["supply_per_day"]

    def stat(v):
        bs = v[pick].mean(axis=1)
        return dict(mean=float(v.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                    median=float(np.median(v)), q25=float(np.quantile(v, .25)), q75=float(np.quantile(v, .75)),
                    positive=int((v > 0).sum()), homes=len(v))

    total_s = per["S"] + supply
    out = dict(homes=len(homes), home_years=len(rows), general_supply_charge=supply,
               bills={k: stat(per[k] + supply) for k in ARMS}, contrasts={})
    for a, b, name in CONTRASTS:
        d = per[a] - per[b]
        s = stat(d)
        share = d / total_s
        s.update(percent_of_bill_S=float(100 * d.mean() / total_s.mean()),
                 percent_lo=float(100 * np.percentile(d[pick].mean(axis=1) / total_s[pick].mean(axis=1), 2.5)),
                 percent_hi=float(100 * np.percentile(d[pick].mean(axis=1) / total_s[pick].mean(axis=1), 97.5)),
                 median_percent_of_own_bill=float(100 * np.median(share)))
        out["contrasts"][f"{name}:{a}_minus_{b}"] = s
    measured = np.array([any(r["measured"] for r in rows if r["home"] == h) for h in homes])
    d = per["Jkin"] - per["Jown"]
    out["kin_for_both_by_tank_record"] = dict(measured=dict(homes=int(measured.sum()), mean=float(d[measured].mean())),
                                              not_measured=dict(homes=int((~measured).sum()),
                                                                mean=float(d[~measured].mean()) if (~measured).any() else None))
    below = [r for r in rows if min(r[k] for k in ONE_METER) < r["D"] - 0.5]
    out["checks"] = dict(worst_store_violation_kwh=float(max(r["store_violation"] for r in rows)),
                         home_years_below_ceiling=len(below),
                         largest_shortfall_below_ceiling=float(max((r["D"] - min(r[k] for k in ONE_METER) for r in rows))))
    return out


def beside_record(rows, tar, days):
    """The single planner scored again (post hoc), beside the arrangements of the run of record."""
    homes = sorted({r["home"] for r in rows})
    new = {k: np.array([np.mean([r[k] for r in rows if r["home"] == h]) for h in homes]) for k in ("Jown", "Jkin")}
    out = dict(homes=len(homes), home_years=len(rows), worst_store_violation_kwh=float(max(r["store_violation"] for r in rows)))
    if days is not None:
        return out
    with (RUNS / "x50_two_bodies" / "home_years.csv").open(newline="", encoding="utf-8") as f:
        record = list(csv.DictReader(f))
    old = {k: np.array([np.mean([float(r[k]) for r in record if int(r["home"]) == h]) for h in homes]) for k in ARMS}
    rng = np.random.default_rng(SEED)
    pick = rng.integers(0, len(homes), size=(DRAWS, len(homes)))
    total_s = old["S"] + 365.0 * tar["supply_per_day"]

    def stat(v):
        bs = v[pick].mean(axis=1)
        return dict(mean=float(v.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                    positive=int((v > 0).sum()), percent_of_bill_S=float(100 * v.mean() / total_s.mean()))

    out["bill_Jown"] = float(new["Jown"].mean() + 365.0 * tar["supply_per_day"])
    out["contrasts"] = {"stake:S_minus_Jown": stat(old["S"] - new["Jown"]),
                        "coordination:B_minus_Jown": stat(old["B"] - new["Jown"]),
                        "foresight:Jown_minus_D": stat(new["Jown"] - old["D"]),
                        "kin_for_both:Jkin_minus_Jown": stat(new["Jkin"] - new["Jown"]),
                        "against_record:Jown_minus_record_Jown": stat(new["Jown"] - old["Jown"])}
    out["home_years_below_ceiling"] = int(sum(1 for r in rows for q in record
                                              if int(q["home"]) == r["home"] and int(q["year"]) == r["year"]
                                              and min(r["Jown"], r["Jkin"]) < float(q["D"]) - 0.5))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bodies", type=Path, required=True, help="series_e17.csv of E17")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--homes", type=int, default=None, help="the first N homes only (a trial)")
    ap.add_argument("--days", type=int, default=None, help="the first N days only (a trial)")
    ap.add_argument("--battery", type=float, nargs=2, default=(7.0, 3.5), metavar=("KWH", "KW"))
    ap.add_argument("--run", default="x50_two_bodies")
    ap.add_argument("--tank-value", choices=("off_peak", "feed_in"), default="off_peak",
                    help="post hoc (section 24.6): what the single planner counts heat left at its horizon as worth; "
                         "feed_in scores the single planner again and sets it beside the run of record")
    a = ap.parse_args()
    if TARIFF[DEFAULT_TARIFF].get("peak") is None or DEFAULT_TARIFF != "nsw_tou_2026":
        raise SystemExit("the time-of-use tariff is not in force: unset FLEET_VARIANT")
    bodies = home_bodies(a.bodies)
    T = TankWorld31()
    pick = np.array([int(np.random.default_rng([SEED, int(c)]).integers(len(bodies))) for c in T.customers])
    gap = checks(T, bodies[pick], a.battery)
    print(f"homes {T.n}, measured {int(T.measured.sum())}, ACT bodies {len(bodies)}; year programme against "
          f"x02_dispatch: largest difference A${gap:.2e}", flush=True)
    if gap > 1e-5:
        raise SystemExit("the year programme does not return the reference solver's bills: nothing scored")
    todo = range(T.n if a.homes is None else a.homes)
    v_tank = None if a.tank_value == "off_peak" else float(T.p_exp.max())
    if v_tank is not None and a.run == "x50_two_bodies":
        raise SystemExit("the post hoc variant needs a run name of its own")
    t0 = time.perf_counter()
    done = Parallel(n_jobs=a.jobs, verbose=5)(delayed(one_home)(i, bodies, tuple(a.battery), a.days, v_tank) for i in todo)
    rows = [r for home in done for r in home]
    out = RUNS / a.run
    out.mkdir(parents=True, exist_ok=True)
    with (out / "home_years.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if v_tank is not None:
        s = beside_record(rows, TARIFF[DEFAULT_TARIFF], a.days)
        s.update(protocol="analysis/WORLD_SPEC.md section 24.6 (post hoc)", tank_value_at_horizon=v_tank,
                 battery_kwh_kw=list(a.battery), days=a.days, seconds=time.perf_counter() - t0)
        (out / "summary.json").write_text(json.dumps(s, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(s, indent=1), flush=True)
        return
    s = summarise(rows, TARIFF[DEFAULT_TARIFF], a.days)
    s.update(protocol="analysis/WORLD_SPEC.md section 24", battery_kwh_kw=list(a.battery), horizon_hours=HORIZON,
             days=a.days, year_programme_against_reference=gap, seconds=time.perf_counter() - t0,
             bodies=dict(alpha_median=float(np.median(bodies[pick][:, 0])), beta_kw_median=float(np.median(bodies[pick][:, 1]))))
    (out / "summary.json").write_text(json.dumps(s, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(s["checks"], indent=1), flush=True)
    if a.days is None and a.homes is None:
        print(json.dumps({k: v for k, v in s.items() if k in ("bills", "contrasts")}, indent=1))


if __name__ == "__main__":
    main()
