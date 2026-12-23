"""E24: descriptions of the stored E21 forecasts and E22 bills. WORLD_SPEC section 30.

Post hoc. Every quantity had been looked at before these definitions were written.
Nothing is fitted and no forecast is scored; E21 and E22 are read only.

Usage: python e24_reread.py PROJECT_ROOT
       python e24_reread.py --self-test      (synthetic, opens no file)
"""
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from e13_core import connect
from e21_clean import Month, act_months, interval, read_eia, select, summarize, to_json

SEED, DRAWS = 20261222, 2000
KNOWN = {
    "e21/results.json": "986621b048217636e313e7c42183d8bc664fdf7eaa5a826f97028d05befd43d0",
    "e22/results.json": "ff166427eab2a4d98b48e5bffeadbeaa5e4b2cf3b4ef6e04762f13ed92c97914",
    "e22/pairs.csv": "cb537372e5bd940704346d07558168a0959610ee4cbc0bb9fbdc2eefbcb5088c",
}
MONTHLY = ("e21/main_li.csv", "e21/main_ps.csv", "e21/main_act.csv")
LATE = {"li": 12, "ps": 12, "act": 6}
LIMITS = {"none": (-math.inf, math.inf), "0-1.2": (0., 1.2), "0.2-1.05": (.2, 1.05)}
BANDS = {"1": (1, 1), "2": (2, 2), "1-2": (1, 2), "3-5": (3, 5), "6-11": (6, 11), "12+": (12, 10**6)}
PANEL = {"1": (1, 1), "2": (2, 2), "3-5": (3, 5), "6-11": (6, 11), "12-35": (12, 35)}


def close(a, b, what):
    if not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9):
        raise SystemExit(f"Not reproduced, nothing written: {what}: {a} against {b}")


def forecasts(path):
    text, flags = ("key",), ("fallback", "trained")
    with path.open(encoding="utf-8", newline="") as src:
        rows = list(csv.DictReader(src))
    out = []
    for r in rows:
        row = {k: v if k in text else v == "True" if k in flags else (float(v) if v != "" else None)
               for k, v in r.items()}
        row["n"] = int(row["n"])
        out.append(row)
    return out


# ------------------------------------------------------------------------------------------- 30.2
def iqr(z, axis=None):
    q3, q1 = np.percentile(z, [75, 25], axis=axis)
    return q3 - q1


def ratios(units, need):
    """(D + dS)/C over a site's months of positive intake, in time order."""
    rows = {k: np.array([m.x / m.c for m in months if m.c > 0]) for k, months in units.items()}
    return {k: r for k, r in rows.items() if len(r) >= need}


def spread(units, need, rng):
    rows = list(ratios(units, need).values())
    med = np.array([np.median(r) for r in rows])
    own = np.array([iqr(r) for r in rows])
    halves = np.array([(np.median(r[:len(r) // 2]), np.median(r[len(r) // 2:])) for r in rows])
    pick = rng.integers(len(rows), size=(DRAWS, len(rows)))
    rank = np.array([spearmanr(*halves[i].T).statistic for i in pick])
    return dict(sites=len(rows), months=int(sum(map(len, rows))), at_least=need,
                between=float(iqr(med)), between_ci=interval(iqr(med[pick], axis=1)),
                within=float(np.median(own)), within_ci=interval(np.median(own[pick], axis=1)),
                sites_steadier_than_between=int((own < iqr(med)).sum()),
                halves=float(spearmanr(*halves.T).statistic), halves_ci=interval(rank))


def shares(families, limits):
    """Equal weight per site, then per month within a site. E21's decomposition, with optional limits."""
    parts = []
    for units in families:
        rows = [np.clip(r, *limits) for r in ratios(units, 2).values()]
        means, inside = np.array([r.mean() for r in rows]), np.array([r.var() for r in rows])
        parts.append((len(rows), means.mean(), means.var(), inside.mean()))
    n, mean, between, within = np.array(parts).T
    grand = np.average(mean, weights=n)
    v = np.array([np.average((mean - grand) ** 2, weights=n), np.average(between, weights=n),
                  np.average(within, weights=n)])
    return dict(sites=int(n.sum()), shares=(v / v.sum()).tolist())


# --------------------------------------------------------------------------------------- 30.3, 30.4
def band(rows, limits):
    return [r for r in rows if limits[0] <= r["n"] <= limits[1]]


def by_site(rows, names):
    keys, idx = np.unique([r["key"] for r in rows], return_inverse=True)
    total = np.bincount(idx, weights=[r["c"] for r in rows])
    return keys, total, {k: np.bincount(idx, weights=[abs(r[k] - r["c"]) for r in rows]) for k in names}


def better_share(rows, rng):
    _, total, e = by_site(rows, ("own", "kin"))
    win = (e["own"] < e["kin"])[total > 0]
    pick = rng.integers(len(win), size=(DRAWS, len(win)))
    return dict(sites=len(win), own_better=int(win.sum()), share=float(win.mean()),
                ci=interval(win[pick].mean(axis=1)))


def concentration(rows):
    _, _, e = by_site(rows, ("own", "shrink"))
    gain = np.sort(e["own"] - e["shrink"])[::-1]
    run = np.cumsum(gain) / gain.sum()
    return dict(sites=len(gain), net_mwh=float(gain.sum()), sites_for_half=int(np.argmax(run >= .5)) + 1,
                top5_share=float(run[min(4, len(run) - 1)]))


def fixed_group(rows):
    """The sites E21 follows from the second to the thirty-sixth record (balanced36)."""
    seen = Counter(r["key"] for r in rows if 1 <= r["n"] < 36)
    return [r for r in rows if 1 <= r["n"] < 36 and seen[r["key"]] == 35]


# ------------------------------------------------------------------------------------------- 30.5
def nearness(pairs, rng):
    v = {k: np.array([float(p[k]) for p in pairs]) for k in pairs[0] if k not in ("act", "status")}
    off = {p: {s: v[f"{s}_{p}"] - v[f"known_{p}"] for s in ("own", "kin")} for p in ("alpha", "beta")}
    near = {p: np.abs(off[p]["own"]) < np.abs(off[p]["kin"]) for p in off}
    lower_error = v["own_abs_kwh"] < v["kin_abs_kwh"]
    bill = v["own_bill_aud"] - v["kin_bill_aud"]
    groups = {"both": near["alpha"] & near["beta"], "alpha_only": near["alpha"] & ~near["beta"],
              "beta_only": ~near["alpha"] & near["beta"], "neither": ~near["alpha"] & ~near["beta"]}
    table = {}
    for name, member in groups.items():
        d = bill[member & lower_error]
        pick = rng.integers(len(d), size=(DRAWS, len(d)))
        table[name] = dict(pairs=len(d), bill_lower=int((d < 0).sum()), bill_higher=int((d > 0).sum()),
                           mean=float(d.mean()), ci=interval(d[pick].mean(axis=1)))
    reversal = lower_error & (bill > 0)
    kin, known, own = (v[f"{s}_bill_aud"] for s in ("kin", "known", "own"))
    pick = rng.integers(len(kin), size=(DRAWS, len(kin)))

    def of_bill(other):
        gap = kin - other
        return dict(aud=float(gap.mean()), percent=float(100 * gap.mean() / kin.mean()),
                    percent_ci=interval(100 * gap[pick].mean(axis=1) / kin[pick].mean(axis=1)))

    return dict(pairs=len(pairs), lower_error=int(lower_error.sum()), reversals=int(reversal.sum()),
                reversals_some_farther=int((reversal & ~groups["both"]).sum()), groups=table,
                alpha_nearer=int(near["alpha"].sum()), beta_nearer=int(near["beta"].sum()),
                error_correlation=float(np.corrcoef(off["alpha"]["own"], off["beta"]["own"])[0, 1]),
                known_saving=of_bill(known), own_saving=of_bill(own))


# --------------------------------------------------------------------------------------------- run
def run(project):
    base = project / "outputs/field_validation"
    out = base / "e24"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "results.json").exists():
        raise SystemExit("Existing E24 result: refusing to run.")
    sha = {name: hashlib.sha256((base / name).read_bytes()).hexdigest() for name in (*KNOWN, *MONTHLY)}
    for name, expected in KNOWN.items():
        if sha[name] != expected:
            raise SystemExit(f"Unexpected input {name}")
    main = json.loads((base / "e21/results.json").read_text(encoding="utf-8"))["runs"]["main"]
    paired = json.loads((base / "e22/results.json").read_text(encoding="utf-8"))["paired"]
    rng = np.random.default_rng(SEED)

    rows = {f: forecasts(base / f"e21/main_{f}.csv") for f in LATE}
    for f, table in rows.items():
        late = [r for r in table if r["n"] >= LATE[f]]
        kept = main[f]["late"]
        again = summarize(late, tuple(kept["rules"]), np.random.default_rng(0))
        for name, rule in kept["rules"].items():
            close(again["rules"][name]["pooled"], rule["pooled"], f"{f} {name}")
        close(again["rules"]["kin"]["losses"], kept["rules"]["kin"]["losses"], f"{f} wins")

    con = connect(project)
    con.execute("PRAGMA query_only=ON")
    units, _ = select(read_eia(con))
    con.close()
    paths = sorted((project / "data/external/act_nextgen").rglob("*-id_*.csv"))
    units["act"] = {p.stem.split("id_")[-1]: act_months(p) for p in paths}
    for f, desc in ((f, main[f]["description"]) for f in LATE):
        close(sum(map(len, units[f].values())), desc["months"], f"{f} eligible months")

    variance = {"us": {k: shares([units["li"], units["ps"]], v) for k, v in LIMITS.items()}}
    for a, b in zip(variance["us"]["none"]["shares"], main["variance"]["shares"]):
        close(a, b, "variance shares")
    for f in LATE:
        variance[f] = {k: shares([units[f]], v) for k, v in LIMITS.items()}

    li = [r for r in rows["li"] if r["n"] > 0]
    names = ("kin", "own", "shrink")
    bands = {k: summarize(band(li, v), names, rng, "kin") for k, v in BANDS.items()}
    cross = {}
    for f in ("li", "ps"):
        late = [r for r in rows[f] if r["n"] >= LATE[f] and r["other"] is not None]
        cross[f] = summarize(late, ("kin", "own", "other"), rng, "kin")
        close(cross[f]["rules"]["other"]["pooled"], main[f]["late_cross"]["rules"]["other"]["pooled"], f"{f} other")

    panel = fixed_group(li)
    close(len({r["key"] for r in panel}), main["li"]["balanced36"]["3-5"]["series"], "fixed group")

    with (base / "e22/pairs.csv").open(encoding="utf-8", newline="") as src:
        near = nearness(list(csv.DictReader(src)), rng)
    own = paired["contrasts"]["own_minus_kin"]
    close(near["reversals"], own["error_lower_bill_higher"], "reversals")
    close(near["lower_error"], own["mae_kwh_month"]["lower"], "smaller errors")
    close(-near["own_saving"]["aud"], own["bill_aud"]["value"], "bill difference")

    result = dict(protocol="WORLD_SPEC section 30, post hoc to E21 and E22, values seen beforehand",
                  seed=SEED, draws=DRAWS, inputs=sha,
                  spread={f: spread(units[f], LATE[f], rng) for f in LATE}, variance=variance,
                  against_peers=dict(bands=bands, cross=cross),
                  early_gain=concentration(band(li, BANDS["1-2"])),
                  own_better=dict(all={k: better_share(band(li, v), rng) for k, v in BANDS.items()},
                                  fixed={k: better_share(band(panel, v), rng) for k, v in PANEL.items()},
                                  fixed_sites=len({r["key"] for r in panel})),
                  parameters=near)
    payload = json.dumps(result, default=to_json, indent=2, allow_nan=False) + "\n"
    with (out / "results.json").open("x", encoding="utf-8") as f:
        f.write(payload)
    print("E24 complete", flush=True)


def self_test():
    rng = np.random.default_rng(0)
    meta = (1.,) + (0.,) * 7
    # Sites with constant, evenly spaced ratios: all spread lies between them and both halves agree.
    flat = {str(i): [Month(t, 10., 10 * r, 10 * r, 720, meta) for t in range(12)]
            for i, r in enumerate(np.linspace(.5, .9, 41))}
    s = spread(flat, 12, rng)
    np.testing.assert_allclose([s["between"], s["within"], s["halves"]], [.2, 0., 1.], atol=1e-12)
    assert s["sites"] == 41 and s["sites_steadier_than_between"] == 41
    np.testing.assert_allclose(shares([flat], LIMITS["none"])["shares"], [0, 1, 0], atol=1e-12)
    # Identical sites with varying months: nothing lies between them. A month without intake is ignored.
    same = {str(i): [Month(t, 10. * (t > 0), 5. + t % 2, 5. + t % 2, 720, meta) for t in range(13)] for i in range(9)}
    s = spread(same, 12, rng)
    assert s["between"] == 0 and s["within"] > 0 and s["months"] == 108
    np.testing.assert_allclose(shares([same], LIMITS["none"])["shares"], [0, 0, 1], atol=1e-12)
    # One extreme month carries the raw variance of a site and not the limited one.
    odd = {k: list(v) for k, v in flat.items()}
    odd["0"][3] = Month(3, .01, 5., 5., 720, meta)
    assert shares([odd], LIMITS["none"])["shares"][2] > .9 > .2 > shares([odd], LIMITS["0-1.2"])["shares"][2]
    rows = [dict(key=k, n=1, c=c, own=c + o, kin=c + q, shrink=c + w) for k, c, o, q, w in
            (("a", 10., 1., 2., 0.), ("b", 10., -3., 2., 1.), ("c", 0., 1., 0., 0.), ("d", 5., 0., 1., 1.))]
    b = better_share(rows, rng)
    assert (b["sites"], b["own_better"]) == (3, 2)
    c = concentration(rows)
    assert c["sites_for_half"] == 1 and math.isclose(c["net_mwh"], 3.)
    full = [dict(key="x", n=n) for n in range(40)] + [dict(key="y", n=n) for n in range(40) if n != 7]
    assert {r["key"] for r in fixed_group(full)} == {"x"} and len(fixed_group(full)) == 35
    base = dict(known_alpha=1.1, known_beta=.01, kin_alpha=1.2, kin_beta=.02, kin_abs_kwh=5., kin_bill_aud=100.,
                known_bill_aud=98., own_abs_kwh=1.)
    pairs = [dict(base, own_alpha=1.1, own_beta=.011, own_bill_aud=99.),
             dict(base, own_alpha=1.4, own_beta=.050, own_bill_aud=102.),
             dict(base, own_alpha=1.12, own_beta=.040, own_bill_aud=101.),
             dict(base, own_alpha=1.5, own_beta=.012, own_bill_aud=99.),
             dict(base, own_alpha=1.1, own_beta=.010, own_bill_aud=97., own_abs_kwh=9.)]
    q = nearness(pairs, rng)
    assert {k: g["pairs"] for k, g in q["groups"].items()} == dict(both=1, alpha_only=1, beta_only=1, neither=1)
    assert (q["lower_error"], q["reversals"], q["reversals_some_farther"]) == (4, 2, 2)
    assert math.isclose(q["known_saving"]["percent"], 2.) and math.isclose(q["own_saving"]["aud"], .4)
    json.dumps(q, default=to_json, allow_nan=False)
    print("E24 self-test passed")


if __name__ == "__main__":
    self_test() if sys.argv[1] == "--self-test" else run(Path(sys.argv[1]))
