"""E25: descriptions of stored results behind the six figures. WORLD_SPEC section 31.

Post hoc. Nothing is fitted and no forecast is scored; the files of E11 to E24 are read only.

Usage: python e25_figures.py PROJECT_ROOT
       python e25_figures.py --self-test      (synthetic, opens no file)
"""
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from joblib import Parallel, delayed

import e22_link as e22                      # also puts the package's src/ on the path
from e13_core import connect
from e21_clean import act_months, read_eia, select, to_json
from e24_reread import LATE, by_site, close, fixed_group, forecasts, iqr, ratios
from scipy.stats import spearmanr
from x34_germany import daily_values, excel_date, slope, workbook
from x38_vehicles import DATES, measured_capacity

KNOWN = {
    "e21/results.json": "986621b048217636e313e7c42183d8bc664fdf7eaa5a826f97028d05befd43d0",
    "e21/main_li.csv": "3cec7b285fd4aa81fc324eebb3a3ba9f7a2d0c85ea44e93e2e256afa152ef2d8",
    "e21/main_ps.csv": "64e5864c3cfac6d67b5415deaa5db0e70d01328e6aa241897b8c8fb687c5f561",
    "e21/main_act.csv": "dbf86e994aa78f12fc433295d11783808f7722451bf61c8148f0afab72d91756",
    "e22/results.json": "ff166427eab2a4d98b48e5bffeadbeaa5e4b2cf3b4ef6e04762f13ed92c97914",
    "e22/pairs.csv": "cb537372e5bd940704346d07558168a0959610ee4cbc0bb9fbdc2eefbcb5088c",
    "e24/results.json": "0e79b2ef561359c3df8f66031b6fd7722825fb6b050b0d1d0c145e25a131fa71",
}
STATES = ("natural_earth/ne_50m_admin_1_states_provinces_lakes.geojson",
          "b92c3f709b691240f6320e5cd7fade78cedfa3b91ecff14cecd3de0616c764b9")
AXIS = (40., 110.)                          # percent, the range drawn in Fig. 2
AWAY = ("AK", "HI", "PR")
SOURCES = {"li": ("own", "kin", "other"), "ps": ("own", "kin", "other"), "act": ("own", "kin")}
JANUARY, FIRST, HOURS = 2, 72, 72           # E22's third period, its fourth to sixth day


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------------------------- 31.2, 31.3
def sites(units, family, stored):
    """Quartiles of each site's monthly ratios and the medians of both halves of its record, in percent."""
    # Scale to percent only after ranking: scaling the months first can break ties between medians.
    group = ratios(units, LATE[family])
    q = np.array([np.percentile(r, [25, 50, 75]) for r in group.values()])
    half = np.array([(np.median(r[:len(r) // 2]), np.median(r[len(r) // 2:])) for r in group.values()])
    close(iqr(q[:, 1]), stored["between"], f"{family} between sites")
    close(np.median(q[:, 2] - q[:, 0]), stored["within"], f"{family} within a site")
    close(spearmanr(*half.T).statistic, stored["halves"], f"{family} halves")
    q, half = 100 * q, 100 * half
    rows = [dict(family=family, key=key, months=len(r), q1=v[0], median=v[1], q3=v[2], first=h[0], second=h[1])
            for (key, r), v, h in zip(group.items(), q, half)]
    med = q[:, 1]
    off = (half.min(axis=1) < AXIS[0]) | (half.max(axis=1) > AXIS[1])
    return rows, dict(sites=len(rows), below=int((med < AXIS[0]).sum()), above=int((med > AXIS[1]).sum()),
                      halves_off=int(off.sum()), q25=float(np.percentile(med, 25)), median=float(np.median(med)),
                      q75=float(np.percentile(med, 75)))


def one_rating(rows, plate):
    """The homes that share the commonest nameplate, and the two nearest the quartiles of their medians."""
    rating, n = Counter(plate[r["key"]] for r in rows).most_common(1)[0]
    group = [r for r in rows if plate[r["key"]] == rating]
    med = np.array([r["median"] for r in group])
    q = np.percentile(med, [25, 75])
    whole = [r for r in group if r["months"] == 12]
    pick = [min(whole, key=lambda r: abs(r["median"] - v))["key"] for v in q]
    return [r["key"] for r in group], dict(
        capacity_kwh=rating[0], peak_kw=rating[1], homes=n, q25=q[0], q75=q[1], lowest=med.min(), highest=med.max(),
        within=float(np.median([r["q3"] - r["q1"] for r in group])), examples=pick)


def nameplate(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        r = next(csv.DictReader(src))
    return path.stem.split("id_")[-1], (float(r["battery capacity (kWh)"]), float(r["battery peak power (kW)"]))


# ------------------------------------------------------------------------------------- 31.4, 31.5
def errors(rows, family, stored):
    """Each site's error by source, in percent of its intake."""
    names = SOURCES[family]
    keys, total, e = by_site(rows, names)
    for k in names:
        rule = stored["late_cross" if k == "other" else "late"]["rules"][k]
        close(100 * e[k].sum() / total.sum(), rule["pooled"], f"{family} {k}")
    pos = total > 0
    out = [dict(family=family, key=key, intake=c, **{k: 100 * v / c for k, v in zip(names, vals)})
           for key, c, *vals in zip(keys[pos], total[pos], *(e[k][pos] for k in names))]
    own = np.array([r["own"] for r in out])
    kin = np.array([r["kin"] for r in out])
    close(int((own < kin).sum()), stored["late"]["rules"]["kin"]["losses"], f"{family} wins")
    above = {str(v): dict(sites=int((own > v).sum()), intake_share=float(total[pos][own > v].sum() / total.sum()))
             for v in (20, 50, 100)}
    return out, dict(sites=len(out), own_median=float(np.median(own)), kin_median=float(np.median(kin)), own_above=above)


def typical(rows, names, months, least):
    """The site nearest the median error of every source at once, in log distance."""
    e = {k: np.array([r[k] for r in rows]) for k in names}
    d = sum(np.log(np.maximum(v, 1e-9) / np.median(v)) ** 2 for v in e.values())
    return next(rows[i]["key"] for i in np.argsort(d, kind="stable") if months[rows[i]["key"]] >= least)


def curve(rows, last=35):
    out = []
    for n in range(1, last + 1):
        group = [r for r in rows if r["n"] == n]
        c = sum(r["c"] for r in group)
        out.append(dict(n=n, sites=len(group), **{k: 100 * sum(abs(r[k] - r["c"]) for r in group) / c
                                                  for k in ("own", "kin", "shrink")}))
    return out


def crossing(line):
    lower = [r["n"] for r in line if r["own"] < r["kin"]]
    return dict(own_lower=lower, not_lower=[r["n"] for r in line if r["n"] not in lower])


def peak(rows, line, names):
    """The largest single site-month behind the highest point of the curve after twelve records."""
    top = max((r for r in line if r["n"] >= 12), key=lambda r: r["own"])
    group = [r for r in rows if r["n"] == top["n"]]
    miss = [abs(r["own"] - r["c"]) for r in group]
    r = group[int(np.argmax(miss))]
    return dict(n=top["n"], error=top["own"], plant=names[r["key"]], key=r["key"],
                month=f"{int(r['t']) // 12}-{int(r['t']) % 12 + 1:02d}", intake=r["c"], delivered=r["d"],
                share=max(miss) / sum(miss))


# ------------------------------------------------------------------------------------------- 31.6
def side(rows):
    """How far each asset fell, how far the borrowed rate said it would, and on which side it ended."""
    fell = np.array([r["start"] - r["outcome"] for r in rows])
    said = np.array([r["start"] - r["peer"] for r in rows])
    return dict(assets=len(rows), fell=float(fell.mean()), fell_least=float(fell.min()), fell_most=float(fell.max()),
                forecast_fall=float(said.mean()), below_forecast=int((fell > said).sum()))


def vans(project):
    base = project / "outputs/field_validation/e12"
    stored = json.loads((base / "vehicles.json").read_text(encoding="utf-8"))["errors_kwh"]
    sealed = {r["vehicle"]: r for r in read(project / "data/derived/field_validation/e12/sealed_vehicles.csv")}
    table = measured_capacity(project / "data/external/e12/dtu/Thingvad_2021.pdf", range(6))
    rows = []
    for name, y in sorted(table.items()):
        f = sealed[name]
        close(y[1], float(f["hold"]), f"{name} second test")
        rows.append(dict(group="van", asset=name, start_date=DATES[1].isoformat(), end_date=DATES[-1].isoformat(),
                         start=y[1], outcome=y[5], hold=float(f["hold"]), own=float(f["own"]), peer=float(f["german"]),
                         **{d.isoformat(): v for d, v in zip(DATES, y)}))
    for k, s in (("hold", "hold"), ("own", "own"), ("peer", "german")):
        close(np.mean([abs(r[k] - r["outcome"]) for r in rows]), stored[s]["mean"], f"vans {k}")
    return rows


def germany(project):
    raw = project / "data/external/de_figgener"
    stored = {r["site"]: r for r in read(project / "outputs/field_validation/e11/field/de_figgener/last_test_devices.csv")}
    with ZipFile(raw / "12091223/Metadata_and_Code.zip") as z:
        member = next(x for x in z.namelist() if x.endswith("Metadata_Systems.xlsx"))
        nominal = {int(r["A"]): r["B"] for r in workbook(BytesIO(z.read(member)))["Metadata"][1:]}
    tests = {i: [] for i in nominal}
    source = next((raw / "s41560-024-01620-9").glob("*MOESM2_ESM.xlsx"))
    for r in workbook(source, select={"Fig 8 a)-d)"})["Fig 8 a)-d)"][1:]:
        if all(isinstance(r.get(k), (int, float)) for k in ("A", "B", "D")):
            i = int(r["B"])
            tests[i].append((excel_date(r["A"]), 100 * r["D"] / nominal[i]))
    days = {i: daily_values(v) for i, v in tests.items()}
    rows = []
    for i, history in days.items():
        if len(history) < 3:
            continue
        (start, level), (end, y) = history[-2:]
        others = [[r for r in v if r[0] < start] for j, v in days.items() if j != i]
        rates = [slope(v) for v in others if len(v) >= 2]
        if not rates:
            continue
        n = (end - start).days
        rows.append(dict(group="german", asset=str(i), start_date=start.isoformat(), end_date=end.isoformat(), start=level,
                         outcome=y, hold=level, own=level + n * slope(history[:-1]), peer=level + n * np.mean(rates)))
    if {r["asset"] for r in rows} != stored.keys():
        raise SystemExit("Not reproduced, nothing written: the German systems")
    for r in rows:
        for k, s in (("hold", "hold_error_pp"), ("own", "own_error_pp"), ("peer", "donor_error_pp")):
            close(abs(r[k] - r["outcome"]), float(stored[r["asset"]][s]), f"German {r['asset']} {k}")
    dates = sorted(d for v in days.values() for d, _ in v)
    return rows, dict(systems=sum(bool(v) for v in days.values()), first=dates[0].isoformat(), last=dates[-1].isoformat())


# ------------------------------------------------------------------------------------------- 31.7
def nearest_pair(pairs):
    v = [np.array([float(p[a]) - float(p[b]) for p in pairs]) for a, b in
         (("own_mae_kwh", "kin_mae_kwh"), ("own_bill_aud", "kin_bill_aud"), ("kin_bill_aud", "known_bill_aud"))]
    return int(np.argmin(sum(((x - x.mean()) / x.std()) ** 2 for x in v)))


def stored_energy(flows, eta, size=7.):
    x, out = 0., []
    for charge, discharge in flows[:, :2]:
        x = min(max(x + eta * charge - discharge / eta, 0.), size)
        out.append(x)
    return np.array(out)


def replay(rec, arm):
    world = e22.TankWorld31()
    a = int(np.flatnonzero(world.customers == int(float(rec["home"])))[0])
    size = int(world.size0[a])
    net, out = world.net(a, 0), world.service(a, 0) + e22.leak(world.loss(a, size, 0))
    models = {k: dict(eta=float(rec[k + "_alpha"]) ** -.5, par=float(rec[k + "_beta"])) for k in (arm, "known")}
    truth = dict(eb=7., pb=3.5, et=e22.capacity_kwh(size), pt=e22.ELEMENT_KW[size], **models["known"])
    prog = e22.Programme(e22.HORIZON, True, True, models[arm]["eta"])
    bill = len(e22.STARTS) * e22.DAYS * e22.TARIFF[e22.DEFAULT_TARIFF]["supply_per_day"]
    kept = None
    for i, start in enumerate(e22.STARTS):
        window = e22.interval(net, out, world.p_imp, world.p_exp, start, e22.HOURS)
        raw, flows, _, credit = e22.roll_plan(prog, *window, truth, models[arm], e22.HOURS)
        bill += raw - credit
        if i == JANUARY:
            kept = stored_energy(flows, truth["eta"]), window[4][:e22.HOURS]
    if abs(bill - float(rec[arm + "_bill_aud"])) > 1e-6:
        raise SystemExit(f"Not reproduced, nothing written: the bill of {arm}")
    return kept


# ------------------------------------------------------------------------------------------- 31.8
def outline(path):
    """The contiguous states as rings of longitude and latitude."""
    if sha(path) != STATES[1]:
        raise SystemExit("Unexpected outline of the states")
    rings = []
    for f in json.loads(path.read_text(encoding="utf-8"))["features"]:
        p, g = f["properties"], f["geometry"]
        if p.get("adm0_a3") != "USA" or p.get("postal") in AWAY:
            continue
        for polygon in g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]:
            rings.append([[round(x, 3), round(y, 3)] for x, y, *_ in polygon[0]])
    return rings


def places(units, capacity, info):
    rows = []
    for f, mover in (("li", "BA"), ("ps", "PS")):
        for key, months in sorted(units[f].items()):
            history = capacity.get((int(key), mover), {})
            state, lat, lon = info.get(key, (None,) * 3)
            rows.append(dict(family=f, key=key, state=state, lat=lat, lon=lon, mw=history[max(history)][0] if history else None,
                             first=months[0].t, last=months[-1].t,
                             drawn=bool(state and state not in AWAY and lat is not None and lon is not None)))
    return rows


# --------------------------------------------------------------------------------------------- run
def run(project):
    base = project / "outputs/field_validation"
    out = base / "e25"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "results.json").exists():
        raise SystemExit("Existing E25 result: refusing to run.")
    for name, expected in KNOWN.items():
        if sha(base / name) != expected:
            raise SystemExit(f"Unexpected input {name}")
    main = json.loads((base / "e21/results.json").read_text(encoding="utf-8"))["runs"]["main"]
    e24 = json.loads((base / "e24/results.json").read_text(encoding="utf-8"))

    con = connect(project)
    con.execute("PRAGMA query_only=ON")
    data = read_eia(con)
    info = {str(p): (state, lat, lon) for p, state, lat, lon in con.execute(
        "SELECT plant_id_eia, state, latitude, longitude FROM core_eia__entity_plants")}
    names = {str(p): name for p, name in con.execute("SELECT plant_id_eia, plant_name_eia FROM core_eia__entity_plants")}
    con.close()
    units, _ = select(data)
    paths = sorted((project / "data/external/act_nextgen").rglob("*-id_*.csv"))
    units["act"] = {p.stem.split("id_")[-1]: m for p, m in zip(paths, Parallel(n_jobs=8)(delayed(act_months)(p) for p in paths))}
    for f in LATE:
        close(sum(map(len, units[f].values())), main[f]["description"]["months"], f"{f} eligible months")

    tables, result = {}, dict(protocol="WORLD_SPEC section 31, post hoc; only the side of the German errors was not seen beforehand",
                              inputs=KNOWN, axis=AXIS)
    spread = {f: sites(units[f], f, e24["spread"][f]) for f in LATE}
    tables["sites"] = [r for f in LATE for r in spread[f][0]]
    result["ratios"] = {f: spread[f][1] for f in LATE}
    group, result["one_rating"] = one_rating(spread["act"][0], dict(map(nameplate, paths)))
    for r in tables["sites"]:
        r["same_rating"] = r["family"] == "act" and r["key"] in group
    tables["homes"] = [dict(key=k, t=m.t, c=m.c, x=m.x, h=m.h) for k in result["one_rating"]["examples"] for m in units["act"][k]]

    monthly = {f: forecasts(base / f"e21/main_{f}.csv") for f in LATE}
    late = {f: [r for r in rows if r["n"] >= LATE[f]] for f, rows in monthly.items()}
    err = {f: errors(late[f], f, main[f]) for f in LATE}
    tables["errors"] = [r for f in LATE for r in err[f][0]]
    result["errors"] = {f: err[f][1] for f in LATE}
    example = typical(err["li"][0], SOURCES["li"], Counter(r["key"] for r in late["li"]), 36)
    one = sorted((r for r in late["li"] if r["key"] == example), key=lambda r: r["t"])
    tables["plant"] = [{k: r[k] for k in ("t", "c", "x", "own", "kin", "other")} for r in one]

    known = [r for r in monthly["li"] if r["n"] > 0]
    panel = fixed_group(known)
    lines = {"all": curve(known), "fixed": curve(panel)}
    tables["curves"] = [dict(group=g, **r) for g, line in lines.items() for r in line]
    result["curves"] = dict(fixed_sites=len({r["key"] for r in panel}), **{g: crossing(line) for g, line in lines.items()},
                            peak=peak(known, lines["all"], names))

    van, (german, cover) = vans(project), germany(project)
    tables["capacity"] = van + german
    result["capacity"] = dict(vans=side(van), german=side(german), german_tests=cover)

    pairs = read(base / "e22/pairs.csv")
    rec = pairs[nearest_pair(pairs)]
    arms = ("kin", "own", "blend", "known")
    kept = dict(zip(arms, Parallel(n_jobs=4)(delayed(replay)(rec, a) for a in arms)))
    part = slice(FIRST, FIRST + HOURS)
    tables["schedule"] = [dict(hour=i, price=p, **{a: kept[a][0][part][i] for a in arms}) for i, p in enumerate(kept["kin"][1][part])]
    result["household"] = dict(home=int(float(rec["home"])), act=rec["act"], first_hour=FIRST, period="January",
                               largest_gap_kwh=float(max(max(r[a] for a in ("kin", "own", "known")) - min(r[a] for a in ("kin", "own", "known"))
                                                         for r in tables["schedule"])))

    tables["plants"] = places(units, data[3], info)
    where = next(r for r in tables["plants"] if r["family"] == "li" and r["key"] == example)
    result["plant"] = dict(key=example, name=names[example], state=where["state"], mw=where["mw"], months=len(one))
    result["map"] = {f: dict(series=len(g), drawn=sum(r["drawn"] for r in g), away=sum(r["state"] in AWAY and r["lat"] is not None for r in g),
                             nowhere=sum(r["lat"] is None for r in g), first=min(r["first"] for r in g), last=max(r["last"] for r in g))
                     for f in ("li", "ps") for g in [[r for r in tables["plants"] if r["family"] == f]]}
    t = [m.t for rows in units["act"].values() for m in rows]
    result["map"]["act"] = dict(series=len(units["act"]), first=min(t), last=max(t))

    states = outline(project / "data/external" / STATES[0])
    for name, rows in tables.items():
        write(out / f"{name}.csv", rows)
    (out / "states.json").write_text(json.dumps(states, separators=(",", ":")) + "\n", encoding="utf-8")
    result["files"] = {p.name: sha(p) for p in sorted(out.glob("*.csv")) + [out / "states.json"]}
    payload = json.dumps(result, default=to_json, indent=2, allow_nan=False) + "\n"
    with (out / "results.json").open("x", encoding="utf-8") as f:
        f.write(payload)
    print(payload)
    print("E25 complete", flush=True)


def self_test():
    plate = {"a": (1., 2.), "b": (1., 2.), "c": (1., 2.), "d": (9., 9.)}
    rows = [dict(key=k, median=m, q1=m - 1, q3=m + 1, months=n) for k, m, n in (("a", 80., 12), ("b", 90., 12), ("c", 91., 6), ("d", 10., 12))]
    keys, r = one_rating(rows, plate)
    assert keys == ["a", "b", "c"] and r["homes"] == 3 and r["examples"] == ["a", "b"] and r["within"] == 2
    # Errors against a constant meter: one record misses by 5 of 10, later ones by 1 of 10.
    meter = [dict(key=str(i), n=n, t=n, c=10., d=9., own=15. if n == 1 else 11., kin=12., shrink=11.) for i in range(3) for n in range(1, 36)]
    line = curve(meter)
    assert [v["own"] for v in line[:2]] == [50., 10.] and line[0]["sites"] == 3
    assert crossing(line)["not_lower"] == [1]
    meter.append(dict(key="odd", n=20, t=24001, c=100., d=0., own=0., kin=0., shrink=0.))
    top = peak(meter, curve(meter), {str(i): "p" for i in range(3)} | {"odd": "q"})
    assert (top["n"], top["plant"], top["month"]) == (20, "q", "2000-02") and math.isclose(top["share"], 100 / 103)
    err = [dict(key=k, own=a, kin=b) for k, a, b in (("x", 1., 2.), ("y", 3., 6.), ("z", 9., 18.))]
    assert typical(err, ("own", "kin"), dict(x=40, y=40, z=40), 36) == "y"
    assert typical(err, ("own", "kin"), dict(x=40, y=1, z=1), 36) == "x"
    s = side([dict(start=10., outcome=8., peer=9.), dict(start=10., outcome=9.5, peer=9.)])
    assert (s["fell"], s["forecast_fall"], s["below_forecast"]) == (1.25, 1., 1)
    np.testing.assert_allclose(stored_energy(np.array([[2., 0.], [0., .9], [9., 0.]]), .9), [1.8, .8, 7.])
    base = dict(own_mae_kwh=1., kin_mae_kwh=2., own_bill_aud=9., kin_bill_aud=10., known_bill_aud=8.)
    assert nearest_pair([dict(base, own_mae_kwh=0., own_bill_aud=8., known_bill_aud=7.), base,
                         dict(base, own_mae_kwh=2., own_bill_aud=10., known_bill_aud=9.)]) == 1
    print("E25 self-test passed")


if __name__ == "__main__":
    self_test() if sys.argv[1] == "--self-test" else run(Path(sys.argv[1]))
