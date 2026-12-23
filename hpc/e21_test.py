"""Synthetic checks for E21. The field data and saved scores are never opened."""
import json
import sqlite3
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from e21_clean import (Donors, Month, RULES, SEED, act_months, forecast, omit_flat_years, pooled_components, read_eia,
                       report, select, summarize, to_json)


def records(n=31):
    units = {}
    for f, count in (("li", 32), ("ps", 8), ("act", 9)):
        units[f] = {}
        for j in range(count):
            series = units[f][str(j)] = []
            for t in range(n):
                d = 20 + (j + t) % 13
                c = (1.1 + .003 * j) * d + 2
                meta = (2.0 + j, 1., 0., float(j % 2), 0., 0., 0., 0.)
                series.append(Month(t, c, d, d, 720, meta))
    return units


def test_filter():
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
    for j, code in enumerate(["A", None, "M", "AM", "M", "AM", "M", "M"]):
        date = f"{2019 + j}-01-01"
        con.execute("INSERT INTO core_eia860__scd_plants VALUES (1,?,?)", (date, code))
        if j >= 3:
            con.execute("INSERT INTO core_eia860__scd_generators VALUES (1,'BA',?,'existing',?,10)", (date, 2 + j))
        con.execute("INSERT INTO core_eia860__scd_generators_energy_storage VALUES (1,?,?,NULL,0,1,0,0,0,1)",
                    (date, "LIB" if j != 6 else "FLB"))
        con.execute("INSERT INTO core_eia923__monthly_energy_storage VALUES (1,'BA',?,10,-2,?)",
                    (date, "provisional" if j == 5 else "final"))
    source = read_eia(con)
    units, counts = select(source)
    assert [m.meta[0] for m in units["li"]["1"]] == [0., 5., 6.]
    assert counts["li_M"] == 2 and counts["li_AM"] == 1
    assert len(select(source, ("M",))[0]["li"]["1"]) == 2
    assert [m.meta[0] for m in select(source, lag=1)[0]["li"]["1"]] == [0., 0., 5., 7.]
    con.close()


def test_act():
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "synthetic.csv"
        tz = ZoneInfo("Australia/Sydney")
        start, end = (datetime(2025, m, 1, tzinfo=tz).timestamp() for m in [1, 3])
        time = np.arange(start, end + 300, 300)
        power = np.tile([-1., -1., -1., -1., 1., 1., 1., 1.], len(time) // 8 + 1)[:len(time)]
        power[time >= datetime(2025, 2, 1, tzinfo=tz).timestamp()] *= 2
        soc = np.cumsum(power / 12.)
        data = np.column_stack((time, np.ones(len(time)), np.zeros(len(time)), power, soc))
        np.savetxt(path, data, delimiter=",", header="original index,load power (kW),solar power (kW),battery power (kW),battery SoC (kWh)", comments="")
        rows = act_months(path)
        assert len(rows) == 2 and rows[0].meta[0] == 1. and rows[1].meta[0] == 2.
        assert rows[0].h == 744 and rows[1].h == 672


def test_forecasts():
    units = records()
    table, coverage = forecast(units)
    rng = np.random.default_rng(SEED)
    tabs = {}
    for family, rows in table.items():
        summary = report(family, units[family], rows, coverage[family], rng)
        tabs[family] = summary
        assert summary["late"]["rules"]["own"]["pooled"] < 1.e-8
        assert summary["late"]["rules"]["kin"]["pooled"] > 0
        assert summary["fixed_active"]["months"] == summary["late"]["months"]
        assert summary["late"]["trained"] > 0
        assert summary["late"]["months"] == len(rows)
        json.dumps(summary, default=to_json, allow_nan=False)
    assert abs(sum(pooled_components(tabs)["shares"]) - 1) < 1.e-10
    # Later labels and same-month outcomes must not alter a current prediction.
    for j in range(32):
        hist = units["li"][str(j)]
        hist[22] = hist[22]._replace(c=700.)
        hist[23] = hist[23]._replace(c=30., meta=(123.,) + (0.,) * 7)
    new, _ = forecast(units)
    for a, b in zip(table["li"], new["li"]):
        if a["t"] <= 22:
            assert all(a[k] == b[k] for k in (*RULES, "other", "r1", "r2", "r3", "r6", "r12"))
    assert any(a["global"] != b["global"] for a, b in zip(table["li"], new["li"]) if a["t"] > 22)
    # No implicit qualification using future record length.
    short, _ = forecast(records(20))
    for f in short:
        assert short[f] == [r for r in table[f] if r["t"] < 20]


def test_zero_and_cold():
    units = records()
    cold = units["li"]["cold"] = list(units["li"]["0"][15:])
    cold[0] = cold[0]._replace(c=0, x=0, d=0)
    rows = [r for r in forecast(units)[0]["li"] if r["key"] == "cold"]
    assert rows[0]["n"] == 0 and "own" not in rows[0]
    assert rows[1]["n"] == 1 and rows[1]["active"] == 0 and rows[1]["own"] == rows[1]["x"]
    assert rows[3]["n"] == 3 and rows[3]["active"] == 2
    assert not rows[3]["fallback"] and "a3" not in rows[3] and "r3" in rows[3]
    assert "a12" not in rows[12] and "a12" in rows[13]
    donors = Donors({str(i): ((1. + i / 10, 0.), (0.,) * 8) for i in range(4)})
    k, median, swap, n = donors.predict("0", (1.,) + (0.,) * 7, 10., 720)
    assert n == 3 and k == median == 12. and swap == 11.
    series = {"li": {"p": [cold[1]._replace(t=i) for i in range(14)]}}
    assert omit_flat_years(series)["li_removed_months"] == 12
    assert len(series["li"]["p"]) == 2


def test_totals():
    data = [dict(key=k, c=c, x=0, own=a, kin=b, donors=20) for k, c, a, b in
            (("a", 100., 105., 110.), ("b", 1., 1.2, 1.), ("c", 0., 2., 0.))]
    res = summarize(data, ("own", "kin"), np.random.default_rng(SEED))
    assert res["months"] == res["series"] == 3 and res["positive"] == 2
    assert abs(res["rules"]["own"]["pooled"] - 720 / 101) < 1.e-8
    assert res["rules"]["kin"]["wins"] == res["rules"]["kin"]["losses"] == 1
    assert res["rules"]["kin"]["delta"] > 0 > res["rules"]["kin"]["mean_delta"]
    json.dumps(res, default=to_json, allow_nan=False)


if __name__ == "__main__":
    for test in (test_filter, test_act, test_forecasts, test_zero_and_cold, test_totals):
        test()
        print(test.__name__, "OK")

