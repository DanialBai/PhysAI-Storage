#!/usr/bin/env python3
"""X03 --- the monthly billing record, read into annual panels.

SOURCE
    Ausgrid "Solar home monthly data 2007 to 2014": monthly energy by network
    billing rate type for 2,657 solar homes and 4,064 non-solar homes, with a
    workbook of site attributes. Customers 1-300 of the solar file are the
    homes of the half-hourly release.

    Ausgrid's own note: consumption is "monthly binning of quarterly
    consumption amounts based on average daily consumption". Monthly values
    are therefore smoothed within a quarter. Everything here is aggregated to
    CALENDAR YEARS, where that binning no longer matters.

RATE TYPES (from the workbook's Notes sheet)
    SC            block tariff consumption
    PK, SH, OP    time-of-use peak, shoulder, off-peak consumption
    LVP, LVS      an older time-of-use pair, treated as peak and shoulder
    OP1, OP2      controlled load 1 and 2 (off-peak hot water)
    PGR SGR OGR   gross generation, by time-of-use period, one feed-in scheme
    PGG SGG OGG   gross generation, the other feed-in scheme
    <type> DAY    billed days in the month for that tariff

WHAT THIS WRITES
    data/derived/monthly_panels.npz
        years                    2007..2014
        solar_id, nonsolar_id    customer identifiers
        gen, cl, use             (customer, year) annual kWh, NaN if incomplete
                                 for the solar homes
        ns_cl, ns_use            the same for the non-solar homes
        gen_months, ...          months with a record in that year
        capacity_kw, postcode    solar site attributes
        first_gen                first month with generation, as year*12+month0
    data/derived/monthly_summary.json

A year counts as complete for a quantity when all twelve months carry a
record for it. Generation before the first generating month does not exist,
so the first calendar year of a system is usually incomplete and is dropped.

Run:  conda run --no-capture-output -n fleet python src/x03_monthly.py
"""
from __future__ import annotations

import csv
import json
import re
import sys
import zipfile
from xml.etree import ElementTree as ET

import numpy as np

from xcommon import DERIVED, RAW

MONTHLY = RAW / "monthly"
SOLAR = MONTHLY / "SolarMonthlyData_2657Custs.csv"
NONSOLAR = MONTHLY / "NonSolarMonthlyData_4064Custs.csv"
NOTES = MONTHLY / "Solar Monthly Data Notes.xlsx"
YEARS = np.arange(2007, 2015)
GEN = {"PGR", "SGR", "OGR", "PGG", "SGG", "OGG"}
CL = {"OP1", "OP2"}
USE = {"SC", "PK", "SH", "OP", "LVP", "LVS"}
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


# ------------------------------------------------------------------ workbook
def xlsx_sheets(path):
    """Sheet name -> list of rows (lists of cell values), standard library only."""
    z = zipfile.ZipFile(path)
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        root = ET.fromstring(z.read("xl/sharedStrings.xml"))
        for si in root.iter(f"{NS}si"):
            shared.append("".join(t.text or "" for t in si.iter(f"{NS}t")))
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    names = [s.get("name") for s in wb.iter(f"{NS}sheet")]
    out = {}
    for i, name in enumerate(names, start=1):
        root = ET.fromstring(z.read(f"xl/worksheets/sheet{i}.xml"))
        rows = []
        for row in root.iter(f"{NS}row"):
            cells = {}
            for c in row.iter(f"{NS}c"):
                ref = re.match(r"[A-Z]+", c.get("r")).group(0)
                col = 0
                for ch in ref:
                    col = col * 26 + (ord(ch) - 64)
                v = c.find(f"{NS}v")
                if v is None:
                    is_ = c.find(f"{NS}is")
                    val = "".join(t.text or "" for t in is_.iter(f"{NS}t")) if is_ is not None else None
                elif c.get("t") == "s":
                    val = shared[int(v.text)]
                else:
                    val = v.text
                cells[col] = val
            if cells:
                rows.append([cells.get(k) for k in range(1, max(cells) + 1)])
        out[name] = rows
    return out


# ------------------------------------------------------------------- panels
def read_panel(path):
    """-> ids, dict of (customer, year, month) energy by family, and months seen."""
    acc = {k: {} for k in ("gen", "cl", "use")}
    days = {}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rd = csv.reader(fh)
        next(rd)
        for f in rd:
            if len(f) < 5:
                continue
            c = int(f[0])
            rt = f[1].strip()
            mm, yy = f[2].strip().split(".")
            key = (c, int(yy), int(mm))
            unit = f[4].strip()
            v = float(f[3]) if f[3].strip() else 0.0
            if unit == "DAY":
                days[key] = max(days.get(key, 0.0), v)
                continue
            fam = "gen" if rt in GEN else "cl" if rt in CL else "use" if rt in USE else None
            if fam is None:
                continue
            acc[fam][key] = acc[fam].get(key, 0.0) + v
    ids = sorted({k[0] for fam in acc.values() for k in fam} | {k[0] for k in days})
    return ids, acc, days


def annual(ids, fam):
    """(customer, year) totals, months with a record, and first month with energy."""
    idx = {c: i for i, c in enumerate(ids)}
    tot = np.zeros((len(ids), len(YEARS)))
    cnt = np.zeros((len(ids), len(YEARS)), dtype=np.int16)
    first = np.full(len(ids), -1, dtype=np.int32)
    for (c, y, m), v in fam.items():
        if v > 0:
            k = y * 12 + (m - 1)
            i = idx[c]
            if first[i] < 0 or k < first[i]:
                first[i] = k
        if 2007 <= y <= 2014:
            tot[idx[c], y - 2007] += v
            cnt[idx[c], y - 2007] += 1
    out = np.where(cnt == 12, tot, np.nan)
    return out, cnt, first


def main():
    sheets = xlsx_sheets(NOTES)
    if "--peek" in sys.argv:
        for name, rows in sheets.items():
            print(f"=== {name}: {len(rows)} rows ===")
            for r in rows[:28 if name == "Notes" else 6]:
                print("  ", [("" if v is None else str(v)[:60]) for v in r])
        return 0

    att = sheets["SolarSiteAttributes"]
    head = [str(h).strip() for h in att[0]]
    ci, cc, cp = head.index("Customer ID"), head.index("Generator Capacity"), head.index("Postcode")
    cg = head.index("LGA")
    cap, post, lga = {}, {}, {}
    for r in att[1:]:
        if r[ci] is None:
            continue
        c = int(float(r[ci]))
        cap[c] = float(r[cc]) if r[cc] not in (None, "") else np.nan
        post[c] = int(float(r[cp])) if r[cp] not in (None, "") else 0
        lga[c] = (r[cg] or "").strip()
    natt = sheets["NonSolarSiteAttributes"]
    nhead = [str(h).strip() for h in natt[0]]
    nlga = {int(float(r[nhead.index("Customer ID")])): (r[nhead.index("LGA")] or "").strip()
            for r in natt[1:] if r[nhead.index("Customer ID")] is not None}

    ids, acc, _ = read_panel(SOLAR)
    gen, gen_m, first = annual(ids, acc["gen"])
    cl, cl_m, _ = annual(ids, acc["cl"])
    use, use_m, _ = annual(ids, acc["use"])
    print(f"[x03] solar file read: {len(ids)} customers", flush=True)

    nids, nacc, _ = read_panel(NONSOLAR)
    ncl, ncl_m, _ = annual(nids, nacc["cl"])
    nuse, nuse_m, _ = annual(nids, nacc["use"])
    print(f"[x03] non-solar file read: {len(nids)} customers", flush=True)

    capacity = np.array([cap.get(c, np.nan) for c in ids])
    postcode = np.array([post.get(c, 0) for c in ids], dtype=np.int32)
    DERIVED.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        DERIVED / "monthly_panels.npz", years=YEARS,
        solar_id=np.array(ids), nonsolar_id=np.array(nids),
        gen=gen, cl=cl, use=use, gen_months=gen_m, cl_months=cl_m, use_months=use_m,
        ns_cl=ncl, ns_use=nuse, ns_cl_months=ncl_m, ns_use_months=nuse_m,
        capacity_kw=capacity, postcode=postcode, first_gen=first,
        lga=np.array([lga.get(c, "") for c in ids]),
        ns_lga=np.array([nlga.get(c, "") for c in nids]))

    def complete(a):
        return [int((~np.isnan(a[:, j]) & (a[:, j] > 0)).sum()) for j in range(len(YEARS))]

    summary = dict(
        years=[int(y) for y in YEARS],
        solar_customers=len(ids), nonsolar_customers=len(nids),
        capacity_known=int(np.isfinite(capacity).sum()),
        capacity_kw=dict(median=float(np.nanmedian(capacity)),
                         p10=float(np.nanpercentile(capacity, 10)),
                         p90=float(np.nanpercentile(capacity, 90))),
        complete_home_years=dict(
            solar_generation=complete(gen), solar_controlled_load=complete(cl),
            solar_consumption=complete(use),
            nonsolar_controlled_load=complete(ncl), nonsolar_consumption=complete(nuse)),
        first_generation_year={str(int(y)): int(n) for y, n in
                               zip(*np.unique(first[first >= 0] // 12, return_counts=True))},
    )
    (DERIVED / "monthly_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
