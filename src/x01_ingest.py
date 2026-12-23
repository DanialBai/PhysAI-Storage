#!/usr/bin/env python3
"""X01 --- the field record, read from the raw Ausgrid release.

SOURCE
    Ausgrid "Solar home electricity data", 300 de-identified solar homes,
    half-hourly, 1 July 2010 to 30 June 2013, three channels per home:
        GC  general consumption
        GG  gross photovoltaic generation
        CL  controlled load (off-peak circuit, where the home has one)
    The release is no longer hosted by Ausgrid; the copy used here is the
    archive at https://pierreh.eu/downloads/Ausgrid_solar_home_data.zip
    (CC BY 3.0 AU).

WHAT THIS WRITES
    data/derived/ausgrid_halfhour.npz   raw half-hours, NaN where absent
    data/derived/ausgrid_hourly.npz     gap-filled hourly, 8760 h per year
    data/derived/ausgrid_summary.json   counts, quality control, coverage

QUALITY POLICY (the earlier study's, restated)
    A home is kept if, in every metering year, both GC and GG have at least
    360 days of record and at most 5% missing half-hours.

HOURS
    Columns are labelled by interval END ("0:30" is 00:00-00:30), so hour h
    is the sum of half-hours 2h and 2h+1. 29 February 2012 is dropped so that
    every year has 8760 hours. Gaps are filled with the home's own median for
    that hour of day within the same year, which adds no information.

Run:  conda run --no-capture-output -n fleet python src/x01_ingest.py
"""
from __future__ import annotations

import csv
import json
import sys
from datetime import date, datetime

import numpy as np

from xcommon import DERIVED, RAW, YEARS

FILES = {y: f"Solar home {y}.csv" for y in YEARS}
START = date(2010, 7, 1)
END = date(2013, 6, 30)
N_DAYS = (END - START).days + 1          # 1096
N_CUST = 300
CHANNELS = ("GC", "GG", "CL")
YEAR_START = (date(2010, 7, 1), date(2011, 7, 1), date(2012, 7, 1))
LEAP_DAY = date(2012, 2, 29)
MIN_DAYS, MAX_MISSING = 360, 0.05


def parse_date(s: str) -> date:
    s = s.strip()
    for fmt in ("%d-%b-%y", "%d/%m/%Y", "%d/%m/%y"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"unrecognised date {s!r}")


def read_raw():
    arr = {ch: np.full((N_CUST, N_DAYS, 48), np.nan, dtype=np.float32)
           for ch in CHANNELS}
    cap = np.full(N_CUST, np.nan)
    post = np.zeros(N_CUST, dtype=np.int32)
    rows = dup = skipped = 0
    for y in YEARS:
        path = RAW / FILES[y]
        with open(path, newline="", encoding="utf-8-sig") as fh:
            rd = csv.reader(fh)
            next(rd)                      # the notice line
            header = next(rd)
            assert header[:5] == ["Customer", "Generator Capacity", "Postcode",
                                  "Consumption Category", "date"], header[:5]
            for f in rd:
                if len(f) < 53 or not f[0].strip():
                    skipped += 1
                    continue
                c = int(f[0]) - 1
                ch = f[3].strip()
                d = (parse_date(f[4]) - START).days
                if ch not in arr or not (0 <= d < N_DAYS) or not (0 <= c < N_CUST):
                    skipped += 1
                    continue
                v = np.array([float(x) if x.strip() else np.nan
                              for x in f[5:53]], dtype=np.float32)
                if not np.all(np.isnan(arr[ch][c, d])):
                    dup += 1
                arr[ch][c, d] = v
                cap[c] = float(f[1])
                post[c] = int(f[2])
                rows += 1
        print(f"[x01] read {path.name}", flush=True)
    return arr, cap, post, dict(rows=rows, duplicates=dup, skipped=skipped)


def year_slices():
    out = []
    for i, ys in enumerate(YEAR_START):
        ye = YEAR_START[i + 1] if i + 1 < len(YEAR_START) else date(2013, 7, 1)
        days = [(ys - START).days + k for k in range((ye - ys).days)]
        days = [d for d in days if START.toordinal() + d != LEAP_DAY.toordinal()]
        assert len(days) == 365
        out.append(np.array(days))
    return out


def quality(arr):
    """Per home: does every year pass for both GC and GG?"""
    ok = np.ones(N_CUST, dtype=bool)
    detail = {}
    for yi, days in enumerate(year_slices()):
        for ch in ("GC", "GG"):
            a = arr[ch][:, days, :]                       # (cust, 365, 48)
            present = (~np.isnan(a)).any(axis=2).sum(axis=1)
            miss = np.isnan(a).mean(axis=(1, 2))
            good = (present >= MIN_DAYS) & (miss <= MAX_MISSING)
            ok &= good
            detail[f"{YEARS[yi]}_{ch}_fail"] = int((~good).sum())
    return ok, detail


def to_hourly(a_year):
    """(cust, 365, 48) half-hours -> (cust, 8760) hours, gaps filled."""
    h = a_year.reshape(a_year.shape[0], 365, 24, 2)
    hourly = h.sum(axis=3)                       # NaN if either half is missing
    filled = 0
    with np.errstate(all="ignore"):
        med = np.nanmedian(hourly, axis=1)       # (cust, 24) per hour of day
    med = np.where(np.isnan(med), 0.0, med)
    gaps = np.isnan(hourly)
    filled = int(gaps.sum())
    hourly = np.where(gaps, med[:, None, :], hourly)
    return hourly.reshape(a_year.shape[0], 8760).astype(np.float32), filled


def main():
    DERIVED.mkdir(parents=True, exist_ok=True)
    arr, cap, post, counts = read_raw()
    ok, detail = quality(arr)
    has_cl = (~np.isnan(arr["CL"])).any(axis=(1, 2))
    cl_positive = np.nansum(arr["CL"], axis=(1, 2)) > 0

    hourly, fills = {}, {}
    for ch in CHANNELS:
        ys = []
        tot = 0
        for days in year_slices():
            hh, n = to_hourly(arr[ch][:, days, :])
            ys.append(hh)
            tot += n
        hourly[ch] = np.stack(ys, axis=1)        # (cust, 3, 8760)
        fills[ch] = tot

    np.savez_compressed(DERIVED / "ausgrid_halfhour.npz",
                        gc=arr["GC"], gg=arr["GG"], cl=arr["CL"],
                        capacity_kw=cap, postcode=post, qc_pass=ok,
                        has_cl=has_cl)
    np.savez_compressed(DERIVED / "ausgrid_hourly.npz",
                        gc=hourly["GC"], gg=hourly["GG"], cl=hourly["CL"],
                        capacity_kw=cap, postcode=post, qc_pass=ok,
                        has_cl=has_cl & cl_positive,
                        customer=np.arange(1, N_CUST + 1))

    kept = np.where(ok)[0]
    gc_daily = hourly["GC"][kept, 0].sum(axis=1) / 365.0
    cl_daily = hourly["CL"][:, 0].sum(axis=1) / 365.0
    cl_homes = np.where(ok & has_cl & cl_positive)[0]
    summary = dict(
        source="Ausgrid solar home electricity data, 2010-07-01 to 2013-06-30",
        archive="https://pierreh.eu/downloads/Ausgrid_solar_home_data.zip",
        customers=int(N_CUST), rows=counts,
        qc_policy=dict(min_days=MIN_DAYS, max_missing=MAX_MISSING),
        qc_pass=int(ok.sum()), qc_fail_customers=[int(c) + 1 for c in np.where(~ok)[0]],
        qc_detail=detail,
        cl_channel=dict(
            homes_with_cl_rows=int(has_cl.sum()),
            homes_with_cl_energy=int((has_cl & cl_positive).sum()),
            homes_with_cl_and_qc=int(len(cl_homes)),
            median_cl_kwh_per_day=float(np.median(cl_daily[cl_homes])) if len(cl_homes) else None,
            iqr_cl_kwh_per_day=[float(q) for q in np.percentile(cl_daily[cl_homes], [25, 75])] if len(cl_homes) else None,
        ),
        consumption_kwh_per_day=dict(
            median=float(np.median(gc_daily)), min=float(gc_daily.min()),
            max=float(gc_daily.max())),
        pv_capacity_kw=dict(median=float(np.median(cap[kept])),
                            min=float(cap[kept].min()), max=float(cap[kept].max())),
        hourly_gap_fills=fills,
    )
    (DERIVED / "ausgrid_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
