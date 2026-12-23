#!/usr/bin/env python3
"""X00 --- fetch and verify the public field record.

The Ausgrid "Solar home electricity data" release (CC BY 3.0 AU) is no longer
hosted by Ausgrid. This script obtains the archived release, checks it
against a recorded SHA-256, and unpacks it into
data/raw/ausgrid/. It downloads only when the archive is absent.

    data/raw/ausgrid/Solar home 2010-2011.csv        half-hourly, 300 homes
    data/raw/ausgrid/Solar home 2011-2012.csv
    data/raw/ausgrid/Solar home 2012-2013.csv
    data/raw/ausgrid/monthly/SolarMonthlyData_2657Custs.csv      2007-2014
    data/raw/ausgrid/monthly/NonSolarMonthlyData_4064Custs.csv

Everything under data/raw/ is source material and is never edited.

Run:  conda run --no-capture-output -n fleet python src/x00_fetch.py
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

from xcommon import RAW

URL = "https://pierreh.eu/downloads/Ausgrid_solar_home_data.zip"
SHA256 = "5a766f52b6c8b3b72730380f4422e478934bc94640a4b089dd0e0e3c055c5d82"
ARCHIVE = "Ausgrid_solar_home_data.zip"
MONTHLY = "Solar home monthly data  2007 to 2014.ZIP"
EXPECT = ["Solar home 2010-2011.csv", "Solar home 2011-2012.csv",
          "Solar home 2012-2013.csv",
          "monthly/SolarMonthlyData_2657Custs.csv",
          "monthly/NonSolarMonthlyData_4064Custs.csv"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def safe_extract(zpath: Path, dest: Path) -> None:
    """Unpack, refusing any member that would land outside `dest`."""
    dest = dest.resolve()
    with zipfile.ZipFile(zpath) as z:
        for m in z.infolist():
            target = (dest / m.filename).resolve()
            if dest != target and dest not in target.parents:
                raise RuntimeError(f"unsafe archive member {m.filename!r}")
        z.extractall(dest)


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    arc = RAW / ARCHIVE
    if not arc.exists():
        print(f"[x00] downloading {URL}")
        req = urllib.request.Request(URL, headers={"User-Agent": "research-data-client"})
        with urllib.request.urlopen(req, timeout=300) as r, open(arc, "wb") as fh:
            for blk in iter(lambda: r.read(1 << 20), b""):
                fh.write(blk)
    got = sha256(arc)
    if got != SHA256:
        print(f"[x00] SHA-256 mismatch\n  expected {SHA256}\n  got      {got}")
        return 1
    print(f"[x00] archive verified ({arc.stat().st_size / 1e6:.1f} MB)")

    if not all((RAW / f).exists() for f in EXPECT[:3]):
        safe_extract(arc, RAW)
    if not all((RAW / f).exists() for f in EXPECT[3:]):
        (RAW / "monthly").mkdir(exist_ok=True)
        safe_extract(RAW / MONTHLY, RAW / "monthly")

    missing = [f for f in EXPECT if not (RAW / f).exists()]
    for f in EXPECT:
        p = RAW / f
        print(f"  {'ok ' if p.exists() else 'MISSING'}  {f}"
              + (f"  ({p.stat().st_size / 1e6:.1f} MB)" if p.exists() else ""))
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
