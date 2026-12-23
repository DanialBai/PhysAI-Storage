"""Shared paths, the metering calendar and the tariff.

The household simulations use the Ausgrid solar home release (raw CSV
files under data/raw/ausgrid) and the open-source HiGHS solver.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
RAW = ROOT / "data" / "raw" / "ausgrid"
DERIVED = ROOT / "data" / "derived"
BASE_RUNS = ROOT / "data" / "runs"
OUTPUTS = ROOT / "outputs"

# ---------------------------------------------------------------- variants of the world (E7)
# A variant is a changed world for the robustness checks (analysis/WORLD_SPEC.md section 11). It is
# chosen by `--variant NAME` on the command line of a script that accepts it (x21, x23), or by the
# environment variable FLEET_VARIANT, which worker processes inherit. It never touches a frozen
# world module: this file moves the run directory, turns the metered years and replaces the feed-in
# price, and x23_variants.py redraws the site rates. With neither given everything is exactly as
# before.
#     rotation   world year t replays metered year (PATTERN[t] + rotation) mod 3
#     feed_in    the export price, A$/kWh (the ends of the cited range)
#     kappa      a fresh draw of the injected site ageing rates (applied by x23_variants.py)
#     walk       a fresh draw of each home's random walk in its load level, same measured step
#                (applied by x23_variants.py). Added after the first five were scored: section 11.7
VARIANTS = {
    "rot1": dict(rotation=1), "rot2": dict(rotation=2),
    "fit034": dict(feed_in=0.034), "fit065": dict(feed_in=0.065),
    "kappa2": dict(kappa=2),
    "walk2": dict(walk=2),
}

# ---------------------------------------------------------------- the first batch on the cluster (E8)
# analysis/WORLD_SPEC.md section 12, written before any of these was scored; all four kinds were
# designed after the results of E4 to E7 had been seen. They are kept apart from VARIANTS so that the
# seven worlds of x25_robustness.py and x26_tables.py stay the seven. Applied by x23_variants.py:
#     fc     the fuel cell's rate of loss in the faster hydrogen unit's place (x19_h2), % per 1,000 h,
#            inside the cited range of 0.4 to 3.4 (x16_h2_world.py); the base world has 2.0 there
#     law    the form of the battery's capacity fade, 1 - 0.40 (kappa n / n60) ** p: "sqrt" (p = 0.5)
#            or "square" (p = 2). INJECTED, and against the test report's own straight line
#     deal   a fresh deal of products and installation years, still in equal groups
#     kappa, walk, rotation   as above; an `ens` world redraws all four at once
E8_FC = (0.4, 0.7, 1.0, 1.25, 1.5, 1.75, 2.5, 3.0, 3.4)
E8_LAW = {"sqrt": 0.5, "square": 2.0}
E8_ENS, E8_ONE = 100, 20
E8_VARIANTS = {f"fc{round(100 * r):03d}": dict(fc=r) for r in E8_FC}
E8_VARIANTS.update({f"law_{name}": dict(law=name) for name in E8_LAW})
E8_VARIANTS.update({f"ens{k:03d}": dict(rotation=k % 3, kappa=100 + k, walk=100 + k, deal=100 + k) for k in range(1, E8_ENS + 1)})
E8_VARIANTS.update({f"onek{k:02d}": dict(kappa=300 + k) for k in range(1, E8_ONE + 1)})
E8_VARIANTS.update({f"onew{k:02d}": dict(walk=300 + k) for k in range(1, E8_ONE + 1)})
E8_VARIANTS.update({f"oned{k:02d}": dict(deal=300 + k) for k in range(1, E8_ONE + 1)})
assert not set(VARIANTS) & set(E8_VARIANTS)

# ---------------------------------------------------------------- another tariff structure (E9)
# analysis/WORLD_SPEC.md section 13, written before any of it was scored and after E4 to E8 had been
# seen. One world, `flat`: the single-rate offer of the same price sheet ("Domestic, All Usage") in
# place of the seasonal time-of-use offer; the feed-in price is unchanged. Unlike an E7 or E8 world
# it is built in full (hpc/flat.sbatch runs the base world's own campaigns with FLEET_VARIANT=flat),
# so every rule and every view is scored in it. Kept apart from VARIANTS and E8_VARIANTS.
E9_VARIANTS = {"flat": dict(tariff="flat")}
assert not (set(VARIANTS) | set(E8_VARIANTS)) & set(E9_VARIANTS)
ALL_VARIANTS = {**VARIANTS, **E8_VARIANTS, **E9_VARIANTS}

VARIANT = os.environ.get("FLEET_VARIANT", "")
if "--variant" in sys.argv[1:-1]:                  # the command line wins, and is passed on to workers
    VARIANT = sys.argv[sys.argv.index("--variant") + 1]
    os.environ["FLEET_VARIANT"] = VARIANT
if VARIANT and VARIANT not in ALL_VARIANTS:
    raise KeyError(f"FLEET_VARIANT={VARIANT!r} is not one of {sorted(VARIANTS)}, of the E8 worlds (fcNNN, law_*, ensNNN, onekNN, onewNN, onedNN) or of {sorted(E9_VARIANTS)}")
VARIANT_SPEC = ALL_VARIANTS.get(VARIANT, {})
RUNS = BASE_RUNS / "variants" / VARIANT if VARIANT else BASE_RUNS

YEARS = ("2010-2011", "2011-2012", "2012-2013")   # metering years, 1 Jul - 30 Jun
H = 8760                                           # hours per world year

# A world year runs 1 July to 30 June, without 29 February.
MONTHS_FROM_JULY = (7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6)
DAYS_FROM_JULY = (31, 31, 30, 31, 30, 31, 31, 28, 31, 30, 31, 30)

# ---------------------------------------------------------------- the tariff
# Import: Origin Energy, Standing Offer Prices for Residential customers,
# Ausgrid Distribution Zone, effective 1 July 2026, including GST.
#   https://www.originenergy.com.au/content/dam/pricing/2026/pricechange/NSW_Resi_Standing_Ausgrid_July_2026.pdf
# "Domestic Seasonal time-of-use": peak 3pm-9pm (local time) on all days from
# 1 November to 31 March and from 1 June to 31 August; off-peak at all other
# times. These figures sit at the Default Market Offer 2026-27 reference for
# the zone, so they stand for the regulated ceiling rather than one retailer.
# Export: IPART all-day solar feed-in benchmark for 2026-27, 3.4 to 6.5 c/kWh;
# the midpoint is used.
#   https://www.ipart.nsw.gov.au/documents/fact-sheet/fact-sheet-all-day-solar-feed-tariff-benchmark-tariff-2026-27
TARIFF = {
    "nsw_tou_2026": dict(
        peak=0.601359, off_peak=0.240383, supply_per_day=1.7633,
        peak_hours=(15, 21), peak_months=(6, 7, 8, 11, 12, 1, 2, 3),
        feed_in=0.0495, feed_in_range=(0.034, 0.065),
        # other rates on the same price sheet, for baselines
        flat=0.331364, flat_supply_per_day=1.662089,
        controlled_load_1=0.192885, controlled_load_1_supply_per_day=0.047102,
        controlled_load_2=0.230043, controlled_load_2_supply_per_day=0.088781,
    ),
}
DEFAULT_TARIFF = "nsw_tou_2026"
if "feed_in" in VARIANT_SPEC:                      # a variant at one end of the cited feed-in range
    assert VARIANT_SPEC["feed_in"] in TARIFF[DEFAULT_TARIFF]["feed_in_range"]
    TARIFF[DEFAULT_TARIFF] = dict(TARIFF[DEFAULT_TARIFF], feed_in=VARIANT_SPEC["feed_in"])
if VARIANT_SPEC.get("tariff") == "flat":           # E9: one price at all hours, from the same price sheet
    _t = TARIFF[DEFAULT_TARIFF]
    TARIFF[DEFAULT_TARIFF] = dict(_t, peak=_t["flat"], off_peak=_t["flat"], supply_per_day=_t["flat_supply_per_day"],
                                  peak_months=())   # no day has a peak: the controllers run their off-peak branch all year


def month_of_hour():
    """Calendar month (1-12) of every hour of a world year."""
    return np.repeat(np.repeat(MONTHS_FROM_JULY, DAYS_FROM_JULY), 24)


def prices(name: str = DEFAULT_TARIFF):
    """Hourly import and export prices for one world year, A$/kWh."""
    t = TARIFF[name]
    month = month_of_hour()
    hour = np.tile(np.arange(24), H // 24)
    peak = np.isin(month, t["peak_months"]) & (hour >= t["peak_hours"][0]) & (hour < t["peak_hours"][1])
    return np.where(peak, t["peak"], t["off_peak"]), np.full(H, t["feed_in"])


def load_hourly():
    """The derived hourly record written by x01_ingest.py. In a rotation variant the three metered
    years are turned, so that a world's replay pattern lands on (pattern + rotation) mod 3."""
    H = np.load(DERIVED / "ausgrid_hourly.npz", allow_pickle=False)
    k = VARIANT_SPEC.get("rotation", 0)
    if not k:
        return H
    out = {name: H[name] for name in H.files}
    for name, arr in out.items():                  # every array with a metered-year axis: (homes, 3, hours)
        if arr.ndim == 3 and arr.shape[1] == len(YEARS):
            out[name] = np.roll(arr, -k, axis=1)
    return out
