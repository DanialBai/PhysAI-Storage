"""E13: what the lock stage and the score stage share (analysis/WORLD_SPEC.md section 18).

The definitions are those of e13_feasibility.py, repeated here so that the lock stage can check
its own count of eligible plants against that script's. Nothing in this file may change after
the lock except to mend an error that leaves the definitions as they are written in section 18.
"""
import collections
import hashlib
import sqlite3
from pathlib import Path

import numpy as np

BAND = (0.2, 1.05)
SEED, DRAWS = 20261121, 2000
STORAGE_PM = ("BA", "PS", "FW", "CE")
DB = "data/derived/field_validation/e13/eia_storage.sqlite"
OUT = "outputs/field_validation/e13"
TARGET_YEARS, SOURCE_UNTIL = (2018, 2019, 2020), 2017
MIN_YEARS, MIN_SOURCE_YEARS, MIN_SOURCES = 5, 3, 10
MIN_BEFORE, MAX_GAP, MIN_CONTROLS, MIN_CASES = 2, 3, 10, 10


def connect(project):
    return sqlite3.connect(f"file:{Path(project) / DB}?mode=ro", uri=True)


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def annual(con, definition="net"):
    """The usable years of every series: {(plant, prime mover): {year: (efficiency, MWh discharged)}}.

    definition "net": energy taken in is gross less net generation. "reported": the column that
    reports energy consumed for electricity (the sensitivity of section 18.5).
    """
    month = collections.defaultdict(lambda: [0.0, 0.0])
    for plant, pm, date, gross, net, reported in con.execute(
            "SELECT plant_id_eia, prime_mover_code, report_date, gross_generation_mwh, net_generation_mwh, "
            "fuel_consumed_for_electricity_units FROM core_eia923__monthly_energy_storage"):
        if gross is None or net is None:
            continue
        if definition == "reported":
            if reported is None:
                continue
            taken = reported
        else:
            taken = gross - net
        m = month[(plant, pm, int(date[:4]), int(date[5:7]))]
        m[0] += gross
        m[1] += taken
    year = collections.defaultdict(lambda: [0, 0.0, 0.0])
    for (plant, pm, y, _), (gross, taken) in month.items():
        r = year[(plant, pm, y)]
        r[0] += 1
        r[1] += gross
        r[2] += taken
    series = collections.defaultdict(dict)
    for (plant, pm, y), (months, gross, taken) in year.items():
        if months == 12 and gross > 0 and taken > 0 and BAND[0] <= gross / taken <= BAND[1]:
            series[(plant, pm)][y] = (gross / taken, gross)
    return dict(series)


class Fleet:
    """The generators of Form EIA-860 behind a series, as e13_feasibility.py reads them."""

    def __init__(self, con):
        gens = collections.defaultdict(lambda: dict(pm=collections.Counter(), rec={}))
        for plant, gen, date, pm, code, status, mwh, retired in con.execute(
                "SELECT plant_id_eia, generator_id, report_date, prime_mover_code, operational_status_code, "
                "operational_status, energy_storage_capacity_mwh, generator_retirement_date "
                "FROM core_eia860__scd_generators WHERE (plant_id_eia, generator_id) IN (SELECT plant_id_eia, "
                "generator_id FROM core_eia860__scd_generators WHERE prime_mover_code IN (?,?,?,?))", STORAGE_PM):
            g = gens[(plant, gen)]
            if pm in STORAGE_PM:
                g["pm"][pm] += 1
            g["rec"][int(date[:4])] = (code, status, mwh, retired)
        began = {(p, g): int(d[:4]) for p, g, d in con.execute(
            "SELECT plant_id_eia, generator_id, generator_operating_date FROM core_eia__entity_generators "
            "WHERE generator_operating_date IS NOT NULL")}
        tech = {}
        for plant, gen, c1, c2 in con.execute(
                "SELECT plant_id_eia, generator_id, storage_technology_code_1, storage_technology_code_2 "
                "FROM core_eia860__scd_generators_energy_storage ORDER BY report_date"):
            if c1 is not None:
                tech[(plant, gen)] = "MIX" if c2 is not None and c2 != c1 else c1  # the latest year wins
        self.info, self.by_plant = {}, collections.defaultdict(list)
        for (plant, gen), g in gens.items():
            pm = g["pm"].most_common(1)[0][0]
            code, status, _, _ = g["rec"][max(g["rec"])]
            is_retired = status == "retired" or code == "RE"
            when = None
            if is_retired:
                dates = [r[3] for r in g["rec"].values() if r[3]]
                when = int(max(dates)[:4]) if dates else min(
                    y for y, r in g["rec"].items() if r[1] == "retired" or r[0] == "RE")
            up = down = False
            ys = sorted(y for y, r in g["rec"].items() if r[1] == "existing" and r[2] is not None and r[2] > 0)
            for y0, y1 in zip(ys, ys[1:]):
                ratio = g["rec"][y1][2] / g["rec"][y0][2]
                up |= ratio >= 1.10
                down |= ratio <= 0.90
            existing = [y for y, r in g["rec"].items() if r[1] == "existing"]
            self.info[(plant, gen)] = dict(began=began.get((plant, gen)), retired=is_retired, when=when,
                                           tech=tech.get((plant, gen)), stepped=up or down,
                                           ever_existing=bool(existing), last_existing=max(existing, default=None))
            self.by_plant[(plant, pm)].append((plant, gen))
        self.by_plant = dict(self.by_plant)

    def _gens(self, key):
        return [self.info[g] for g in self.by_plant.get(key, [])]

    def tech(self, key):
        codes = {g["tech"] for g in self._gens(key) if g["tech"]}
        return "unknown" if not codes else codes.pop() if len(codes) == 1 else "MIX"

    def cohort(self, key):
        """The year of operation if every generator that ever existed began in the same year, else None."""
        years = {g["began"] for g in self._gens(key) if g["ever_existing"]}
        return years.pop() if len(years) == 1 and None not in years else None

    def first_year(self, key):
        years = [g["began"] for g in self._gens(key) if g["began"] is not None]
        return min(years, default=None)

    def stepped(self, key):
        return any(g["stepped"] for g in self._gens(key))

    def retired_year(self, key):
        """The year by which every generator of the plant had retired, else None."""
        gs = [g for g in self._gens(key) if g["ever_existing"] or g["retired"]]
        gone = [g for g in gs if g["retired"]]
        if not gone or len(gone) != len(gs):
            return None
        return max(g["when"] for g in gone if g["when"])

    def last_existing(self, key):
        return max((g["last_existing"] for g in self._gens(key) if g["last_existing"] is not None), default=None)


def rel_rate(points):
    """Least-squares slope of efficiency on calendar year over its mean, per year. points: {year: efficiency}."""
    years = np.array(sorted(points), dtype=float)
    eta = np.array([points[int(y)] for y in years])
    return float(np.polyfit(years - years.mean(), eta, 1)[0] / eta.mean())


def clip(x):
    return float(min(max(x, BAND[0]), BAND[1]))
