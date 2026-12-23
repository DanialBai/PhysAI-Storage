"""E13, step 2: is there enough in the EIA forms for a field test? Counts of inventory and coverage only.

    python e13_feasibility.py PROJECT

Reads data/derived/field_validation/e13/eia_storage.sqlite (cut from PUDL by e13_fetch.py) and
writes outputs/field_validation/e13/feasibility.json. It counts plants, years on record,
technologies, cohorts and retirements. It prints no efficiency, no trend with age and no
comparison between technologies: a ratio of energy out to energy in is computed only to decide
whether a year is usable, and only counts leave this script. Nothing here is a result.

What a usable year is, and what would be enough, were written down before any count was seen
(the three thresholds were specified on 2026-11-21 before this ran):

  series        one plant and one storage prime mover of Form EIA-923 Schedule 3
                (BA battery, PS pumped storage, FW flywheel, CE compressed air)
  complete year twelve months on record, energy discharged > 0 and energy taken in > 0, where
                energy taken in is gross generation less net generation
  usable year   a complete year whose ratio of energy discharged to energy taken in lies in BAND
  single cohort every battery generator of the plant began operation in the same calendar year,
                so that the plant-level record has one age

  T1  at least 30 lithium-ion battery plants of a single cohort with 5 or more usable years
  T2  at least one group other than lithium-ion batteries (a battery technology, or pumped
      storage, flywheels, compressed air) with 10 or more series of 5 or more usable years
  T3  at least 20 battery plants, all of whose generators are retired, with 2 or more usable
      years before the year of retirement

Added on 2026-11-21 after the first counts had been seen (the thresholds and the verdict are
unchanged and still use the definition above): the column that reports energy consumed for
electricity equals gross less net generation in only three rows of four. The block
"other_definition" therefore says in which prime movers the two agree, and gives the same three
counts with the reported column as the energy taken in.
"""
import argparse
import collections
import json
import sqlite3
from pathlib import Path

BAND = (0.2, 1.05)
STORAGE_PM = ("BA", "PS", "FW", "CE")
AT_LEAST = (1, 2, 3, 4, 5, 6, 8, 10)
MIN_YEARS, MIN_BEFORE_RETIREMENT = 5, 2
T1, T2, T3 = 30, 10, 20


def ladder(counts):
    """How many of the given numbers of years reach each rung of AT_LEAST."""
    return {f">={k}": sum(c >= k for c in counts) for k in AT_LEAST}


def hist(values):
    return {str(k): v for k, v in sorted(collections.Counter(values).items(), key=lambda kv: (kv[0] is None, kv[0]))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project", type=Path)
    a = ap.parse_args()
    db = a.project / "data/derived/field_validation/e13/eia_storage.sqlite"
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    out = {"database": str(db), "band": BAND, "thresholds": dict(T1=T1, T2=T2, T3=T3, min_years=MIN_YEARS,
                                                                 min_before_retirement=MIN_BEFORE_RETIREMENT)}

    # ---- 1. the monthly storage schedule, by plant, prime mover and year ----------------------
    month = collections.defaultdict(lambda: [0.0, 0.0, False])  # (plant, pm, year, month) -> gross, net, valid
    month_alt = collections.defaultdict(lambda: [0.0, 0.0])  # the same key -> gross, reported consumption
    agree = collections.defaultdict(lambda: [0, 0])  # prime mover -> rows compared, rows that agree
    sources = collections.defaultdict(set)
    maturity = collections.Counter()
    n_rows = n_field = n_field_agrees = n_units = 0
    for plant, pm, date, src, mat, gross, net, units, for_elec in con.execute(
            "SELECT plant_id_eia, prime_mover_code, report_date, energy_source_code, data_maturity, "
            "gross_generation_mwh, net_generation_mwh, fuel_consumed_units, fuel_consumed_for_electricity_units "
            "FROM core_eia923__monthly_energy_storage"):
        n_rows += 1
        maturity[mat] += 1
        sources[(plant, pm)].add(src)
        if units is not None:
            n_units += 1
        if gross is None or net is None:
            continue
        m = month[(plant, pm, int(date[:4]), int(date[5:7]))]
        m[0] += gross
        m[1] += net
        m[2] = True
        if for_elec is not None:  # which column holds the energy taken in: a question of definition
            n_field += 1
            taken = gross - net
            same = abs(for_elec - taken) <= 0.01 * max(1.0, abs(taken))
            n_field_agrees += same
            agree[pm][0] += 1
            agree[pm][1] += same
            alt = month_alt[(plant, pm, int(date[:4]), int(date[5:7]))]
            alt[0] += gross
            alt[1] += for_elec
    year = collections.defaultdict(lambda: [0, 0.0, 0.0])  # (plant, pm, year) -> months, gross, net
    for (plant, pm, y, _), (gross, net, valid) in month.items():
        if valid:
            r = year[(plant, pm, y)]
            r[0] += 1
            r[1] += gross
            r[2] += net
    complete = collections.defaultdict(list)  # (plant, pm) -> years
    usable = collections.defaultdict(list)
    on_record = collections.defaultdict(set)
    outside = collections.Counter()
    for (plant, pm, y), (months, gross, net) in year.items():
        on_record[(plant, pm)].add(y)
        taken = gross - net
        if months == 12 and gross > 0 and taken > 0:
            complete[(plant, pm)].append(y)
            if BAND[0] <= gross / taken <= BAND[1]:
                usable[(plant, pm)].append(y)
            else:
                outside[pm] += 1
    series = sorted(on_record)
    out["schedule"] = dict(
        rows=n_rows, series=len(series), plants=len({p for p, _ in series}),
        rows_by_data_maturity=dict(maturity),
        series_by_prime_mover=dict(collections.Counter(pm for _, pm in series)),
        series_with_more_than_one_energy_source=sum(len(v) > 1 for v in sources.values()),
        rows_with_fuel_consumed_units=n_units,
        rows_with_consumed_for_electricity=n_field,
        of_which_equal_gross_less_net_within_1pc=n_field_agrees,
        plant_years_on_record_by_year=hist(y for (_, _, y) in year),
        complete_years_outside_band_by_prime_mover=dict(outside))

    # ---- 2. the generators behind a battery series (Form EIA-860) ------------------------------
    gens = collections.defaultdict(lambda: dict(pm=collections.Counter(), rec={}))
    for plant, gen, date, pm, code, status, mwh, mw, retired in con.execute(
            "SELECT plant_id_eia, generator_id, report_date, prime_mover_code, operational_status_code, "
            "operational_status, energy_storage_capacity_mwh, capacity_mw, generator_retirement_date "
            "FROM core_eia860__scd_generators WHERE (plant_id_eia, generator_id) IN (SELECT plant_id_eia, "
            "generator_id FROM core_eia860__scd_generators WHERE prime_mover_code IN (?,?,?,?))", STORAGE_PM):
        g = gens[(plant, gen)]
        if pm in STORAGE_PM:
            g["pm"][pm] += 1
        g["rec"][int(date[:4])] = (code, status, mwh, mw, retired)
    began = {(p, g): int(d[:4]) for p, g, d in con.execute(
        "SELECT plant_id_eia, generator_id, generator_operating_date FROM core_eia__entity_generators "
        "WHERE generator_operating_date IS NOT NULL")}
    tech, uses = {}, collections.defaultdict(set)
    for plant, gen, date, c1, c2, arb, reg in con.execute(
            "SELECT plant_id_eia, generator_id, report_date, storage_technology_code_1, storage_technology_code_2, "
            "served_arbitrage, served_frequency_regulation FROM core_eia860__scd_generators_energy_storage "
            "ORDER BY report_date"):
        if c1 is not None:
            tech[(plant, gen)] = "MIX" if c2 is not None and c2 != c1 else c1  # the latest year wins
        if arb:
            uses[(plant, gen)].add("arbitrage")
        if reg:
            uses[(plant, gen)].add("frequency_regulation")
    labels = {c: l for c, l in con.execute("SELECT code, label FROM core_eia__codes_storage_technology_types")}

    by_plant = collections.defaultdict(list)
    info = {}
    for (plant, gen), g in gens.items():
        pm = g["pm"].most_common(1)[0][0]
        last = max(g["rec"])
        code, status, _, _, _ = g["rec"][last]
        is_retired = status == "retired" or code == "RE"
        when = None
        if is_retired:
            dates = [r[4] for r in g["rec"].values() if r[4]]
            when = int(max(dates)[:4]) if dates else min(y for y, r in g["rec"].items() if r[1] == "retired" or r[0] == "RE")
        up = down = False
        ys = sorted(y for y, r in g["rec"].items() if r[1] == "existing" and r[2] is not None and r[2] > 0)
        for y0, y1 in zip(ys, ys[1:]):
            ratio = g["rec"][y1][2] / g["rec"][y0][2]
            up |= ratio >= 1.10
            down |= ratio <= 0.90
        info[(plant, gen)] = dict(pm=pm, began=began.get((plant, gen)), retired=is_retired, when=when,
                                  tech=tech.get((plant, gen)), up=up, down=down, ever_existing=bool(ys) or any(
                                      r[1] == "existing" for r in g["rec"].values()))
        by_plant[(plant, pm)].append((plant, gen))

    def plant_tech(key):
        codes = {info[g]["tech"] for g in by_plant.get(key, []) if info[g]["tech"]}
        return "unknown" if not codes else codes.pop() if len(codes) == 1 else "MIX"

    def single_cohort(key):
        years = {info[g]["began"] for g in by_plant.get(key, []) if info[g]["ever_existing"]}
        return len(years) == 1 and None not in years

    battery = [k for k in series if k[1] == "BA"]
    out["generators"] = dict(
        storage_generators=len(info),
        by_prime_mover=dict(collections.Counter(i["pm"] for i in info.values())),
        battery_generators_by_technology=dict(collections.Counter(i["tech"] or "unknown" for i in info.values() if i["pm"] == "BA")),
        technology_labels=labels,
        battery_series_without_a_generator_on_form_860=sum(k not in by_plant for k in battery),
        battery_series_by_number_of_generators=hist(len(by_plant.get(k, [])) for k in battery),
        battery_series_of_a_single_cohort=sum(single_cohort(k) for k in battery))

    # ---- 3. how many years, by group ---------------------------------------------------------------
    groups = collections.defaultdict(list)
    for k in series:
        groups[k[1]].append(k)
        if k[1] == "BA":
            groups["BA:" + plant_tech(k)].append(k)
    table = {}
    for name, keys in sorted(groups.items()):
        row = dict(series=len(keys),
                   complete_years=ladder([len(complete[k]) for k in keys]),
                   usable_years=ladder([len(usable[k]) for k in keys]))
        if name.startswith("BA"):
            row["usable_years_single_cohort"] = ladder([len(usable[k]) for k in keys if single_cohort(k)])
        table[name] = row
    out["years_by_group"] = table
    out["usable_series_by_year"] = {name: hist(y for k in keys for y in usable[k]) for name, keys in sorted(groups.items())}

    # ---- 4. the candidate targets: lithium-ion, one cohort, enough years ------------------------
    targets = [k for k in groups.get("BA:LIB", []) if single_cohort(k) and len(usable[k]) >= MIN_YEARS]
    start = {k: next(info[g]["began"] for g in by_plant[k] if info[g]["ever_existing"]) for k in targets}
    freq = collections.Counter()
    for plant, date, code in con.execute("SELECT plant_id_eia, report_date, reporting_frequency_code FROM core_eia860__scd_plants"):
        if (plant, "BA") in usable and int(date[:4]) in usable[(plant, "BA")]:
            freq[code] += 1
    target_uses = collections.Counter()
    for k in targets:
        u = set().union(*(uses[g] for g in by_plant[k]))
        target_uses["+".join(sorted(u)) or "neither"] += 1
    out["targets"] = dict(
        count=len(targets),
        began_operation=hist(start.values()),
        age_at_first_usable_year=hist(min(usable[k]) - start[k] for k in targets),
        age_at_last_usable_year=hist(max(usable[k]) - start[k] for k in targets),
        usable_years=hist(len(usable[k]) for k in targets),
        served=dict(target_uses),
        with_a_capacity_step_up=sum(any(info[g]["up"] for g in by_plant[k]) for k in targets),
        with_a_capacity_step_down=sum(any(info[g]["down"] for g in by_plant[k]) for k in targets),
        reporting_frequency_of_usable_battery_plant_years=dict(freq))

    # ---- 5. retirements, replacements and steps in capacity -----------------------------------------
    plants_ba = [k for k in by_plant if k[1] == "BA"]
    fully, partly, replaced = [], [], []
    for k in plants_ba:
        gs = [info[g] for g in by_plant[k] if info[g]["ever_existing"] or info[g]["retired"]]
        gone = [g for g in gs if g["retired"]]
        if not gone:
            continue
        (fully if len(gone) == len(gs) else partly).append(k)
        for r in gone:
            if r["when"] and any(o["began"] and r["began"] and o["began"] > r["began"] and
                                 r["when"] - 1 <= o["began"] <= r["when"] + 2 for o in gs if o is not r):
                replaced.append(k)
                break

    def before(k):
        when = max(info[g]["when"] for g in by_plant[k] if info[g]["retired"] and info[g]["when"])
        return sum(y < when for y in usable.get(k, []))

    def life(k):
        gs = [info[g] for g in by_plant[k] if info[g]["retired"] and info[g]["when"] and info[g]["began"]]
        return max(g["when"] - g["began"] for g in gs) if gs else None

    with_record = [k for k in fully if before(k) >= MIN_BEFORE_RETIREMENT]
    out["retirements"] = dict(
        battery_plants_on_form_860=len(plants_ba),
        retired_battery_generators=sum(i["retired"] for i in info.values() if i["pm"] == "BA"),
        plants_fully_retired=len(fully),
        plants_partly_retired=len(partly),
        plants_with_a_newer_generator_starting_near_a_retirement=len(replaced),
        fully_retired_by_technology=dict(collections.Counter(plant_tech(k) for k in fully)),
        fully_retired_by_years_of_life=hist(life(k) for k in fully),
        fully_retired_by_year=hist(max(info[g]["when"] for g in by_plant[k] if info[g]["when"]) for k in fully),
        fully_retired_by_usable_years_before=hist(before(k) for k in fully),
        fully_retired_with_enough_record=len(with_record),
        fully_retired_with_enough_record_by_technology=dict(collections.Counter(plant_tech(k) for k in with_record)),
        battery_generators_with_a_capacity_step_up=sum(i["up"] for i in info.values() if i["pm"] == "BA"),
        battery_generators_with_a_capacity_step_down=sum(i["down"] for i in info.values() if i["pm"] == "BA"))

    # ---- 6. what the forms hold before the storage schedule: net generation only ------------------
    first = {}
    for plant, pm, y in con.execute(
            'SELECT plant_id_eia, prime_mover_code, MIN(substr(report_date,1,4)) FROM '
            '"core_eia923__monthly_generation_fuel__storage_pm" WHERE net_generation_mwh IS NOT NULL '
            "GROUP BY plant_id_eia, prime_mover_code"):
        first[(plant, pm)] = int(y)
    out["net_generation_only"] = {pm: dict(series=sum(k[1] == pm for k in first),
                                           first_year_before_2014=sum(k[1] == pm and y < 2014 for k, y in first.items()))
                                  for pm in STORAGE_PM}

    # ---- 7. the three thresholds -----------------------------------------------------------------------
    others = {name: row["usable_years"][f">={MIN_YEARS}"] for name, row in table.items()
              if name not in ("BA", "BA:LIB", "BA:unknown", "BA:MIX")}
    out["verdict"] = dict(
        T1=dict(needed=T1, found=len(targets), holds=len(targets) >= T1),
        T2=dict(needed=T2, found=others, holds=any(v >= T2 for v in others.values())),
        T3=dict(needed=T3, found=len(with_record), holds=len(with_record) >= T3))

    # ---- 8. added after the first counts: the reported consumption as the energy taken in -----------
    year_alt = collections.defaultdict(lambda: [0, 0.0, 0.0])
    for (plant, pm, y, _), (gross, taken) in month_alt.items():
        r = year_alt[(plant, pm, y)]
        r[0] += 1
        r[1] += gross
        r[2] += taken
    usable_alt = collections.defaultdict(list)
    for (plant, pm, y), (months, gross, taken) in year_alt.items():
        if months == 12 and gross > 0 and taken > 0 and BAND[0] <= gross / taken <= BAND[1]:
            usable_alt[(plant, pm)].append(y)

    def before_alt(k):
        when = max(info[g]["when"] for g in by_plant[k] if info[g]["retired"] and info[g]["when"])
        return sum(y < when for y in usable_alt.get(k, []))

    targets_alt = [k for k in groups.get("BA:LIB", []) if single_cohort(k) and len(usable_alt.get(k, [])) >= MIN_YEARS]
    out["other_definition"] = dict(
        note="added after the first counts were seen; the verdict above does not use it",
        rows_compared_and_agreeing_by_prime_mover={pm: dict(compared=v[0], agree=v[1]) for pm, v in sorted(agree.items())},
        usable_years_by_group={name: ladder([len(usable_alt.get(k, [])) for k in keys]) for name, keys in sorted(groups.items())
                               if name in ("BA", "BA:LIB", "BA:NAB", "BA:NIB", "BA:FLB", "PS", "FW", "CE", "PV")},
        T1_found=len(targets_alt),
        T1_in_both_definitions=len(set(targets_alt) & set(targets)),
        T2_pumped_storage_found=sum(len(usable_alt.get(k, [])) >= MIN_YEARS for k in groups.get("PS", [])),
        T3_found=sum(before_alt(k) >= MIN_BEFORE_RETIREMENT for k in fully))

    dest = a.project / "outputs/field_validation/e13/feasibility.json"
    dest.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["verdict"], indent=1))
    print("written", dest)


if __name__ == "__main__":
    main()
