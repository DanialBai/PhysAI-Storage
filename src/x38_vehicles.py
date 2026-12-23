"""Predict the final measured capacity of ten V2G vans using dated residential tests."""
import argparse
import json
import re
import subprocess
from datetime import date
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from x34_germany import daily_values, excel_date, slope, workbook
from x37_repairs import json_file, read_table, sha, table


DATES = tuple(date.fromisoformat(s) for s in (
    "2018-09-01", "2019-06-01", "2019-10-01", "2020-05-01", "2020-11-01", "2021-05-01"))
RULES = ("hold", "own", "german")
MEASURED_REFERENCE_KWH = 23.0
VAN_NAMEPLATE_KWH = 24.0


def measured_capacity(pdf, columns):
    text = subprocess.check_output(["pdftotext", "-layout", str(pdf), "-"]).decode()
    pages = [pg for pg in text.split("\f") if "TABLE V:" in pg and "FF10" in pg]
    if len(pages) != 1 or not re.search(r"Sep\. 2018\s+June 2019\s+Oct\. 2019\s+May 2020\s+Nov\. 2020\s+May 2021", pages[0]):
        raise ValueError("Expected Table V and its six campaign dates")
    cell = r"(N[\s/]*A|\d+(?:\.\d+)?)\s*\(\s*(?:N[\s/]*A|\d+(?:\.\d+)?)\s*\)"
    rows = {}
    for line in pages[0].splitlines():
        match = re.search(r"\b(FF\d{2})\s+(.+)$", line)
        if not match:
            continue
        vehicle, entries = match.group(1), re.findall(cell, match.group(2))
        if vehicle in rows or len(entries) != 6:
            raise ValueError(f"Unexpected cells for {vehicle}")
        rows[vehicle] = [None if entries[i].startswith("N") else
                         float(entries[i]) * MEASURED_REFERENCE_KWH / 100 for i in columns]
    if set(rows) != {f"FF{i:02d}" for i in range(1, 11)}:
        raise ValueError("Expected the ten named fleet vehicles")
    return rows


def historical_rates(project):
    base = project / "data/external/de_figgener"
    metadata = base / "12091223/Metadata_and_Code.zip"
    tests = next((base / "s41560-024-01620-9").glob("*MOESM2_ESM.xlsx"))
    with ZipFile(metadata) as archive:
        member = next(m for m in archive.namelist() if m.endswith("/Metadata_Systems.xlsx"))
        systems = next(iter(workbook(BytesIO(archive.read(member))).values()))
    data = workbook(tests, select={"Fig 8 a)-d)"})["Fig 8 a)-d)"]
    if systems[0].get("D") != "Energy_nominal_in_kWh" or data[0].get("E") != "Energy_kWh":
        raise ValueError("German measurement or nameplate units changed")
    nominal = {int(r["A"]): float(r["D"]) for r in systems[1:]}
    by_id = {i: [] for i in nominal}
    for r in data[1:]:
        if not all(isinstance(r.get(k), (float, int)) for k in ("A", "B", "E")):
            continue
        day = excel_date(r["A"])
        if day < DATES[1]:
            i = int(r["B"])
            if r["E"] <= 0 or nominal[i] <= 0:
                raise ValueError("Nonpositive energy")
            by_id[i].append((day, r["E"] / nominal[i]))
    eligible = {i: daily_values(v) for i, v in by_id.items() if len({day for day, _ in v}) >= 2}
    if not eligible:
        raise ValueError("No eligible German source")
    rates = [slope(v) for v in eligible.values()]
    return dict(source_devices=len(rates), source_test_days=sum(map(len, eligible.values())),
                source_last_test=max(v[-1][0] for v in eligible.values()).isoformat(),
                relative_slope_per_day=float(np.mean(rates)), metadata_sha256=sha(metadata),
                german_measurement_sha256=sha(tests))


def run(project, stage):
    results = project / "outputs/field_validation/e12"
    derived = project / "data/derived/field_validation/e12"
    pdf = project / "data/external/e12/dtu/Thingvad_2021.pdf"
    receipt = json.loads((results / "source_checks/dtu_Thingvad_2021.pdf.json").read_text())
    protocol = json.loads((results / "protocol_lock.json").read_text())["sha256"]
    if sha(pdf) != receipt["sha256"] or sha(results / "protocol_e12.md") != protocol:
        raise ValueError("Source or protocol digest mismatch")
    predictions = derived / "sealed_vehicles.csv"
    elapsed = (DATES[-1] - DATES[1]).days
    if stage == "predict":
        donor = historical_rates(project)
        first = measured_capacity(pdf, (0, 1))
        forecasts = []
        for vehicle, (initial, current) in sorted(first.items()):
            if initial is None or current is None:
                continue
            own = (current - initial) / (DATES[1] - DATES[0]).days
            borrowed = VAN_NAMEPLATE_KWH * donor["relative_slope_per_day"]
            forecasts.append(dict(vehicle=vehicle, hold=current, own=current + elapsed * own,
                                  german=current + elapsed * borrowed))
        table(predictions, forecasts)
        json_file(results / "vehicles_lock.json",
                  dict(**donor, protocol_sha256=protocol, prediction_sha256=sha(predictions),
                       dtu_pdf_sha256=receipt["sha256"], source_cut_exclusive=DATES[1].isoformat(),
                       horizon_days=elapsed, forecasted=len(forecasts)))
        return
    lock = json.loads((results / "vehicles_lock.json").read_text())
    if sha(predictions) != lock["prediction_sha256"] or protocol != lock["protocol_sha256"]:
        raise ValueError("Vehicle predictions or protocol changed")
    measured = measured_capacity(pdf, (5,))
    errors = []
    for row in read_table(predictions):
        vehicle = row["vehicle"]
        final = measured[vehicle][0]
        if final is not None:
            errors.append(dict(vehicle=vehicle, **{k: abs(float(row[k]) - final) for k in RULES}))
    table(derived / "vehicle_errors_kwh.csv", errors)
    stats = {k: dict(mean=float(np.mean([r[k] for r in errors])), median=float(np.median([r[k] for r in errors])))
             for k in RULES}
    wins = {k: sum(r["german"] < r[k] for r in errors) for k in ("hold", "own")}
    ties = {k: sum(np.isclose(r["german"], r[k], atol=1e-10, rtol=0).item() for r in errors) for k in ("hold", "own")}
    outcome = dict(paired_vehicles=len(errors), horizon_days=elapsed, errors_kwh=stats,
                   german_wins=wins, german_ties=ties, prediction_sha256=lock["prediction_sha256"])
    json_file(results / "vehicles.json", outcome)
    print(json.dumps(outcome), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("stage", choices=("predict", "score"))
    args = parser.parse_args()
    run(args.project, args.stage)
