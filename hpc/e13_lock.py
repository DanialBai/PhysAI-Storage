"""E13, lock stage: every forecast and every score, written and hashed before an outcome is read.

    python e13_lock.py PROJECT PROTOCOL [--expect 99]

Protocol: analysis/WORLD_SPEC.md section 18 (PROTOCOL is its copy, whose SHA-256 is recorded here).
This stage reads every year of the storage schedule only to decide which years are usable. A
forecast is computed from usable years up to its cutoff and nothing later; a retirement score at
index year L from usable years up to L. It reads no retirement and prints no efficiency.
"""
import argparse
import datetime
import json
from pathlib import Path

import numpy as np

from e13_core import (MIN_SOURCE_YEARS, MIN_SOURCES, MIN_YEARS, OUT, SOURCE_UNTIL, TARGET_YEARS, Fleet, annual,
                      clip, connect, rel_rate, sha256)


def pool_rates(series, pool, cutoff):
    rates = []
    for k in pool:
        points = {y: v[0] for y, v in series[k].items() if y <= cutoff}
        if len(points) >= MIN_SOURCE_YEARS:
            rates.append(rel_rate(points))
    return rates


def build(con, fleet, definition):
    series = annual(con, definition)
    lithium = [k for k in series if k[1] == "BA" and fleet.tech(k) == "LIB" and fleet.cohort(k) is not None]
    eligible = sum(len(series[k]) >= MIN_YEARS for k in lithium)
    targets = sorted(k for k in lithium if fleet.cohort(k) in TARGET_YEARS and len(series[k]) >= MIN_YEARS)
    pools = dict(lithium=[k for k in lithium if fleet.cohort(k) <= SOURCE_UNTIL],
                 pumped=[k for k in series if k[1] == "PS"])
    pools["lithium_no_step"] = [k for k in pools["lithium"] if not fleet.stepped(k)]
    rates = {}
    for cutoff in sorted({sorted(series[k])[1] for k in targets}):
        rates[str(cutoff)] = {}
        for name, pool in pools.items():
            v = pool_rates(series, pool, cutoff)
            rates[str(cutoff)][name] = dict(plants=len(v), median=float(np.median(v)) if v else None,
                                            mean=float(np.mean(v)) if v else None)
    rows = []
    for k in targets:
        years = sorted(series[k])
        y1, y2, y_end = years[0], years[1], years[-1]
        e1, e2 = series[k][y1][0], series[k][y2][0]
        h = y_end - y2
        at = rates[str(y2)]

        def with_rate(pool, stat):
            p = at[pool]
            return clip(e2 * (1 + p[stat] * h)) if p["plants"] >= MIN_SOURCES else None

        rows.append(dict(plant=k[0], began=fleet.cohort(k), y1=y1, y2=y2, y_end=y_end, horizon=h, eta_y1=e1,
                         eta_y2=e2, discharged_y2=series[k][y2][1], stepped=fleet.stepped(k),
                         hold=clip(e2), own=clip(e2 + (e2 - e1) / (y2 - y1) * h),
                         source=with_rate("lithium", "median"), source_mean=with_rate("lithium", "mean"),
                         source_no_step=with_rate("lithium_no_step", "median"), pumped=with_rate("pumped", "median")))
    scores = []
    for k in sorted(series):
        if k[1] != "BA" or k not in fleet.by_plant:
            continue
        years = sorted(series[k])
        first = years[0]
        for index in years[1:]:
            scores.append(dict(plant=k[0], L=index, F=first, A=series[k][index][0] / series[k][first][0] - 1,
                               B=series[k][index][1] / series[k][first][1] - 1))
    return eligible, dict(targets=rows, rates=rates), scores


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project", type=Path)
    ap.add_argument("protocol", type=Path)
    ap.add_argument("--expect", type=int, default=99, help="eligible lithium-ion plants counted by e13_feasibility.py")
    a = ap.parse_args()
    out = a.project / OUT
    lock = out / "prediction_lock.json"
    if lock.exists():
        raise SystemExit(f"{lock} exists: the forecasts are locked and are not made again")
    con = connect(a.project)
    fleet = Fleet(con)
    forecasts, scores = {}, {}
    for definition in ("net", "reported"):
        eligible, forecasts[definition], scores[definition] = build(con, fleet, definition)
        if definition == "net" and eligible != a.expect:
            raise SystemExit(f"eligible lithium-ion plants: {eligible}, expected {a.expect}; nothing written")
        print(definition, "eligible", eligible, "targets", len(forecasts[definition]["targets"]),
              "cutoffs", sorted(forecasts[definition]["rates"]), "score rows", len(scores[definition]), flush=True)
    (out / "forecast_predictions.json").write_text(json.dumps(forecasts, indent=1) + "\n")
    (out / "retirement_scores.json").write_text(json.dumps(scores) + "\n")
    lock.write_text(json.dumps(dict(
        locked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        protocol_sha256=sha256(a.protocol),
        forecast_predictions_sha256=sha256(out / "forecast_predictions.json"),
        retirement_scores_sha256=sha256(out / "retirement_scores.json"),
        before_outcomes=True), indent=2) + "\n")
    print("locked", lock, flush=True)


if __name__ == "__main__":
    main()
