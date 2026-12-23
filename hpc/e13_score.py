"""E13, score stage: the locked forecasts and scores held against the outcomes.

    python e13_score.py PROJECT

Protocol: analysis/WORLD_SPEC.md section 18. The stage first checks that the two locked files
are the ones whose SHA-256 the lock recorded, and only then reads the efficiency of an end year
and the retirements of Form EIA-860. It writes results.json, forecast_targets.csv and
retirement_cases.csv beside the lock.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from e13_core import (DRAWS, MAX_GAP, MIN_BEFORE, MIN_CASES, MIN_CONTROLS, OUT, SEED, Fleet, annual, connect,
                      rel_rate, sha256)


def interval(samples):
    low, high = np.percentile(samples, [2.5, 97.5])
    return float(low), float(high)


def paired(a, b):
    """Mean of a - b over targets with its interval; a and b are errors of two methods on the same targets."""
    d = a - b
    draws = np.random.default_rng(SEED).integers(0, len(d), (DRAWS, len(d)))
    low, high = interval(d[draws].mean(axis=1))
    return dict(mean=float(d.mean()), low=low, high=high, first_smaller=int((d < 0).sum()),
                second_smaller=int((d > 0).sum()), targets=len(d))


def score_forecasts(series, rows, source="source", keep=lambda row, truth: True):
    """Errors in points of efficiency. Returns the summary and the rows with their outcomes."""
    used, absent = [], 0
    for r in rows:
        eta, discharged = series[(r["plant"], "BA")][r["y_end"]]
        if r[source] is None:
            absent += 1
        elif keep(r, discharged):
            used.append(dict(r, truth=eta, discharged_end=discharged))
    if not used:
        return dict(targets=0, without_enough_sources=absent), used
    truth = np.array([r["truth"] for r in used])
    err = {m: np.abs(np.array([r[m] for r in used]) - truth) * 100 for m in ("hold", "own", source)}
    out = dict(targets=len(used), without_enough_sources=absent,
               mean_abs_error={m: float(e.mean()) for m, e in err.items()},
               median_abs_error={m: float(np.median(e)) for m, e in err.items()},
               source_less_own=paired(err[source], err["own"]),
               source_less_hold=paired(err[source], err["hold"]))
    out["P1"] = out["source_less_own"]["high"] < 0
    out["P2"] = out["source_less_hold"]["high"] < 0
    for r, *e in zip(used, err["hold"], err["own"], err[source]):
        r.update(err_hold=float(e[0]), err_own=float(e[1]), err_source=float(e[2]))
    return out, used


def pumped_source(used):
    both = [r for r in used if r["pumped"] is not None]
    if not both:
        return dict(targets=0)
    truth = np.array([r["truth"] for r in both])
    err = {m: np.abs(np.array([r[m] for r in both]) - truth) * 100 for m in ("hold", "source", "pumped")}
    for r, e in zip(both, err["pumped"]):
        r["err_pumped"] = float(e)
    return dict(targets=len(both), mean_abs_error={m: float(e.mean()) for m, e in err.items()},
                pumped_less_hold=paired(err["pumped"], err["hold"]),
                pumped_less_source=paired(err["pumped"], err["source"]))


def ratio(series, used, rates):
    """The rate each target was handed over the rate the target fleet turned out to have (evaluator only)."""
    realised = np.array([rel_rate({y: v[0] for y, v in series[(r["plant"], "BA")].items()}) for r in used])
    for r, v in zip(used, realised):
        r["realised_rate"] = float(v)
    out = dict(target_rate_median=float(np.median(realised)))
    draws = np.random.default_rng(SEED).integers(0, len(used), (DRAWS, len(used)))
    target = np.median(realised[draws], axis=1)
    out["target_rate_interval"] = interval(target)
    out["target_rate_differs_from_zero"] = not (out["target_rate_interval"][0] <= 0 <= out["target_rate_interval"][1])
    for pool in ("lithium", "pumped"):
        values = [rates[str(r["y2"])][pool]["median"] for r in used]
        if any(v is None for v in values):
            out[pool] = dict(source_rate_median=None)
            continue
        handed = np.array(values, dtype=float)
        entry = dict(source_rate_median=float(np.median(handed)))
        if out["target_rate_differs_from_zero"]:
            entry["ratio"] = float(np.median(handed) / np.median(realised))
            entry["ratio_interval"] = interval(np.median(handed[draws], axis=1) / target)
        out[pool] = entry
    return out


def retirement(series, rows, fleet):
    score = {}
    for r in rows:
        score.setdefault(r["plant"], {})[r["L"]] = (r["A"], r["B"])
    plants = sorted(score)
    where = {p: i for i, p in enumerate(plants)}
    retired = {p: fleet.retired_year((p, "BA")) for p in plants}
    last = {p: fleet.last_existing((p, "BA")) for p in plants}
    began = {p: fleet.first_year((p, "BA")) for p in plants}
    counts = dict(battery_plants_with_a_score=len(plants), plants_fully_retired=sum(v is not None for v in retired.values()),
                  too_few_years_before=0, index_year_too_early=0, risk_set_too_small=0)
    cases = []
    for p in plants:
        if retired[p] is None:
            continue
        before = [y for y in series[(p, "BA")] if y < retired[p]]
        if len(before) < MIN_BEFORE:
            counts["too_few_years_before"] += 1
            continue
        index = max(before)
        if retired[p] - index > MAX_GAP:
            counts["index_year_too_early"] += 1
            continue
        controls = [q for q in plants if q != p and index in score[q] and (retired[q] is None or retired[q] > retired[p])
                    and last[q] is not None and last[q] >= retired[p]]
        if len(controls) < MIN_CONTROLS:
            counts["risk_set_too_small"] += 1
            continue
        a, b = score[p][index]
        age = None if began[p] is None else index - began[p]
        worse = {}
        ca = np.array([score[q][index][0] for q in controls])
        cb = np.array([score[q][index][1] for q in controls])
        worse["A"] = (a < ca) + 0.5 * (a == ca)
        worse["B"] = (b < cb) + 0.5 * (b == cb)
        ages = np.array([np.nan if began[q] is None else index - began[q] for q in controls], dtype=float)
        worse["C"] = np.full(len(controls), 0.5) if age is None else np.where(
            np.isnan(ages), 0.5, (age > ages) + 0.5 * (age == ages))
        cases.append(dict(plant=p, retired=retired[p], index=index, technology=fleet.tech((p, "BA")), age=age,
                          controls=np.array([where[q] for q in controls]), worse=worse))
    counts["cases"] = len(cases)
    out = dict(counts=counts, identifiable=len(cases) >= MIN_CASES)
    table = [dict(plant=c["plant"], retired=c["retired"], index_year=c["index"], technology=c["technology"],
                  age=c["age"], controls=len(c["controls"]),
                  **{f"concordance_{s}": float(c["worse"][s].mean()) for s in "ABC"}) for c in cases]
    if not out["identifiable"]:
        return out, table
    counts["median_risk_set"] = float(np.median([len(c["controls"]) for c in cases]))
    rng = np.random.default_rng(SEED)
    boot = {s: [] for s in "ABC"}
    redrawn = 0
    while len(boot["A"]) < DRAWS:
        mult = np.bincount(rng.integers(0, len(plants), len(plants)), minlength=len(plants))
        total = {s: 0.0 for s in "ABC"}
        weight = 0.0
        for c in cases:
            mc, w = mult[where[c["plant"]]], mult[c["controls"]]
            if mc == 0 or w.sum() == 0:
                continue
            weight += mc
            for s in "ABC":
                total[s] += mc * float((w * c["worse"][s]).sum() / w.sum())
        if weight == 0:
            redrawn += 1
            continue
        for s in "ABC":
            boot[s].append(total[s] / weight)
    out["resamples_redrawn"] = redrawn
    for s, name in zip("ABC", ("efficiency_decline", "change_in_use", "age")):
        low, high = interval(boot[s])
        out[s] = dict(score=name, concordance=float(np.mean([c["worse"][s].mean() for c in cases])), low=low, high=high)
    out["R1"] = out["A"]["low"] > 0.5
    return out, table


def write_csv(path, rows, columns):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project", type=Path)
    a = ap.parse_args()
    out = a.project / OUT
    lock = json.loads((out / "prediction_lock.json").read_text())
    for name in ("forecast_predictions", "retirement_scores"):
        if sha256(out / f"{name}.json") != lock[f"{name}_sha256"]:
            raise SystemExit(f"{name}.json is not the file that was locked; nothing scored")
    forecasts = json.loads((out / "forecast_predictions.json").read_text())
    scores = json.loads((out / "retirement_scores.json").read_text())
    con = connect(a.project)
    fleet = Fleet(con)
    series = {d: annual(con, d) for d in ("net", "reported")}

    rows, rates = forecasts["net"]["targets"], forecasts["net"]["rates"]
    primary, used = score_forecasts(series["net"], rows)
    res = dict(lock=lock, primary=primary, source_rates_by_cutoff=rates)
    if used:
        res["pumped_storage_source"] = pumped_source(used)
        res["ratio"] = ratio(series["net"], used, rates)
    res["sensitivity"] = dict(
        mean_rate=score_forecasts(series["net"], rows, "source_mean")[0],
        reported_consumption=score_forecasts(series["reported"], forecasts["reported"]["targets"])[0],
        steady_use=score_forecasts(series["net"], rows, keep=lambda r, g: 0.5 <= g / r["discharged_y2"] <= 2)[0],
        no_capacity_step=score_forecasts(series["net"], rows, "source_no_step", keep=lambda r, g: not r["stepped"])[0])
    res["retirement"], cases = retirement(series["net"], scores["net"], fleet)
    res["retirement_reported_consumption"] = retirement(series["reported"], scores["reported"], fleet)[0]

    # The expectations of section 18.7, read off mechanically.
    x = {}
    if used:
        mae = primary["mean_abs_error"]
        x["X1_own_trend_is_worst"] = mae["own"] > max(mae["hold"], mae["source"])
        x["X2_P1_holds"] = primary["P1"]
        x["X3_P2_fails_and_within_1_point"] = (not primary["P2"]) and abs(primary["source_less_hold"]["mean"]) < 1
        lithium = [v["lithium"]["median"] for v in rates.values()]
        pumped = [v["pumped"]["median"] for v in rates.values()]
        x["X4_lithium_rate_between_-3pc_and_-0.2pc"] = all(v is not None and -0.03 <= v <= -0.002 for v in lithium)
        ps = res["pumped_storage_source"]
        x["X5_pumped_rate_within_0.3pc_and_forecast_within_0.5_point"] = (
            all(v is not None and abs(v) <= 0.003 for v in pumped) and ps["targets"] > 0
            and abs(ps["pumped_less_hold"]["mean"]) < 0.5)
        x["X6_ratio_above_1"] = res["ratio"]["lithium"]["ratio"] > 1 if "ratio" in res["ratio"]["lithium"] else None
    rt = res["retirement"]
    x["X7_identifiable_A_between_0.5_and_0.7_interval_includes_0.5_B_not_below_A"] = (
        rt["identifiable"] and 0.5 <= rt["A"]["concordance"] <= 0.7 and rt["A"]["low"] <= 0.5
        and rt["B"]["concordance"] >= rt["A"]["concordance"]) if rt["identifiable"] else False
    res["expectations"] = x

    (out / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    write_csv(out / "forecast_targets.csv", used,
              ["plant", "began", "y1", "y2", "y_end", "horizon", "eta_y1", "eta_y2", "truth", "hold", "own", "source",
               "pumped", "err_hold", "err_own", "err_source", "err_pumped", "realised_rate", "stepped",
               "discharged_y2", "discharged_end"])
    write_csv(out / "retirement_cases.csv", cases,
              ["plant", "retired", "index_year", "technology", "age", "controls", "concordance_A", "concordance_B",
               "concordance_C"])
    print(json.dumps(dict(primary=primary, expectations=x, retirement_counts=rt["counts"]), indent=1))
    print("written", out / "results.json")


if __name__ == "__main__":
    main()
