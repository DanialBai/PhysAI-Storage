"""Independently check timing, endpoint accounting and paired forecast errors on CREATE."""
import argparse
import csv
import hashlib
import json
import re
import subprocess
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from statistics import mean, median

import numpy as np


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def field_date(s):
    return datetime.strptime(s, "%m/%d/%Y").date() if "/" in s else date.fromisoformat(s)


def check(project):
    e = project / "outputs/field_validation/e12"
    data = project / "data/derived/field_validation/e12"
    raw = project / "data/external/e12"
    def record(name):
        return json.loads((e / name).read_text())
    lock, result = record("prediction_lock.json"), record("repairs.json")
    prediction = data / "sealed_predictions.csv"
    assert digest(prediction) == result["prediction_sha256"] == lock["prediction_sha256"]
    assert digest(e / "protocol_e12.md") == lock["protocol_sha256"] == record("protocol_lock.json")["sha256"]
    obs = rows(raw / "oxford/meta_data.csv")
    features = {r["id"]: r for f in (data / "features").glob("*.csv") for r in rows(f)}
    scores = {r["id"]: r for r in rows(prediction)}
    assert len(obs) == len(features) == 1027
    cut = sorted(field_date(r["ACTIVATED"]) for r in obs)[2 * len(obs) // 3]
    assert cut.isoformat() == lock["source_cut"]
    freeze = date.fromisoformat(lock["lock_day"])
    donors, coverage, alerts = {}, Counter(), {k: Counter() for k in lock["thresholds"]}
    for r in obs:
        i, active = r["ID"].strip(), field_date(r["ACTIVATED"])
        i = str(int(i)) if i.isdigit() else i
        start = active + timedelta(days=420)
        end = active + timedelta(days=540)
        f = features[i]
        if f["latest_epoch_used"]:
            assert datetime.fromtimestamp(int(f["latest_epoch_used"]), timezone.utc).date() < start
        valid = min(int(f["early_days"]), int(f["recent_days"])) >= 7
        assert valid == bool(int(f["eligible"]))
        repair = r["IN_REPAIR_SYSTEM"].strip()
        has_repair = repair.lower() not in ("", "nan", "nat", "none", "na", "null")
        if has_repair:
            repair_day = field_date(repair)
            state = "prior_repair" if repair_day <= start else "control" if repair_day > end else "case"
        else:
            lifetime = int(float(r["Lifetime"]))
            state = "prior_end" if lifetime < 420 else "censored" if lifetime < 540 else "control"
        if active < cut:
            assert i not in scores
            if end < freeze and valid and state in ("case", "control"):
                donors[i] = state
            continue
        assert (i in scores) == valid
        coverage[("forecast_" if valid else "missing_features_") + state] += 1
        if not valid:
            continue
        forecast = scores[i]
        assert forecast["predict_on"] == start.isoformat()
        x, d = float(f["x"]), float(f["d"])
        assert np.isclose(float(forecast["own_trend"]), x + 120*d/56)
        model = lock["models"]["both"]
        z = (np.array([x, d])-model["centre"])/model["sd"]
        b = model["coefficients"]
        expected = 1 / (1 + np.exp(-b[0] - np.dot(b[1:], z)))
        assert np.isclose(float(forecast["source_level_trend"]), expected)
        for rule, threshold in lock["thresholds"].items():
            if not state.startswith("prior") and float(forecast[rule]) > threshold:
                alerts[rule][state] += 1
    assert len(donors) == lock["fitted_sources"] and list(donors.values()).count("case") == lock["source_positives"]
    assert hashlib.sha256("\n".join(sorted(donors)).encode()).hexdigest() == lock["source_id_sha256"]
    assert dict(coverage) == result["coverage"]
    assert result["cases"] == coverage["forecast_case"] and result["controls"] == coverage["forecast_control"]
    if min(result["cases"], result["controls"]) == 0:
        assert result["paired_auc_difference"] is None and all(r["auc"] is None for r in result["rules"])
    for r in result["rules"]:
        counts = alerts[r["rule"]]
        assert (r["alerts"], r["alert_cases"], r["alert_controls"], r["alert_censored"]) == (
            sum(counts.values()), counts["case"], counts["control"], counts["censored"])
    van, vlock = record("vehicles.json"), record("vehicles_lock.json")
    assert digest(data / "sealed_vehicles.csv") == van["prediction_sha256"] == vlock["prediction_sha256"]
    assert vlock["source_last_test"] < vlock["source_cut_exclusive"]
    # Parse only measured cells, independently of the production bracket-pair expression.
    pdf = raw / "dtu/Thingvad_2021.pdf"
    pg = next(pg for pg in subprocess.check_output(["pdftotext", "-layout", str(pdf), "-"]).decode().split("\f")
              if "TABLE V:" in pg and "FF10" in pg)
    observed = {}
    for line in pg.splitlines():
        cell = re.search(r"\b(FF\d{2})\s+(.*)", line)
        if cell:
            measured = re.sub(r"\([^)]*\)", "", cell[2]).replace("N A", "N/A").split()
            assert len(measured) == 6
            observed[cell[1]] = [float(measured[i])*23/100 for i in (0, 1, -1)]
    errors = {k: [] for k in ("hold", "own", "german")}
    for r in rows(data / "sealed_vehicles.csv"):
        first, second, end = observed[r["vehicle"]]
        early = (date(2019,6,1)-date(2018,9,1)).days
        late = (date(2021,5,1)-date(2019,6,1)).days
        expected = (second, second+(second-first)*late/early, second+vlock["relative_slope_per_day"]*24*late)
        for k, est in zip(errors, expected):
            assert np.isclose(float(r[k]), est, rtol=0, atol=1e-11)
            errors[k].append(abs(est-end))
    assert len(observed) == len(errors["german"]) == van["paired_vehicles"] == 10
    for k, values in errors.items():
        assert np.allclose([mean(values),median(values)], [van["errors_kwh"][k][m] for m in ("mean","median")])
    for k in ("hold", "own"):
        assert van["german_wins"][k] == sum(a < b for a,b in zip(errors["german"],errors[k]))
    sources = [json.loads(f.read_text()) for f in sorted((e / "source_checks").glob("*.json"))]
    for r in sources:
        folder = "dtu" if r["file"].endswith(".pdf") else "oxford"
        file = raw / folder / r["file"]
        assert file.stat().st_size == r["bytes"] and digest(file) == r["sha256"]
    assert len(sources) == 18
    for filename, values in (("sources_verified.json", sources),
                ("verification.json", dict(raw_files=len(sources), raw_bytes=sum(s["bytes"] for s in sources),
                 oxford_archive_devices=len(features), donor_target_disjoint=True, feature_times_checked=True,
                 oxford_outcome_counts_and_alerts_verified=True, danish_capacity_errors_verified=10))):
        target = e / filename
        payload = json.dumps(values, indent=2, sort_keys=True)+"\n"
        if target.exists() and target.read_text() != payload:
            raise ValueError("Different verified receipt")
        target.write_text(payload)
    print("Verified source digests, timing, repair coverage and ten physical endpoints.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    check(parser.parse_args().project)
