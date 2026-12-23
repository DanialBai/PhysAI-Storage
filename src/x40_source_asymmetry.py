"""Pair both source comparisons within household using the frozen E11 decisions."""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np


SLOW = "borrow_h2"
FAST = "borrow_h2fast"
REFERENCE = "sheet"
SEED = [20261119, 0, 0, 30]  # Original base world, battery target, 30 training households.


def archive_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def interval(point, draws):
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"estimate": float(point), "low": float(lo), "high": float(hi)}


def analyse(households, contrasts):
    effects = {}
    with gzip.open(contrasts, "rt", newline="") as stream:
        for r in csv.DictReader(stream):
            if ((r["target"], r["train_sites"], r["reference"]) != ("battery", "30", REFERENCE)
                    or r["rule"] not in (SLOW, FAST)):
                continue
            key = (r["world"], r["rule"])
            if key in effects:
                raise ValueError(f"Duplicate contrast {key}")
            effects[key] = r
    homes = {}
    with gzip.open(households, "rt", newline="") as stream:
        for r in csv.DictReader(stream):
            if ((r["world"], r["target"], r["train_sites"], r["draws"]) != ("base", "battery", "30", "200")
                    or r["rule"] not in (REFERENCE, SLOW, FAST)):
                continue
            # Keep the archive's household order to reproduce the original draws.
            home = homes.setdefault(r["customer"], {})
            if r["rule"] in home:
                raise ValueError("Duplicate household and rule")
            home[r["rule"]] = r
    if len(homes) != 299 or any(set(h) != {REFERENCE, SLOW, FAST} for h in homes.values()):
        raise ValueError("Expected a complete matched triple at every held-out home")
    for h in homes.values():
        if len({r["life_years"] for r in h.values()}) != 1:
            raise ValueError("Different exposures across policies at one home")
    years = np.array([float(h[REFERENCE]["life_years"]) for h in homes.values()])
    amounts = {rule: np.array([float(h[rule]["net_total"]) for h in homes.values()])
               for rule in (REFERENCE, SLOW, FAST)}
    weights = np.random.default_rng(SEED).multinomial(len(homes), np.full(len(homes), 1/len(homes)), size=2000)
    exposures = weights @ years
    if np.any(exposures <= 0):
        raise ValueError("Zero household-year exposure in a bootstrap replicate")
    paired = {}
    for rule in (SLOW, FAST):
        delta = amounts[rule] - amounts[REFERENCE]
        point = delta.sum() / years.sum()
        boot = weights @ delta / exposures
        check = interval(point, boot)
        original = effects["base", rule]
        for name, suffix in (("estimate", ""), ("low", "_lo"), ("high", "_hi")):
            np.testing.assert_allclose(check[name], float(original["net_per_year"+suffix]), rtol=0, atol=1e-9)
        paired[rule] = (point, boot)

    gain, sampled_gain = paired[SLOW]
    fast, sampled_fast = paired[FAST]
    loss, sampled_loss = -fast, -sampled_fast
    if gain <= 0 or loss <= 0:
        raise ValueError("The base comparison is not a loss and a gain")
    unstable = np.count_nonzero(sampled_gain <= 0)
    ratio = {"estimate": float(loss/gain), "low": None, "high": None}
    if not unstable and np.percentile(sampled_gain, 2.5) > 0:
        ratio = interval(loss/gain, sampled_loss/sampled_gain)
    scenarios = sorted({w for w, _ in effects if w.startswith("ens")})
    if len(scenarios) != 100:
        raise ValueError("Missing joint perturbations")
    ratios = []
    for w in scenarios:
        slow, fast = (float(effects[w,r]["net_per_year"]) for r in (SLOW, FAST))
        if slow <= 0 or fast >= 0:
            raise ValueError(f"A signed loss-to-gain comparison is inapplicable in {w}")
        ratios.append(-fast/slow)
    p05, med, p95 = np.percentile(ratios, [5, 50, 95])
    return dict(households=len(homes), exposed_home_years=int(years.sum()), draws=len(weights), seed=SEED,
                slow_gain=interval(gain, sampled_gain), fast_loss=interval(loss, sampled_loss),
                excess_loss_per_home_year=interval(loss-gain, sampled_loss-sampled_gain),
                loss_to_gain=ratio, nonpositive_bootstrap_gain=int(unstable),
                scenarios=dict(count=len(ratios), median=float(med), p05=float(p05), p95=float(p95),
                               above_ten=int(np.count_nonzero(np.asarray(ratios)>10))),
                input_sha256={households.name: archive_sha(households), contrasts.name: archive_sha(contrasts)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("households", type=Path)
    ap.add_argument("contrasts", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    result = analyse(args.households, args.contrasts)
    result["script_sha256"] = archive_sha(Path(__file__))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_name(f".{args.output.name}.{os.getpid()}")
    tmp.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n", encoding="utf-8")
    os.replace(tmp, args.output)
