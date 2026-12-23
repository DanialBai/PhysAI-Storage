"""Pair the matched hydrogen source with the efficiency-informed battery specification."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from x40_source_asymmetry import REFERENCE, SLOW, archive_sha, interval


INFORMED = "sheet_eff"
RULES = {REFERENCE, INFORMED, SLOW}
N_BOOT = 2000


def battery_rows(path, world):
    with gzip.open(path, "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            if (row["world"], row["target"], row["train_sites"], row["draws"]) == (
                world, "battery", "30", "200"
            ):
                yield row


def analyse(core, world, world_index):
    households = core / world / "home_metrics.csv.gz"
    contrasts = core / world / "contrasts.csv.gz"
    homes = {}
    for row in battery_rows(households, world):
        rule = row["rule"]
        if rule in RULES:
            home = homes.setdefault(row["customer"], {})
            if rule in home:
                raise ValueError(f"Duplicate household outcome for {rule}")
            home[rule] = row
    if len(homes) != 299 or any(set(h) != RULES for h in homes.values()):
        raise ValueError("Incomplete paired battery cohort")
    for home in homes.values():
        if len({(r["life_years"], r["early_years"]) for r in home.values()}) != 1:
            raise ValueError("Exposure differs across paired rules")

    # File order is the household order used for the archived E11 resamples.
    life = np.array([int(h[REFERENCE]["life_years"]) for h in homes.values()])
    early = np.array([int(h[REFERENCE]["early_years"]) for h in homes.values()])
    np.testing.assert_array_equal(early, np.maximum(0, life - 12))
    net = {rule: np.array([float(h[rule]["net_total"]) for h in homes.values()]) for rule in RULES}
    seed = [20261119, world_index, 0, 30]
    weights = np.random.default_rng(seed).multinomial(
        len(life), np.full(len(life), 1 / len(life)), size=N_BOOT
    )
    exposure = weights @ life

    def paired(rule, reference):
        delta = net[rule] - net[reference]
        return interval(delta.sum() / life.sum(), (weights @ delta) / exposure)

    original = {r["rule"]: r for r in battery_rows(contrasts, world)
                if r["reference"] == REFERENCE and r["rule"] in (INFORMED, SLOW)}
    for rule in (INFORMED, SLOW):
        found = paired(rule, REFERENCE)
        for field, column in (("estimate", "net_per_year"), ("low", "net_per_year_lo"),
                              ("high", "net_per_year_hi")):
            np.testing.assert_allclose(found[field], float(original[rule][column]), rtol=0, atol=1e-9)
    return {
        "exposure": {"early_homes": int((early > 0).sum()), "early_years": int(early.sum()),
                     "life_homes": len(life), "life_years": int(life.sum())},
        "informed_minus_primary": paired(INFORMED, REFERENCE),
        "matched_minus_informed": paired(SLOW, INFORMED),
        "bootstrap_seed": seed,
        "input_sha256": {p.name: archive_sha(p) for p in (households, contrasts)},
    }


def main(core, analysis_root):
    worlds = {world: analyse(core, world, i) for i, world in enumerate(("base", "flat"))}
    exposure = worlds["base"]["exposure"]
    if exposure != worlds["flat"]["exposure"]:
        raise ValueError("Tariffs have different exposure")
    run = analysis_root / "data/runs/x46_specification_sensitivity"
    output = analysis_root / "outputs/replacement_comparison"
    run.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    summary = {"bootstrap_replicates": N_BOOT, "unit": "AUD per exposed home-year",
               "comparison_timing": "Direct matched-minus-informed comparison added after scoring.",
               "worlds": worlds}
    (run / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    macros = {key.title().replace("_", ""): f"{value:,}" for key, value in exposure.items()}
    for prefix, result in (("BaseGain", worlds["base"]["informed_minus_primary"]),
                           ("BaseMatched", worlds["base"]["matched_minus_informed"]),
                           ("FlatMatched", worlds["flat"]["matched_minus_informed"])):
        for suffix, field in (("", "estimate"), ("Lo", "low"), ("Hi", "high")):
            macros[prefix + suffix] = f"{result[field]:.2f}"
    (output / "specification_sensitivity.tex").write_text(
        "".join(r"\newcommand{\sens" + key + "}{" + value + "}\n" for key, value in macros.items()),
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("core", type=Path, help="E11 core directory with base/ and flat/ household archives")
    parser.add_argument("analysis_root", type=Path, help="Analysis package to receive the summary and TeX")
    args = parser.parse_args()
    main(args.core, args.analysis_root)
