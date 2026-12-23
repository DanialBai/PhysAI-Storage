"""Check released data, recalculate the main comparisons and redraw the figures."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
MAIN = ["e25/fig_overview", "e25/fig_individual", "e25/fig_source", "e25/fig_length", "e26/fig_start",
        "e25/fig_capacity", "e25/fig_dispatch"]
SUPPLEMENT = [
    "e25/fig_history", "e15/fig_contract", "fig4_transfer", "fig5_cold_start_e8",
    "fig6_ratio_e8", "e12/fig_replacement", "fig3_ladders", "e14/fig_window_errors",
    "x04_anatomy", "fig1_concept", "figS1_views", "fig5_cold_start",
]


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def records(path):
    with (ROOT / "outputs" / path).open(encoding="utf-8", newline="") as file:
        yield from csv.DictReader(file)


def validate():
    hashes = read("checks/data.json")
    for path, expected in hashes.items():
        with (ROOT / path).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Data checksum mismatch in {path}")
    print(f"Verified {len(hashes)} data files.")


def check(got, wanted, label):
    if not math.isclose(got, wanted, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"{label} differs from the archived value ({got} versus {wanted})")


def comparisons():
    """Figure 3b pools absolute errors over common months, including zero intake."""
    study = read("outputs/e21/results.json")["runs"]["main"]
    for family, label, n in [("li", "Lithium-ion plants", 12), ("ps", "Pumped storage", 12),
                             ("act", "Home batteries", 6)]:
        tab = study[family]
        rows = [r for r in records(f"e21/main_{family}.csv") if int(r["n"]) >= n]
        rules = ["own", "kin"] if family == "act" else ["own", "kin", "other"]
        intake = math.fsum(float(r["c"]) for r in rows)
        check(len(rows), tab["late"]["months"], label)
        check(len({r["key"] for r in rows}), tab["late"]["series"], label)
        check(intake, tab["late"]["intake"], label)
        numbers = {}
        for rule in rules:
            ref = tab["late_cross" if rule == "other" else "late"]
            check(len(rows), ref["months"], label)
            err = math.fsum(abs(float(r[rule]) - float(r["c"])) for r in rows)
            numbers[rule] = 100 * err / intake
            check(numbers[rule], ref["rules"][rule]["pooled"], f"{label} {rule}")
        text = ", ".join(f"{r} {v:.2f}%" for r, v in numbers.items())
        print(f"{label} ({len(rows):,} months)  {text}")

    # Figure 5 pools the same errors by the origin of a starting estimate and the way the own record is added.
    study = read("outputs/e26/results.json")["families"]["li"]
    rows = list(records("e26/kernel_li.csv"))
    first = [r for r in rows if int(r["n"]) == 0]
    intake = math.fsum(float(r["c"]) for r in first)
    numbers = {}
    for rule in ("pub", "other", "kin"):
        numbers[rule] = 100 * math.fsum(abs(float(r[rule]) - float(r["c"])) for r in first) / intake
        check(numbers[rule], study["first"]["rules"][rule]["pooled"], f"First month {rule}")
    text = ", ".join(f"{r} {v:.2f}%" for r, v in numbers.items())
    print(f"Starting estimates alone, first month ({len(first):,} months)  {text}")
    for band, low, high in [("1-2", 1, 2), ("12+", 12, math.inf)]:
        part = [r for r in rows if low <= int(r["n"]) <= high]
        tab = study["by_n"][band]["all"]
        intake = math.fsum(float(r["c"]) for r in part)
        check(len(part), tab["months"], band)
        check(intake, tab["intake"], band)
        numbers = {}
        for rule in ("own", "kin", "kin_learned", "kin_bayes", "other_fixed", "other_bayes", "pub_fixed"):
            err = math.fsum(abs(float(r[rule]) - float(r["c"])) for r in part)
            numbers[rule] = 100 * err / intake
            check(numbers[rule], tab["rules"][rule]["pooled"], f"{band} {rule}")
        text = ", ".join(f"{r} {v:.2f}%" for r, v in numbers.items())
        print(f"Lithium-ion plants, {band} earlier records ({len(part):,} months)  {text}")

    pairs = list(records("e22/pairs.csv"))
    params = read("outputs/e24/results.json")["parameters"]
    check(len(pairs), read("outputs/e22/results.json")["paired"]["homes"], "Pair count")
    bills = {k: math.fsum(float(r[k + "_bill_aud"]) for r in pairs) / len(pairs)
             for k in ("kin", "known", "own")}
    for k in ("known", "own"):
        diff = bills["kin"] - bills[k]
        pct = 100 * diff / bills["kin"]
        check(diff, params[k + "_saving"]["aud"], k)
        check(pct, params[k + "_saving"]["percent"], k)
        print(f"Dispatch ({len(pairs)} pairs, 56 days)  {k} saved A${diff:.2f} ({pct:.2f}%) vs peers")


def command(cwd, *args):
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    env.pop("FLEET_VARIANT", None)
    subprocess.run([sys.executable, "-B", *args], cwd=cwd, env=env, check=True)


def tests():
    command(ROOT, "hpc/e21_test.py")
    for script in ["e22_link", "e23_heat", "e24_reread", "e25_figures", "e26_kernel"]:
        command(ROOT, f"hpc/{script}.py", "--self-test")


def render(full):
    import supplement
    dest = ROOT / "build"
    with TemporaryDirectory() as temp:
        work = Path(temp)
        for subdir in ("src", "data", "outputs"):
            (work / subdir).mkdir()
        for source in (ROOT / "src").glob("*.py"):
            shutil.copyfile(source, work / "src" / source.name)
        for path in read("checks/data.json"):
            (work / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / path, work / path)
        out = work / "outputs"
        (out / "tables").mkdir(exist_ok=True)
        command(work, "src/x56_figures.py")
        command(work, "src/x57_kernel.py", "figure", "text")
        figures = MAIN + (SUPPLEMENT if full else SUPPLEMENT[:1])
        if full:
            supplement.render(work)
        fragments = read("checks/typeset.json")
        selected = [f for f in fragments if full or f.startswith(("e25/", "e26/"))]
        for path in selected:
            normalized = (out / path).read_text(encoding="utf-8").encode("utf-8")
            if hashlib.sha256(normalized).hexdigest() != fragments[path]:
                raise ValueError(f"Typeset values differ in {path}")
        print(f"Matched {len(selected)} generated LaTeX files to the manuscript inputs.")
        for name in figures:
            if not (out / (name + ".pdf")).read_bytes().startswith(b"%PDF-"):
                raise ValueError(f"Invalid figure {name}")
        for path in selected + [f + ".pdf" for f in figures]:
            (dest / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(out / path, dest / path)
        print(f"Wrote {len(figures)} figures and {len(selected)} LaTeX files under {dest}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Check the data and comparisons without plotting")
    mode.add_argument("--all", action="store_true", help="Also run synthetic tests and render the full supplement")
    args = parser.parse_args()
    validate()
    comparisons()
    if args.all:
        tests()
    if not args.check:
        render(args.all)
