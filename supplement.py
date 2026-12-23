"""Render supplementary figures and tables from the released results, in a scratch copy."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _macros(path, prefix, values):
    text = "".join(r"\newcommand{\%s%s}{%s}" % (prefix, k, v) + "\n" for k, v in values.items())
    path.write_text(text, encoding="utf-8")


def _table(path, columns, header, rows):
    lines = [r"\begin{tabular}{@{}" + columns + r"@{}}\toprule", header + r"\\ \midrule"]
    lines.extend(" & ".join(row) + r" \\" for row in rows)
    lines.append(r"\bottomrule\end{tabular}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _windows(folder):
    """Formatting from x45, independent of the external metadata receipts."""
    ferc = _read(folder / "financial_feasibility.json")
    win = _read(folder / "window_results.json")
    forecasts = _read(folder / "window_predictions.json")["forecasts"]
    donors = {f["site"]: len(f["donors"]) for f in forecasts}
    rows = win["rows"]
    if ferc["passed_named_panel"] or win["n_scored"] != len(rows):
        raise ValueError("Unexpected field cohort")
    flow = sum(r["site"] in {"Avista", "EPRI_VRF1", "SnoPUDMESA2"} for r in rows)
    days = [r["days"] for r in rows]
    values = dict(finSites=ferc["named_three_year_sites"], finUtilities=ferc["three_year_utilities"],
                  fieldSites=win["total_systems"], fieldN=len(rows), fieldWindows=win["n_windows"],
                  fieldFlow=flow, fieldLi=len(rows) - flow,
                  fieldWon=sum(r["errors_pp"]["source"] < r["errors_pp"]["hold"] for r in rows),
                  fieldOwnWon=sum(r["errors_pp"]["source"] < r["errors_pp"]["own"] for r in rows),
                  minDay=f"{min(days):.0f}", maxDay=f"{max(days):.0f}",
                  overOne=sum(r["observed"] > 1 for r in rows))
    rules = ("hold", "own", "source")
    for rule in rules:
        for stat in ("mean", "median"):
            values[rule + stat.title()] = f"{win['errors_pp'][rule][stat]:.2f}"
    _macros(folder / "field_numbers.tex", "nc", values)
    _table(folder / "window_rows.tex", "lrrrrrr",
           r"Target & Donors & Days ahead & Observed (\%) & Persistence & Own trend & Borrowed trend",
           ([r["site"].replace("_", r"\_"), str(donors[r["site"]]), f"{r['days']:.1f}",
             f"{100 * r['observed']:.1f}", *(f"{r['errors_pp'][k]:.2f}" for k in rules)] for r in rows))


def _contracts(folder):
    """Formatting from x43, using the released paired estimates and intervals."""
    data = _read(folder / "results.json")
    estimates = {(r["tariff"], r["refund"], r["source"], r["metric"]): r for r in data["rows"]}
    effects = {r["tariff"]: r for r in data["interactions"] if r["source"] == "fast"}

    def interval(r):
        return f"{r['mean']:.2f} ({r['low']:.2f}, {r['high']:.2f})"

    rows = []
    for tariff, label in (("base", "TOU"), ("flat", "Flat")):
        for refund in (0, .5, 1):
            for source in ("matched", "fast"):
                m = {k: estimates[tariff, refund, source, k] for k in
                     ("operating", "payments", "net", "purchases", "avoidable", "early")}
                rows.append([label, f"{100 * refund:g}", source, f"{m['operating']['mean']:.2f}",
                             f"{m['payments']['mean']:.2f}", interval(m["net"]),
                             f"{m['purchases']['mean']:.1f}", f"{m['avoidable']['mean']:.1f}",
                             interval(m["early"])])
    _table(folder / "contract_rows.tex", "lrlrrrrrr",
           r"Tariff & Refund (\%) & Source & Operating & Payments & Net (95\% interval) & "
           r"Purchases & Avoidable & Early (95\% interval)", rows)
    values = {}
    for prefix, row in (("interaction", effects["base"]), ("fastFull", estimates["base", 1, "fast", "net"]),
                        ("fastHalf", estimates["base", .5, "fast", "net"]), ("flat", effects["flat"])):
        values["flatInteraction" if prefix == "flat" else prefix] = f"{row['mean']:.2f}"
        if prefix != "fastHalf":
            values[prefix + "Lo"] = f"{row['low']:.2f}"
            values[prefix + "Hi"] = f"{row['high']:.2f}"
    for name, refund, metric, precision in (
        ("FullPay", 1, "payments", 2), ("FullOp", 1, "operating", 2),
        ("ZeroBuy", 0, "purchases", 1), ("FullBuy", 1, "purchases", 1),
        ("ZeroAvoid", 0, "avoidable", 1), ("FullAvoid", 1, "avoidable", 1),
    ):
        values[name] = f"{estimates['base', refund, 'fast', metric]['mean']:.{precision}f}"
    _macros(folder / "contract_numbers.tex", "contract", values)


def _sensitivity(runs, folder):
    """Formatting from x46 without repeating the household bootstrap."""
    worlds = _read(runs / "x46_specification_sensitivity" / "summary.json")["worlds"]
    if worlds["base"]["exposure"] != worlds["flat"]["exposure"]:
        raise ValueError("Tariffs have different exposure")
    values = {k.title().replace("_", ""): f"{v:,}" for k, v in worlds["base"]["exposure"].items()}
    for prefix, result in (("BaseGain", worlds["base"]["informed_minus_primary"]),
                           ("BaseMatched", worlds["base"]["matched_minus_informed"]),
                           ("FlatMatched", worlds["flat"]["matched_minus_informed"])):
        for suffix, field in (("", "estimate"), ("Lo", "low"), ("Hi", "high")):
            values[prefix + suffix] = f"{result[field]:.2f}"
    _macros(folder / "specification_sensitivity.tex", "sens", values)


def render(root: Path):
    """Run only on an isolated copy. The caller renders E25, including Supplementary Fig. 1."""
    runs = root / "data" / "runs"
    out = root / "outputs"
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    env.pop("FLEET_VARIANT", None)

    def run(script, *args):
        print("Rendering", script, *args, flush=True)
        subprocess.run([sys.executable, "-B", root / "src" / script, *args],
                       cwd=root, env=env, check=True, stdout=subprocess.DEVNULL)

    # The original plotter skips any missing sensitivity run. Require all six.
    for variant in ("rot1", "rot2", "fit034", "fit065", "kappa2", "walk2"):
        path = runs / "variants" / variant / "x21_transfer" / "summary.json"
        if not path.is_file():
            raise FileNotFoundError(path)
    run("x04_plots.py")
    run("x24_figures.py", "fig1", "fig3", "fig4", "fig5", "fig5e", "fig6e", "figS1")
    run("x25_robustness.py")
    run("x26_tables.py")
    run("x28_tables.py")
    run("x29_flat.py")
    if not _read(runs / "x29_flat" / "summary.json")["complete"]:
        raise ValueError("Incomplete single-rate comparison")
    for labels in ("x30_net", "x30_netc"):
        run("x31_net_evaluate.py", "--tables", "--labels", labels)
    run("x39_paper.py")
    run("x41_e13_numbers.py")
    _windows(out / "e14")
    _contracts(out / "e15")
    _sensitivity(runs, out / "replacement_comparison")
    # x44 uses the original cluster layout. Stage only its aggregate input.
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "outputs" / "field_validation" / "e15"
        stage.mkdir(parents=True)
        shutil.copyfile(out / "e15" / "results.json", stage / "results.json")
        run("x44_contract_figure.py", tmp)
        shutil.copyfile(stage / "fig_contract.pdf", out / "e15" / "fig_contract.pdf")
    run("x47_field_figure.py", out / "e14" / "window_results.json", out / "e14")
    run("x49_body_numbers.py")
    run("x51_revision.py")
    run("x54_checks.py")
    run("x55_reread.py")
