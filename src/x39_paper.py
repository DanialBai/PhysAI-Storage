"""Draw the matched-specification replacement comparison from the CREATE summaries."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from matplotlib.transforms import Bbox

from xplot import plt, typography


def field_numbers(directory):
    def load(name):
        return json.loads((directory / name).read_text())
    van = load("vehicles.json")
    lock = load("vehicles_lock.json")
    repair = load("repairs.json")
    values = {"vanN": van["paired_vehicles"], "vanHorizon": van["horizon_days"],
              "vanSourceN": lock["source_devices"], "vanSourceTests": lock["source_test_days"],
              "vanWinOwn": van["german_wins"]["own"], "vanWinHold": van["german_wins"]["hold"],
              "repairAtRisk": repair["at_risk_forecast"], "repairCases": repair["cases"],
              "repairCensored": repair["coverage"]["forecast_censored"], "repairControls": repair["controls"]}
    for rule, label in (("hold", "Hold"), ("own", "Own"), ("german", "Source")):
        stats = van["errors_kwh"][rule]
        values["van"+label] = f"{stats['mean']:.2f}"
        values["vanMed"+label] = f"{stats['median']:.2f}"
    macros = [r"\newcommand{\%s}{%s}" % (name, value) for name, value in values.items()]
    (directory / "field_numbers.tex").write_text("\n".join(macros)+"\n", encoding="utf-8")


def specification_rows(base):
    with (base / "e11/key_comparisons.csv").open(newline="") as stream:
        rows = {(r["world"], r["target"], r["rule"]): r for r in csv.DictReader(stream)
                if r["train_sites"] == "30" and r["reference"] == "sheet"}
    lines = [r"\begin{tabular}{@{}llll@{}}", r"\toprule",
             r"Tariff & Mature source $\rightarrow$ target & First three years & Lifetime\\", r"\midrule"]
    for world, tariff in (("base", "Time-of-use"), ("flat", "Flat")):
        for target, rule, direction in (("battery", "borrow_h2", r"Slow hydrogen $\rightarrow$ battery"),
                                        ("battery", "borrow_h2fast", r"Fast hydrogen $\rightarrow$ battery"),
                                        ("h2", "borrow_battery", r"Battery $\rightarrow$ slow hydrogen")):
            r = rows[world, target, rule]
            cells = [tariff, direction]
            for period in ("early_per_year", "net_per_year"):
                point, low, high = (float(r[period+s]) for s in ("", "_lo", "_hi"))
                cells.append("$%.3f$ [$%.3f$, $%.3f$]" % (point, low, high))
            lines.append(" & ".join(cells) + r"\\")
    lines.extend((r"\bottomrule", r"\end{tabular}"))
    (base / "e12/specification_rows.tex").write_text("\n".join(lines)+"\n", encoding="utf-8")


def battery_impacts(base):
    with gzip.open(base / "e11/contrasts.csv.gz", "rt", newline="") as stream:
        rows = {(r["world"], r["rule"]): r for r in csv.DictReader(stream)
                if r["target"] == "battery" and r["train_sites"] == "30" and
                r["reference"] == "sheet" and
                ((r["world"] in ("base", "flat") and r["draws"] == "200") or
                 (r["world"].startswith("ens") and r["draws"] == "20"))}
    for r in rows.values():
        if not np.isclose(float(r["operating_per_year"]) - float(r["commitment_per_year"]),
                          float(r["net_per_year"]), rtol=0, atol=1e-8):
            raise ValueError("Net value must reconcile to operating value less committed payments")
    return rows


def economic_numbers(base, rows, *, contrasts_only=False):
    folder = base / "replacement_comparison"
    fast = rows["base", "borrow_h2fast"]

    def loss_and_gain(world):
        loss = -float(rows[world, "borrow_h2fast"]["net_per_year"])
        gain = float(rows[world, "borrow_h2"]["net_per_year"])
        if gain <= 0 or loss <= 0:
            raise ValueError(f"Both a loss and a gain are needed for the ratio in {world}")
        return loss, gain

    loss, gain = loss_and_gain("base")
    worlds = sorted({w for w, _ in rows if w.startswith("ens")})
    if len(worlds) != 100:
        raise ValueError("Expected 100 paired tariff scenarios")
    ratios = [scenario_loss / scenario_gain for scenario_loss, scenario_gain in map(loss_and_gain, worlds)]
    p05, median, p95 = np.percentile(ratios, [5, 50, 95])
    above_ten = int(np.count_nonzero(np.asarray(ratios) > 10))
    values = dict(lossGainRatio=f"{loss/gain:.1f}", excessLoss=f"{loss-gain:.2f}",
                  ensembleRatio=f"{median:.1f}", ensembleLower=f"{p05:.1f}",
                  ensembleUpper=f"{p95:.1f}", aboveTen=above_ten)
    if not contrasts_only:
        audit = json.loads((folder / "paired_uncertainty.json").read_text())
        ratio = audit["loss_to_gain"]
        excess = audit["excess_loss_per_home_year"]
        ensemble = audit["scenarios"]
        np.testing.assert_allclose([gain, loss, loss/gain, loss-gain, median, p05, p95, above_ten],
                                  [audit["slow_gain"]["estimate"], audit["fast_loss"]["estimate"],
                                   ratio["estimate"], excess["estimate"], ensemble["median"],
                                   ensemble["p05"], ensemble["p95"], ensemble["above_ten"]])
        if audit["nonpositive_bootstrap_gain"] or ratio["low"] is None:
            raise ValueError("The ratio interval requires an explicit review of zero denominators")
        values.update(ratioLower=f"{ratio['low']:.1f}", ratioUpper=f"{ratio['high']:.1f}",
                      excessLower=f"{excess['low']:.2f}", excessUpper=f"{excess['high']:.2f}")
    for name, suffix in (("extraHundred", ""), ("extraHundredLower", "_lo"), ("extraHundredUpper", "_hi")):
        values[name] = f"{100*float(fast['avoidable_per_home'+suffix]):.0f}"
    values["updatedHundred"] = f"{100*float(rows['base', 'adaptive_h2fast']['avoidable_per_home']):.0f}"
    folder.mkdir(exist_ok=True)
    flags = [r"\newif\ifpairedsourceinterval", r"\pairedsourceinterval" + ("false" if contrasts_only else "true")]
    text = "\n".join(flags + [r"\newcommand{\%s}{%s}" % item for item in values.items()])
    (folder / "summary.tex").write_text(text+"\n", encoding="utf-8")


@plt.style.context("default")
def draw(base, rows):
    # Original tight export bounds in inches. A fresh tight crop after a font
    # change would shift and rescale the plotted marks in the manuscript.
    crop_right, crop_top = 6.93875, 2.907356337
    pdf_bounds = Bbox.from_extents(-0.035085069, 0.167140842, crop_right, crop_top)
    png_bounds = Bbox.from_extents(-0.075861979, 0.166359592, crop_right, crop_top)
    # All figures are included at the same line width; the others are 7.2 in wide.
    type_scale = pdf_bounds.width / 7.2
    plt.rcParams.update({**typography(type_scale), "pdf.fonttype": 42,
                         "axes.spines.right": False, "axes.spines.top": False})
    fig, (money, actions) = plt.subplots(1, 2, sharey=True, figsize=(7.05, 3.05))
    fig.subplots_adjust(left=.195, right=.975, top=.87, bottom=.20, wspace=.23)
    policies = [("borrow_h2", "Slower source", "o", "#246587"),
                ("borrow_h2fast", "Faster source", "s", "#A6441C"),
                ("adaptive_h2fast", "Faster, updated locally", "D", "#346F65")]
    positions, labels = [], []
    for world, top, tariff in (("base", 6, "Time-of-use tariff"), ("flat", 2, "Flat tariff")):
        money.text(-.035, top+.68, tariff, transform=money.get_yaxis_transform(), ha="right",
                   weight="bold", va="center", clip_on=False)
        for off, (rule, label, marker, color) in enumerate(policies):
            y = top-off
            positions.append(y)
            labels.append(label)
            r = rows[world, rule]
            for ax, metric, scale, pad, decimals in (
                    (money, "net_per_year", 1, .45, 2), (actions, "avoidable_per_home", 100, 1.4, 1)):
                value, low, high = (scale*float(r[metric+s]) for s in ("", "_lo", "_hi"))
                ax.errorbar(value, y, xerr=[[value-low], [high-value]], fmt=marker, color=color,
                            capsize=2.5, markersize=4.0, linewidth=1.3)
                amount = f"{value:+.{decimals}f}".replace("-", "\u2212")
                ax.text(high+pad, y, amount, ha="left", va="center", color=color,
                        fontsize=plt.rcParams["ytick.labelsize"])
    money.set_yticks(positions, labels)
    money.set_ylim(-.56, 7.03)
    money.set_xlim(-20, 5.6)
    money.set_xticks([-20, -15, -10, -5, 0])
    money.set_title("a   Lifetime net value", loc="left", fontsize=10 * type_scale, weight="bold")
    money.set_xlabel("A$ per exposed home-year")
    actions.set_xlim(-2, 86)
    actions.set_xticks([0, 20, 40, 60, 80])
    actions.set_title("b   Avoidable replacements", loc="left", fontsize=10 * type_scale, weight="bold")
    actions.set_xlabel("Additional events per 100 homes")
    for ax in (money, actions):
        ax.axvline(0, color=".40", lw=.8, zorder=0)
        ax.axhline(3.34, color="#CBD1D2", lw=.6, zorder=0)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=6)
        ax.tick_params(axis="x", length=2.7)
    destination = base / "e12"
    destination.mkdir(exist_ok=True)
    for suffix, bounds in (("pdf", pdf_bounds), ("png", png_bounds)):
        fig.savefig(destination / ("fig_replacement." + suffix), dpi=240, bbox_inches=bounds)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contrasts-only", action="store_true",
                        help="Use the E11 export alone and omit the joint household bootstrap interval")
    args = parser.parse_args()
    base = Path(__file__).resolve().parents[1] / "outputs"
    rows = battery_impacts(base)
    economic_numbers(base, rows, contrasts_only=args.contrasts_only)
    draw(base, rows)
    specification_rows(base)
    field_numbers(base / "e12")
