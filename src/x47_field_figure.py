"""Plot every scored E14 system and the influence of MESA 1 on the mean error."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


METHODS = (
    ("hold", "Hold latest value", "o", "#35495C"),
    ("own", "Site's own trend", "^", "#AC592E"),
    ("source", "Cross-technology trend", "s", "#167873"),
)


def plot(results, output):
    scored = json.loads(results.read_text(encoding="utf-8"))
    rows = scored["rows"]
    sites = [r["site"] for r in rows]
    if len(sites) < 2 or len(set(sites)) != len(sites) or len(rows) != scored["n_scored"] or sites.count("SnoPUDMESA1") != 1:
        raise ValueError("Expected one scored forecast for each system, including SnoPUDMESA1")
    errors = np.array([[r["errors_pp"][key] for key, *_ in METHODS] for r in rows])
    actual = np.array([r["observed"] for r in rows])[:, None]
    predicted = np.array([[r["predicted"][key] for key, *_ in METHODS] for r in rows])
    np.testing.assert_allclose(errors, 100 * np.abs(predicted - actual))
    full = errors.mean(axis=0)
    np.testing.assert_allclose(full, [scored["errors_pp"][key]["mean"] for key, *_ in METHODS])
    other = errors[np.array(sites) != "SnoPUDMESA1"].mean(axis=0)
    labels = [s.replace("EPRI_", "EPRI ").replace("SnoPUDMESA", "SnoPUD MESA ") for s in sites]
    y = np.arange(len(sites))
    output.mkdir(parents=True, exist_ok=True)
    style = {"font.size": 8.5, "pdf.fonttype": 42, "axes.spines.top": False,
             "axes.spines.right": False, "axes.linewidth": .65, "axes.axisbelow": True}
    with plt.rc_context(style):
        fig, (site_ax, mean_ax) = plt.subplots(
            1, 2, figsize=(7.15, 3.05), gridspec_kw={"width_ratios": (1.72, 1)}
        )
        fig.subplots_adjust(left=.158, right=.976, bottom=.175, top=.765, wspace=.37)
        legend = []
        for i, (_, label, marker, color) in enumerate(METHODS):
            site_ax.plot(errors[:, i], y + (i - 1) * .16, marker=marker, linestyle="none",
                         markersize=5.2, color=color, markeredgewidth=.65)
            mean_ax.plot([0, 1], [full[i], other[i]], marker=marker, color=color,
                         markersize=5.2, linewidth=1.25)
            for x, value, offset, align in ((0, full[i], -6, "right"), (1, other[i], 6, "left")):
                mean_ax.annotate(f"{value:.2f}", (x, value), xytext=(offset, 0),
                                 textcoords="offset points", ha=align, va="center",
                                 fontsize=7.8, color=color)
            legend.append(Line2D([], [], color=color, marker=marker, linestyle="none",
                                 markersize=5.5, label=label))
        fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.52, .995),
                   ncol=3, frameon=False, handletextpad=.3, columnspacing=1.6)
        site_ax.set_title("a   Error at each system", loc="left", fontsize=10, fontweight="bold")
        site_ax.set_yticks(y, labels)
        site_ax.set_ylim(len(sites) - .55, -.55)
        site_ax.set_xlim(-2, max(75, 5 * np.ceil(errors.max() / 5)) + 1)
        site_ax.set_xticks(np.arange(0, site_ax.get_xlim()[1], 15))
        site_ax.set_xlabel("Absolute error (percentage points)")
        site_ax.tick_params(axis="y", length=0, pad=5)
        site_ax.grid(axis="x", color="#DFE3E4", linewidth=.55)
        for boundary in y[:-1] + .5:
            site_ax.axhline(boundary, color="#E9ECEC", linewidth=.5, zorder=0)
        mean_ax.set_title("b   Mean across systems", loc="left", fontsize=10, fontweight="bold")
        mean_ax.set_xlim(-.50, 1.43)
        mean_ax.set_ylim(0, 5 * np.ceil(max(full.max(), other.max()) / 5) + 1)
        mean_ax.set_xticks([0, 1], ["All systems", "Without MESA 1"])
        mean_ax.set_ylabel("Mean absolute error (percentage points)", fontsize=8)
        mean_ax.grid(axis="y", color="#DFE3E4", linewidth=.55)
        fig.savefig(output / "fig_window_errors.pdf", metadata={"CreationDate": None})
        plt.close(fig)

    (output / "window_influence.tex").write_text(
        "".join(r"\newcommand{\other" + key.title() + "Mean}{" + f"{value:.2f}" + "}\n"
                for (key, *_), value in zip(METHODS, other)),
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Frozen E14 window_results.json")
    parser.add_argument("output", type=Path, help="Directory for the figure and influence estimates")
    args = parser.parse_args()
    plot(args.results, args.output)
