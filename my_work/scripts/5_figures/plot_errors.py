"""Test RMSE of one experiment, by period and by distance to the nadir, in both regions.

Bars: the starting point(s) of the experiment (same curves as in the other figures) and the fine-tuned network (mean
of the 3 seeds; the black tick shows the min-max of the seeds). Above the fine-tuned bar: the change of RMSE compared
with the reference (negative = better): the original NeurOST for part 1, the reference map for part 2.

Usage, from the root of the repository (after 4_analysis/error_statistics.py):
    python my_work/scripts/5_figures/plot_errors.py <experiment>        (or "all")
Output: my_work/figures/<experiment>/errors.png
"""
import argparse

import numpy as np
import pandas as pd

from style import C, CURVE_COLOURS, GREY, REGION_NAMES, curve_names, number, output_folder, plt

FOLDER = C.DATA / "analyses" / "test_passes"
PERIODS = ["Jan–Feb 2024", "Aug–Oct 2024", "Apr–May 2025"]
DISTANCES = ["8–15 km", "15–25 km", "25–35 km", "35–50 km", "50–64 km"]


def compared_with(experiment):
    """Key of the bar the fine-tuned network is compared with."""
    return "before" if C.EXPERIMENTS[experiment]["inputs"] == "one_nadir" else "reference"


def draw_bars(ax, table, groups, baselines, versus, title):
    """Grouped bars for the rows `groups` of the error table."""
    table = table.set_index("group").loc[groups]
    names = baselines + [("seed0", "after fine-tuning (mean of the 3 seeds)")]
    width = 0.8 / len(names)
    x = np.arange(len(groups))
    for k, (key, label) in enumerate(names):
        position = x + (k - (len(names) - 1) / 2) * width
        values = table.fine_tuned if key == "seed0" else table[key]
        ax.bar(position, values, width, color=CURVE_COLOURS[key], label=label)
        if key == "seed0":
            seeds = table[["seed0", "seed1", "seed2"]]
            ax.vlines(position, seeds.min(axis=1), seeds.max(axis=1), color="black", lw=1.5)
            change = 100 * (table.fine_tuned / table[versus] - 1)
            for p, v, c in zip(position, values, change):
                ax.text(p, v * 1.02, f"{'+' if c > 0 else '−' if c < 0 else ''}{number(abs(c), 0)} %".replace("−0 ", "0 ").replace("+0 ", "0 "), ha="center", va="bottom",
                        fontsize=10, color="black")
    ax.set_xticks(x, groups)
    ax.set_ylabel("RMSE (cm)")
    ax.set_title(title, loc="left")
    ax.grid(axis="x", visible=False)


def plot(experiment):
    baselines = [c for c in curve_names(experiment) if c[0] != "seed0"]
    versus = compared_with(experiment)
    versus_name = dict(baselines)[versus]
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), constrained_layout=True,
                             gridspec_kw=dict(width_ratios=[3, 5]))
    for row, region in enumerate(C.REGIONS):
        table = pd.read_csv(FOLDER / f"{experiment}_{region}_errors.csv")
        whole = table.set_index("group").loc["whole swath"]
        name = REGION_NAMES[region]
        draw_bars(axes[row, 0], table, PERIODS, baselines, versus,
                  f"{name}: per test period\n(whole swath: {number(whole[versus])} → {number(whole.fine_tuned)} cm)")
        draw_bars(axes[row, 1], table, DISTANCES, baselines, versus, f"{name}: per distance to the nadir\n")
        axes[row, 1].set_xlabel("distance to the nadir")
    axes[0, 1].legend(loc="upper left")
    fig.suptitle(f"{C.EXPERIMENTS[experiment]['label']} · RMSE on the test passes · "
                 f"percentage = change of RMSE compared with the {versus_name}", x=0.01, ha="left", fontsize=13, color=GREY)
    output = output_folder(experiment) / "errors.png"
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print("written", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=[*C.EXPERIMENTS, "all"])
    args = parser.parse_args()
    for experiment in C.EXPERIMENTS if args.experiment == "all" else [args.experiment]:
        plot(experiment)
