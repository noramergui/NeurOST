"""Output maps of one experiment on one test pass per region (the same passes for every experiment, so that the
experiments can be compared by eye).

One row per region, four panels:
  1. the truth: KaRIn SSH under the swath;
  2. the reference on the whole patch: for part 1 (1 nadir), the original NeurOST with the same inputs; for part 2,
     the reference map;
  3. the map after fine-tuning (seed 0);
  4. the error after fine-tuning under the swath, prediction (seed 0) - KaRIn.
Black dots: nadir track of the pass (the 30-day tracks of the 2-nadir experiments are in plot_references.py).
The SSH is shown minus the median of KaRIn on the pass, with the same colours in the three SSH panels.

Usage, from the root of the repository (after 4_analysis/evaluate_test_passes.py):
    python my_work/scripts/5_figures/plot_maps.py <experiment>           (or "all")
    python my_work/scripts/5_figures/plot_maps.py <experiment> --all-passes
Outputs: my_work/figures/<experiment>/maps.png, or with --all-passes one figure per test pass in
my_work/figures/<experiment>/passes_<region>/
"""
import argparse

import numpy as np
import pandas as pd

from style import C, GREY, REGION_NAMES, number, output_folder, plt

FOLDER = C.DATA / "analyses" / "test_passes"
# default passes: Gulf Stream on 10/02/2024; Azores on 08/02/2024 (same season, improved by every experiment)
PASSES = {"gulf_stream": "20240210T021041", "azores": "20240208T002646"}
EXTENT = [-C.L / 2e3, C.L / 2e3, -C.L / 2e3, C.L / 2e3]            # patch in km


def cell_image(values, points):
    """(128, 128) image with the values at the cells of the KaRIn points, NaN elsewhere."""
    image = np.full((C.N, C.N), np.nan)
    cols = np.rint((points.x_km.values * 1e3 + C.L / 2) * (C.N - 1) / C.L).astype(int)
    rows = np.rint((C.L / 2 - points.y_km.values * 1e3) * (C.N - 1) / C.L).astype(int)
    image[rows, cols] = values
    return image


def track_km(mask):
    """Centres (x, y) in km of the cells of a boolean (128, 128) mask."""
    rows, cols = np.nonzero(mask)
    cell = C.L / 1e3 / C.N
    return -C.L / 2e3 + cell * (cols + 0.5), C.L / 2e3 - cell * (rows + 0.5)


def draw_row(axes, experiment, region, i, maps, points):
    """The four panels of test pass i."""
    # part 1: the reference is the original NeurOST with one track; part 2: the reference map
    one_nadir = C.EXPERIMENTS[experiment]["inputs"] == "one_nadir"
    start = "before" if one_nadir else "reference"
    start_name = "Original NeurOST (1-nadir reference)" if one_nadir else "Reference map"
    p = points[points.example == i]
    rmse = lambda column: 100 * np.sqrt(np.mean((p[column] - p.truth) ** 2))
    median = np.median(p.truth)
    limit = 1.2 * np.percentile(np.abs(p.truth - median), 98)

    truth = cell_image(p.truth.values - median, p)
    swath = np.isfinite(truth)
    error = cell_image(p.seed0 - p.truth, p)               # error after fine-tuning, at the KaRIn cells
    date = pd.Timestamp(str(maps["dates"][i]))
    panels = [(truth, f"{REGION_NAMES[region]}, {date:%Y-%m-%d}\nKaRIn (truth)"),
              (maps[start][i] - median, f"{start_name}\nRMSE {number(rmse(start))} cm"),
              (maps["seed0"][i] - median, f"After fine-tuning (seed 0)\nRMSE {number(rmse('seed0'))} cm")]
    for ax, (image, title) in zip(axes, panels):
        shown = ax.imshow(image, cmap="RdBu_r", vmin=-limit, vmax=limit, extent=EXTENT)
        ax.set_title(title, loc="left", fontsize=12)
    plt.colorbar(shown, ax=axes[2], shrink=0.8, label="SSH − median of KaRIn (m)")
    error_limit = np.nanpercentile(np.abs(error), 98)
    shown = axes[3].imshow(error, cmap="PuOr_r", vmin=-error_limit, vmax=error_limit, extent=EXTENT)
    axes[3].set_title("Error after fine-tuning\nunder the swath", loc="left", fontsize=12)
    plt.colorbar(shown, ax=axes[3], shrink=0.8, label="prediction − KaRIn (m)")
    for ax in axes:
        ax.plot(*track_km(maps["pass_track"][i]), "k.", ms=1.2)
        ax.contour(swath, levels=[0.5], colors=GREY, linewidths=0.8, extent=EXTENT, origin="upper")
        ax.grid(False)
        ax.set_xlabel("x (km)")
    axes[0].set_ylabel("y (km)")


def load(experiment, region):
    maps = np.load(FOLDER / f"{experiment}_{region}_maps.npz")
    points = pd.read_parquet(FOLDER / f"{experiment}_{region}_points.parquet")
    return maps, points


def main_figure(experiment):
    fig, axes = plt.subplots(2, 4, figsize=(21, 10.5), constrained_layout=True)
    for row, region in enumerate(C.REGIONS):
        maps, points = load(experiment, region)
        i = int(np.flatnonzero([PASSES[region] in f for f in maps["files"]])[0])
        draw_row(axes[row], experiment, region, i, maps, points)
    fig.suptitle(f"{C.EXPERIMENTS[experiment]['label']} · one test pass per region", x=0.01, ha="left",
                 fontsize=13, color=GREY)
    output = output_folder(experiment) / "maps.png"
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print("written", output)


def all_passes(experiment):
    for region in C.REGIONS:
        maps, points = load(experiment, region)
        folder = output_folder(experiment) / f"passes_{region}"
        folder.mkdir(exist_ok=True)
        for i in range(len(maps["files"])):
            fig, axes = plt.subplots(1, 4, figsize=(21, 5.5), constrained_layout=True)
            draw_row(axes, experiment, region, i, maps, points)
            fig.savefig(folder / f"{i + 1:03d}_{pd.Timestamp(str(maps["dates"][i])):%Y-%m-%d}.png", dpi=110)
            plt.close(fig)
        print("written", folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=[*C.EXPERIMENTS, "all"])
    parser.add_argument("--all-passes", action="store_true", help="one figure per test pass")
    args = parser.parse_args()
    for experiment in C.EXPERIMENTS if args.experiment == "all" else [args.experiment]:
        all_passes(experiment) if args.all_passes else main_figure(experiment)
