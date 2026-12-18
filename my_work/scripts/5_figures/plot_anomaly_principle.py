"""How the anomaly experiment works, on the Gulf Stream test pass of plot_maps.py (seed 0).

Four panels, from left to right:
  1. the reference map h_ref (2-nadir + SST NeurOST map of the day), on the whole patch;
  2. the input of the network: h_nadir - h_ref, on the nadir track of the pass only;
  3. the output of the network: the predicted anomaly, on the whole patch;
  4. the final product: h_ref + predicted anomaly.
Panels 1 and 4 (SSH minus the median of KaRIn on the pass) share their colours, and so do panels 2 and 3 (anomalies).
Grey outline (panels 1, 3, 4): KaRIn swath of the pass, where the target (h_KaRIn - h_ref) is known.

Usage, from the root of the repository (after 4_analysis/evaluate_test_passes.py anomalies):
    python my_work/scripts/5_figures/plot_anomaly_principle.py
Output: my_work/figures/anomalies/anomaly_principle.png
"""
import sys

import numpy as np
import pandas as pd

from plot_anomaly_example import nadir_cells
from plot_maps import EXTENT, FOLDER, PASSES, cell_image
from style import C, GREY, REGION_NAMES, output_folder, plt

EXPERIMENT, REGION = "anomalies", "gulf_stream"


def main():
    ds = C.AnomalyDataset(REGION, "eval", "test")
    maps = np.load(FOLDER / f"{EXPERIMENT}_{REGION}_maps.npz")
    points = pd.read_parquet(FOLDER / f"{EXPERIMENT}_{REGION}_points.parquet")
    i = int(np.flatnonzero([PASSES[REGION] in f for f in maps["files"]])[0])
    p = points[points.example == i]
    swath = np.isfinite(cell_image(p.truth.values, p))
    median = np.median(p.truth)
    reference, product = maps["reference"][i] - median, maps["seed0"][i] - median
    anomaly = maps["seed0"][i] - maps["reference"][i]
    xn, yn, nadir_anomaly = nadir_cells(ds.anomalies(i)[0])
    ssh_limit = 1.2 * np.percentile(np.abs(p.truth - median), 98)
    anomaly_limit = np.nanpercentile(np.abs(np.r_[nadir_anomaly, (p.truth - p.reference).values]), 98)
    ssh_style = dict(cmap="RdBu_r", vmin=-ssh_limit, vmax=ssh_limit, extent=EXTENT)
    anomaly_style = dict(cmap="PuOr_r", vmin=-anomaly_limit, vmax=anomaly_limit)
    date = pd.Timestamp(str(maps["dates"][i]))

    fig, axes = plt.subplots(1, 4, figsize=(22, 6.4), constrained_layout=True)
    axes[0].imshow(reference, **ssh_style)
    axes[0].set_title("1. Reference map h_ref\n(2 nadirs + SST, 30 days)", loc="left", fontsize=12)
    axes[1].scatter(xn, yn, c=nadir_anomaly, s=40, marker="s", linewidths=0, **anomaly_style)
    axes[1].set_facecolor("#F2F2F2")
    axes[1].set_title("2. Input: h_nadir − h_ref\non the track of the day only", loc="left", fontsize=12)
    shown = axes[2].imshow(anomaly, extent=EXTENT, **anomaly_style)
    axes[2].set_title("3. Output: predicted anomaly\non the whole patch", loc="left", fontsize=12)
    plt.colorbar(shown, ax=axes[1:3], shrink=0.8, label="anomaly (m)")
    shown = axes[3].imshow(product, **ssh_style)
    axes[3].set_title("4. Product: h_ref + predicted anomaly\n(= 1 + 3)", loc="left", fontsize=12)
    plt.colorbar(shown, ax=[axes[0], axes[3]], shrink=0.8, label="SSH − median of KaRIn (m)", location="right")
    for ax in axes:
        if ax is not axes[1]:                     # on panel 2 the outline would hide the track
            ax.contour(swath, levels=[0.5], colors=GREY, linewidths=0.9, extent=EXTENT, origin="upper")
        ax.set_xlim(EXTENT[:2])
        ax.set_ylim(EXTENT[2:])
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_xlabel("x (km)")
    axes[0].set_ylabel("y (km)")
    fig.suptitle(f"Learning the anomalies: what the network gets and what it returns · {REGION_NAMES[REGION]}, "
                 f"test pass of {date:%Y-%m-%d}, seed 0 · grey outline: KaRIn swath", x=0.01, ha="left",
                 fontsize=13, color=GREY)
    output = output_folder(EXPERIMENT) / "anomaly_principle.png"
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print("written", output)


if __name__ == "__main__":
    if sys.argv[1:]:  # this script takes no argument: print the help instead of running
        sys.exit(__doc__)
    main()
