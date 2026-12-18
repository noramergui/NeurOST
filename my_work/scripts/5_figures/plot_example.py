"""What an example is: the input and the target of one SWOT pass on one patch (the Gulf Stream test pass of
plot_maps.py, on the evaluation patch).

Two panels, SSH minus the median of KaRIn on the pass, same colours:
  1. input: the nadir SSH of the pass, averaged per 7.5 km cell, on day 15 of the 30-day sequence (the other 29 days
     of the SSH channel are empty);
  2. target: the KaRIn SSH of the same pass, averaged per 7.5 km cell.

Usage, from the root of the repository (after 1_data/build_examples.py):
    python my_work/scripts/5_figures/plot_example.py
Output: my_work/figures/general/example_input_target.png
"""
import sys

import numpy as np
import pandas as pd

from plot_maps import EXTENT, PASSES, cell_image
from style import C, GREY, REGION_NAMES, output_folder, plt

REGION = "gulf_stream"


def main():
    ds = C.examples(REGION, "eval", "test")
    i = int(np.flatnonzero(ds.meta.fichier.str.contains(PASSES[REGION]).values)[0])
    nadir = np.where(ds.inputs[i] != 0, ds.inputs[i], np.nan)          # (128, 128), north up
    karin = ds.karin_points(i)
    points = pd.DataFrame({"x_km": karin[:, 0] / 1e3, "y_km": karin[:, 1] / 1e3})
    median = np.median(karin[:, 2])
    target = cell_image(karin[:, 2] - median, points)
    limit = 1.2 * np.percentile(np.abs(karin[:, 2] - median), 98)
    style = dict(cmap="RdBu_r", vmin=-limit, vmax=limit, extent=EXTENT, interpolation="nearest")
    date = pd.Timestamp(ds.meta.t_debut.iat[i])

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.6), constrained_layout=True)
    axes[0].imshow(nadir - median, **style)
    axes[0].set_title(f"Input: nadir SSH of the pass\n{np.isfinite(nadir).sum()} cells, day 15 of 30 "
                      "(the other days are empty)", loc="left", fontsize=12)
    shown = axes[1].imshow(target, **style)
    axes[1].set_title(f"Target: KaRIn SSH of the same pass\n{len(karin)} cells", loc="left", fontsize=12)
    plt.colorbar(shown, ax=axes[1], shrink=0.8, label="SSH − median of KaRIn (m)")

    for ax in axes:
        ax.set_facecolor("#F2F2F2")
        ax.grid(False)
        ax.set_xlabel("x (km)")
    axes[0].set_ylabel("y (km)")
    fig.suptitle(f"One example: {REGION_NAMES[REGION]}, evaluation patch (960 km, 128 × 128 cells of 7.5 km), "
                 f"SWOT pass of {date:%Y-%m-%d}", x=0.01, ha="left", fontsize=13, color=GREY)
    output = output_folder() / "example_input_target.png"
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print("written", output)


if __name__ == "__main__":
    if sys.argv[1:]:  # this script takes no argument: print the help instead of running
        sys.exit(__doc__)
    main()
