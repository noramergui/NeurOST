"""Map of the study regions: Gulf Stream and Azores side by side, at the same scale.

For each region: the 30 training patches with randomly drawn centres (1_data/draw_random_patches.py), with their total
number of training examples, and dashed, the evaluation patch (validation and test).

Usage, from the root of the repository:  python my_work/scripts/5_figures/plot_patch_map.py
Output: my_work/figures/general/patch_map.png
"""
import sys
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import numpy as np
import pandas as pd

from style import C, GREY, NAVY, REGION_COLOURS, REGION_NAMES, output_folder, plt

# map extent (lon_min, lon_max, lat_min, lat_max), same size for both regions
EXTENTS = {"gulf_stream": [-86, -34, 26, 48], "azores": [-54.5, -2.5, 19.5, 43]}
LONLAT = ccrs.PlateCarree()
TRAIN_COLOUR, EVAL_COLOUR = REGION_COLOURS["azores"], REGION_COLOURS["gulf_stream"]


def outline(grid):
    """lon, lat along the 4 edges of a (128, 128, 2) grid."""
    edge = np.concatenate([grid[0, :], grid[:, -1], grid[-1, ::-1], grid[::-1, 0]])
    return edge[:, 0], edge[:, 1]


def background(ax, extent, title):
    ax.set_extent(extent, crs=LONLAT)
    ax.add_feature(cfeature.NaturalEarthFeature("physical", "land", "10m"), facecolor="#E8E4DA", edgecolor="none")
    ax.add_feature(cfeature.NaturalEarthFeature("physical", "coastline", "10m"), facecolor="none", edgecolor=GREY,
                   lw=0.5)
    ax.set_facecolor("#F4F8FB")
    lines = ax.gridlines(draw_labels=True, x_inline=False, y_inline=False, color="#C5D3DD", lw=0.4, ls=":")
    lines.top_labels = lines.right_labels = False
    ax.set_title(title, loc="left")


def panel(ax, region):
    """Training patches (thin outlines; the darker, the more patches cover the place) and the evaluation patch."""
    background(ax, EXTENTS[region], REGION_NAMES[region])
    name = C.REGIONS[region]["train"]["examples"]
    grids = np.load(C.DATA / f"coord_grids_{name}.npy")
    for grid in grids:
        ax.fill(*outline(grid), color=TRAIN_COLOUR, alpha=0.06, lw=0, transform=LONLAT)
        ax.plot(*outline(grid), color=TRAIN_COLOUR, lw=0.8, alpha=0.7, transform=LONLAT)
    ax.plot(*zip(*[g[64, 64] for g in grids]), "o", color=TRAIN_COLOUR, ms=3, transform=LONLAT)
    examples = pd.read_csv(C.DATA / f"exemples_{name}.csv")
    n_train = int((examples.jeu == "train").sum())
    ax.text(0.02, 0.03, f"{len(grids)} training patches · {n_train:,} examples",
            transform=ax.transAxes, fontsize=11, color=NAVY, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.9))
    evaluation = C.evaluation_grid(region)
    ax.plot(*outline(evaluation), color=EVAL_COLOUR, lw=2.2, ls="--", transform=LONLAT)
    ax.text(*evaluation[64, 64], "val / test", color=EVAL_COLOUR, fontsize=10, fontweight="bold", ha="center",
            va="center", transform=LONLAT, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9))


def main():
    fig = plt.figure(figsize=(14, 4.9))
    for k, region in enumerate(C.REGIONS):
        centre = np.mean(EXTENTS[region][:2])
        panel(fig.add_subplot(1, 2, k + 1, projection=ccrs.Mercator(central_longitude=centre)), region)
    fig.tight_layout()
    output = output_folder() / "patch_map.png"
    fig.savefig(output, dpi=200)
    print("written", output)


if __name__ == "__main__":
    if sys.argv[1:]:  # this script takes no argument: print the help instead of running
        sys.exit(__doc__)
    main()
