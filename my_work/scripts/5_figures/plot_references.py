"""The references of part 1 and part 2, without and with SST, with the tracks of the satellites given to the network.

Two figures, one row per region, on the same test passes as plot_maps.py:
  references_1_nadir.png   original NeurOST with the nadir track of the pass alone (day 15), SSH only, then SSH + SST
                           (30 days of MUR SST); experiments one_nadir_ssh and one_nadir_ssh_sst
  references_2_nadirs.png  original NeurOST with the SWOT nadir and Sentinel-6 tracks of the 30 days, SSH only, then
                           SSH + SST; experiments two_nadirs_ssh and two_nadirs_ssh_sst. Computed on the evaluation
                           patch alone, without merging neighbouring patches (unlike the reference map).
Panels: SSH only, SSH + SST, KaRIn truth of the day. Black dots: track of the pass; grey dots: the other tracks of the
30 days. The SSH is shown minus the median of KaRIn on the pass, with the same colours in the three panels of a row.

Usage, from the root of the repository (after 4_analysis/evaluate_test_passes.py):
    python my_work/scripts/5_figures/plot_references.py
Outputs: my_work/figures/general/references_1_nadir.png and references_2_nadirs.png
"""
import numpy as np
import pandas as pd

from plot_maps import EXTENT, PASSES, cell_image, load, track_km
from style import C, GREY, REGION_NAMES, number, output_folder, plt

# file: (experiment SSH only, experiment SSH + SST, short label for the panels, tracks given to the network)
FIGURES = {"references_1_nadir": ("one_nadir_ssh", "one_nadir_ssh_sst", "1 nadir", "track of the pass"),
           "references_2_nadirs": ("two_nadirs_ssh", "two_nadirs_ssh_sst", "2 nadirs",
                                   "SWOT nadir + Sentinel-6, 30 days")}


def draw_row(axes, region, ssh_only, with_sst, label):
    maps, points = load(ssh_only, region)
    maps_sst, points_sst = load(with_sst, region)
    i = int(np.flatnonzero([PASSES[region] in f for f in maps["files"]])[0])
    assert maps_sst["files"][i] == maps["files"][i], "not the same test pass"
    p, p_sst = points[points.example == i], points_sst[points_sst.example == i]
    rmse = lambda q: 100 * np.sqrt(np.mean((q.before - q.truth) ** 2))
    median = np.median(p.truth)
    limit = 1.2 * np.percentile(np.abs(p.truth - median), 98)
    truth = cell_image(p.truth.values - median, p)
    swath = np.isfinite(truth)
    date = pd.Timestamp(str(maps["dates"][i]))

    panels = [(maps["before"][i] - median, f"{REGION_NAMES[region]}: {label}, SSH only\nRMSE {number(rmse(p))} cm"),
              (maps_sst["before"][i] - median, f"{label}, SSH + SST\nRMSE {number(rmse(p_sst))} cm"),
              (truth, f"KaRIn truth\n{date:%Y-%m-%d}")]
    for ax, (image, title) in zip(axes, panels):
        shown = ax.imshow(image, cmap="RdBu_r", vmin=-limit, vmax=limit, extent=EXTENT)
        ax.set_title(title, loc="left", fontsize=12)
        if ax is not axes[2]:
            other_days = maps["all_tracks"][i] & ~maps["pass_track"][i]
            ax.plot(*track_km(other_days), ".", color="#8A8A8A", ms=0.8)
        ax.plot(*track_km(maps["pass_track"][i]), "k.", ms=1.2)
        ax.contour(swath, levels=[0.5], colors=GREY, linewidths=0.8, extent=EXTENT, origin="upper")
        ax.grid(False)
        ax.set_xlabel("x (km)")
    axes[0].set_ylabel("y (km)")
    plt.colorbar(shown, ax=axes[2], shrink=0.8, label="SSH − median of KaRIn (m)")


def main():
    for name, (ssh_only, with_sst, label, tracks) in FIGURES.items():
        fig, axes = plt.subplots(2, 3, figsize=(16.5, 10.5), constrained_layout=True)
        for row, region in enumerate(C.REGIONS):
            draw_row(axes[row], region, ssh_only, with_sst, label)
        fig.suptitle(f"Original NeurOST, {label} ({tracks}): without and with SST · one test pass per region",
                     x=0.01, ha="left", fontsize=13, color=GREY)
        output = output_folder() / f"{name}.png"
        fig.savefig(output, dpi=150)
        plt.close(fig)
        print("written", output)


if __name__ == "__main__":
    main()
