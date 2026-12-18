"""What the network does in the anomaly experiment, on one test pass per region (the same passes as plot_maps.py).

One row per region, four panels, all in metres and with the same colours:
  1. input: nadir - reference map, on the nadir track of the pass (the only SSH the network gets);
  2. the same input extended across the swath: each KaRIn cell gets the value of the input at the same along-track
     position (track direction fitted on the nadir cells, linear interpolation along the track);
  3. network output: predicted anomaly (seed 0) on the whole patch;
  4. target: KaRIn - reference map, under the swath.
If panels 2 and 3 look alike, the network mostly spreads the error of the reference measured at the nadir across
the swath.

The script also prints, over all the test passes of each region (KaRIn points, cm):
  RMSE of the reference alone (= RMS of the target), of the extended input and of the prediction (seed 0) against
  the target, and the correlation between the prediction and the extended input.

Usage, from the root of the repository (after 4_analysis/evaluate_test_passes.py anomalies):
    python my_work/scripts/5_figures/plot_anomaly_example.py
Output: my_work/figures/anomalies/anomaly_example.png
"""
import sys

import numpy as np
import pandas as pd

from plot_maps import EXTENT, FOLDER, PASSES, cell_image, track_km
from style import C, GREY, REGION_NAMES, number, output_folder, plt

EXPERIMENT = "anomalies"


def nadir_cells(image):
    """Centres (x, y) in km and values of the non-empty cells of a (128, 128) nadir image (north up)."""
    rows, cols = np.nonzero(np.isfinite(image) & (image != 0))
    cell = C.L / 1e3 / C.N
    return -C.L / 2e3 + cell * (cols + 0.5), C.L / 2e3 - cell * (rows + 0.5), image[rows, cols]


def extend_across(nadir_anomaly, x_km, y_km):
    """Input nadir anomaly copied across the track, at the points (x_km, y_km)."""
    xn, yn, values = nadir_cells(np.where(np.isfinite(nadir_anomaly), nadir_anomaly, 0.))
    centre = np.array([xn.mean(), yn.mean()])
    along = np.linalg.svd(np.c_[xn, yn] - centre, full_matrices=False)[2][0]      # track direction
    s_nadir = (np.c_[xn, yn] - centre) @ along
    order = np.argsort(s_nadir)
    return np.interp((np.c_[x_km, y_km] - centre) @ along, s_nadir[order], values[order])


def region_data(region):
    """Test dataset, maps, KaRIn points (with target and extended input) of a region."""
    ds = C.AnomalyDataset(region, "eval", "test")
    maps = np.load(FOLDER / f"{EXPERIMENT}_{region}_maps.npz")
    points = pd.read_parquet(FOLDER / f"{EXPERIMENT}_{region}_points.parquet")
    points["target"] = points.truth - points.reference
    points["prediction"] = points.seed0 - points.reference
    extended = []
    for i in range(len(ds)):
        p = points[points.example == i]
        assert np.allclose(p.target, ds.anomalies(i)[2], equal_nan=True)       # same points, same order
        extended.append(extend_across(ds.anomalies(i)[0], p.x_km.values, p.y_km.values))
    points["extended"] = np.concatenate(extended)
    return ds, maps, points


def statistics(region, points):
    p = points.dropna(subset=["target", "prediction", "extended"])
    rmse = lambda column: number(100 * np.sqrt(np.mean((p[column] - p.target) ** 2)))
    corr = np.corrcoef(p.prediction, p.extended)[0, 1]
    print(f"{REGION_NAMES[region]}: RMSE against KaRIn - reference: reference alone "
          f"{number(100 * np.sqrt(np.mean(p.target ** 2)))} cm, extended input {rmse('extended')} cm, "
          f"prediction (seed 0) {rmse('prediction')} cm | correlation prediction / extended input {corr:.2f}")


def draw_row(axes, region, ds, maps, points):
    i = int(np.flatnonzero([PASSES[region] in f for f in maps["files"]])[0])
    p = points[points.example == i]
    rmse = lambda values: number(100 * np.sqrt(np.nanmean((values - p.target.values) ** 2)))
    xn, yn, input_values = nadir_cells(ds.anomalies(i)[0])
    target = cell_image(p.target.values, p)
    swath = np.isfinite(target)
    prediction = maps["seed0"][i] - maps["reference"][i]
    limit = np.nanpercentile(np.abs(np.r_[p.target, p.extended]), 98)
    style = dict(cmap="PuOr_r", vmin=-limit, vmax=limit)
    date = pd.Timestamp(str(maps["dates"][i]))

    axes[0].scatter(xn, yn, c=input_values, s=16, **style)
    axes[0].set_facecolor("#F2F2F2")
    axes[0].set_title(f"{REGION_NAMES[region]}, {date:%Y-%m-%d}\nInput: nadir − reference", loc="left", fontsize=12)
    axes[1].imshow(cell_image(p.extended.values, p), extent=EXTENT, **style)
    axes[1].set_title(f"Input extended across the swath\nRMSE vs target {rmse(p.extended.values)} cm",
                      loc="left", fontsize=12)
    axes[2].imshow(prediction, extent=EXTENT, **style)
    axes[2].set_title(f"Network output: predicted anomaly\nRMSE vs target {rmse(p.prediction.values)} cm",
                      loc="left", fontsize=12)
    shown = axes[3].imshow(target, extent=EXTENT, **style)
    axes[3].set_title(f"Target: KaRIn − reference\nRMS {number(100 * np.sqrt(np.nanmean(p.target ** 2)))} cm",
                      loc="left", fontsize=12)
    plt.colorbar(shown, ax=axes[3], shrink=0.8, label="anomaly (m)")
    for ax in axes:
        ax.plot(*track_km(maps["pass_track"][i]), "k.", ms=0.6, alpha=0.4)
        ax.contour(swath, levels=[0.5], colors=GREY, linewidths=0.8, extent=EXTENT, origin="upper")
        ax.set_xlim(EXTENT[:2])
        ax.set_ylim(EXTENT[2:])
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_xlabel("x (km)")
    axes[0].set_ylabel("y (km)")


def main():
    fig, axes = plt.subplots(2, 4, figsize=(21, 10.5), constrained_layout=True)
    for row, region in enumerate(C.REGIONS):
        ds, maps, points = region_data(region)
        statistics(region, points)
        draw_row(axes[row], region, ds, maps, points)
    fig.suptitle(f"{C.EXPERIMENTS[EXPERIMENT]['label']} · what the network gets, predicts and should predict "
                 "(one test pass per region, seed 0)", x=0.01, ha="left", fontsize=13, color=GREY)
    output = output_folder(EXPERIMENT) / "anomaly_example.png"
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print("written", output)


if __name__ == "__main__":
    if sys.argv[1:]:  # this script takes no argument: print the help instead of running
        sys.exit(__doc__)
    main()
