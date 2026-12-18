"""Cut SWOT and the maps of every experiment into along-track segments, for the spectra (PSD, score, effective
resolution) of plot_spectra.py.

For every test pass of a region and every column of the swath (+-10, 20, ... 60 km from the nadir):
  - SWOT KaRIn and the merged NeurOST reference map are read along the column (spectra.extract_column);
  - the day-15 maps of each experiment (original NeurOST "before", and seed 0 after fine-tuning), saved by
    evaluate_test_passes.py, are read at the same points (bilinear interpolation in the 128 x 128 patch);
  - the gaps are made common to all series, so that every curve uses exactly the same SWOT segments;
  - the series are cut into segments of 400 km (spectra.cut_segments).
The columns are grouped by distance to the nadir (10-20, 30-40, 50-60 km) and all together ("all").

Usage, from the root of the repository (after evaluate_test_passes.py):
    python my_work/scripts/4_analysis/compute_spectra.py <region>        (gulf_stream or azores)
Output: my_work/donnees/analyses/test_passes/spectra_<region>.npz, one array of segments per (group, series):
    key "<group>|swot", "<group>|reference", "<group>|<experiment>|before", "<group>|<experiment>|seed0"
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import map_coordinates

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "3_training"))
import common as C
from spectra import COLUMNS, N_POINTS, STEP, cut_segments, extract_column, open_swot
from src.interp_utils import ll2xyz, transformer_ll2xyz

FOLDER = C.DATA / "analyses" / "test_passes"
GROUPS = {"10–20 km": (10, 20), "30–40 km": (30, 40), "50–60 km": (50, 60), "all": (10, 60)}


def read_map_at(patch_map, lon, lat, centre):
    """Value of a 128 x 128 patch map at the given lon/lat points (bilinear), NaN outside the patch."""
    lon0, lat0 = centre
    x, y, z = ll2xyz(lat, (lon - lon0 + 180) % 360 - 180, 0, lat0, 0, 0, transformer_ll2xyz)
    inside = (z > -1e6) & (np.abs(x) < C.L / 2) & (np.abs(y) < C.L / 2) & np.isfinite(lon) & np.isfinite(lat)
    values = np.full(lon.shape, np.nan)
    rows, cols = (C.L / 2 - y[inside]) * (C.N - 1) / C.L, (x[inside] + C.L / 2) * (C.N - 1) / C.L
    values[inside] = map_coordinates(patch_map, [rows, cols], order=1, mode="nearest")
    return values


def main(region):
    grid = C.evaluation_grid(region)
    centre = grid[63:65, 63:65, 0].mean(), grid[63:65, 63:65, 1].mean()     # centre of the patch, as NeurOST
    box = C.REGIONS[region]["box"]
    maps = {e: np.load(FOLDER / f"{e}_{region}_maps.npz") for e in C.EXPERIMENTS}
    files, dates = maps["anomalies"]["files"], pd.to_datetime(maps["anomalies"]["dates"], format="mixed")
    for e, m in maps.items():
        assert list(m["files"]) == list(files), f"{e}: not the same test passes"
    series = ["swot", "reference"] + [f"{e}|{name}" for e in C.EXPERIMENTS for name in ("before", "seed0")]
    segments = {(g, s): [] for g in GROUPS for s in series}

    for i, path in enumerate(files):
        day_map = sorted(glob.glob(f"{C.REGIONS[region]['reference_maps']}/*_{dates[i]:%Y%m%d}_*.nc"))[-1]
        reference_map = xr.open_dataset(day_map).isel(time=0).load()
        ds = open_swot(path)
        cross_track = ds.cross_track_distance.values
        for target in COLUMNS:
            j = np.nanargmin(np.abs(cross_track - target))
            if np.abs(cross_track[j] - target) > 1.0:          # this column does not exist in the file
                continue
            swot, reference = extract_column(ds, reference_map, j, box)
            lon, lat = (ds.longitude.values[:, j] + 180) % 360 - 180, ds.latitude.values[:, j]
            columns = {"swot": swot, "reference": reference}
            for e, m in maps.items():
                for name in ("before", "seed0"):
                    columns[f"{e}|{name}"] = np.where(np.isfinite(swot), read_map_at(m[name][i], lon, lat, centre), np.nan)
            common = np.all([np.isfinite(v) for v in columns.values()], axis=0)
            for s in series:
                swot_segments, other_segments = cut_segments(np.where(common, swot, np.nan),
                                                             np.where(common, columns[s], np.nan), N_POINTS, STEP)
                for g, (low, high) in GROUPS.items():
                    if low <= abs(target) <= high:
                        segments[(g, s)].extend(other_segments)
        ds.close()
        if (i + 1) % 20 == 0:
            print(f"{region}: {i + 1} / {len(files)} passes", flush=True)

    np.savez_compressed(FOLDER / f"spectra_{region}.npz", **{f"{g}|{s}": np.array(v) for (g, s), v in segments.items()})
    print(f"{region}: " + ", ".join(f"{g} {len(segments[(g, 'swot')])} segments" for g in GROUPS))


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in C.REGIONS:
        sys.exit(__doc__)
    main(sys.argv[1])
