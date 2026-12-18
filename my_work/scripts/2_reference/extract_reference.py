"""Values of the reference NeurOST map (merged maps) for every example of a set of patches, on the day of the pass.
Needed by the anomaly experiment: input = nadir - reference, target = KaRIn - reference.

Usage, from the root of the repository (run_reference_*.sh calls it for each period):
    python my_work/scripts/2_reference/extract_reference.py <gulf_stream|azores> <train|eval> <maps folder> <first day> <last day>
    first / last day as YYYYMMDD; only the examples of these days are filled, the others are kept as they are.

Output: my_work/donnees/reference_<name>.npz (name in 3_training/common.py, REGIONS), created or completed:
  ref_cible  (n, P)         reference at the KaRIn points of the target
  ref_entree (n, 128, 128)  reference at the centre of the nadir cells of the input
  ref_carte  (n, 128, 128)  reference at the centre of every cell of the patch
  NaN = not extracted yet (or no map that day).
"""
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import map_coordinates

sys.path.append(str(Path(__file__).resolve().parents[1] / "3_training"))
import common as C

L, N = C.L, C.N
CELL_CENTRES = (np.arange(N) + 0.5) * (N - 1) / N        # centre of a cell -> fractional pixel (NeurOST formula)


def lon_lat(grid, px, py):
    """lon, lat at fractional pixels (px = column, py = row) of a patch grid."""
    return [map_coordinates(grid[..., k], [py, px], order=1, mode="nearest") for k in (0, 1)]


def read_map(m, lon, lat):
    """Merged map (0.1 degree, longitudes 0..360) interpolated at the given points."""
    return m.interp(longitude=xr.DataArray(lon % 360, dims="p"), latitude=xr.DataArray(lat, dims="p")).values


def extract(region, patches, maps_folder, first_day, last_day):
    r = C.REGIONS[region][patches]
    grids = C.evaluation_grid(region)[None] if patches == "eval" else \
        np.load(C.DATA / f"coord_grids_{r['examples']}.npy")
    meta = pd.read_csv(C.DATA / f"exemples_{r['examples']}.csv")
    data = np.load(C.DATA / f"exemples_{r['examples']}.npz")
    inputs, targets = data["entrees"], data["cibles"]

    output = C.DATA / f"reference_{r['name']}.npz"
    if os.path.exists(output):
        old = np.load(output)
        at_karin, at_nadir, at_cells = old["ref_cible"], old["ref_entree"], old["ref_carte"]
    else:
        at_karin = np.full(targets.shape[:2], np.nan, np.float32)
        at_nadir = np.full(inputs.shape, np.nan, np.float32)
        at_cells = np.full(inputs.shape, np.nan, np.float32)

    days = pd.to_datetime(meta.t_debut, format="mixed").dt.normalize()
    chosen = np.flatnonzero((days >= pd.Timestamp(first_day)) & (days <= pd.Timestamp(last_day)))
    for day, rows in pd.Series(chosen).groupby(days.values[chosen]):
        files = sorted(glob.glob(f"{maps_folder}/*_{pd.Timestamp(day):%Y%m%d}_*.nc"))
        if not files:
            print("no map on", day)
            continue
        with xr.open_dataset(files[-1]) as m:
            sla = m.sla.isel(time=0).load()
        for i in rows.values:
            grid = grids[int(meta.feuille.iat[i]) if "feuille" in meta else 0]
            # KaRIn points: x, y in metres -> fractional pixels, as in swot_dataset.py
            points = targets[i][(targets[i] != 0).any(1)]
            px, py = (points[:, 0] + L / 2) * (N - 1) / L, (L / 2 - points[:, 1]) * (N - 1) / L
            at_karin[i, :len(points)] = read_map(sla, *lon_lat(grid, px, py))
            # nadir cells of the input
            row, col = np.nonzero(inputs[i])
            at_nadir[i, row, col] = read_map(sla, *lon_lat(grid, CELL_CENTRES[col], CELL_CENTRES[row]))
            # every cell of the patch
            lon, lat = lon_lat(grid, *np.meshgrid(CELL_CENTRES, CELL_CENTRES))
            at_cells[i] = read_map(sla, lon.ravel(), lat.ravel()).reshape(N, N)
    np.savez(output, ref_cible=at_karin, ref_entree=at_nadir, ref_carte=at_cells)
    print(f"{r['name']} {first_day}-{last_day}: {len(chosen)} examples | "
          f"{int(np.isfinite(at_karin).any(1).sum())} filled in total out of {len(meta)}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 6 or sys.argv[1] not in C.REGIONS or sys.argv[2] not in ("train", "eval"):
        sys.exit(__doc__)
    extract(*sys.argv[1:])
