"""Put the daily MUR SST on the 128 x 128 grid of every patch once and for all, exactly as NeurOST does
(grid_sst_hr: same projection, same grid; 0 = land or no data). The trainings then read this file instead of
regridding the SST at every step.

Usage, from the root of the repository:
    python my_work/scripts/1_data/regrid_sst.py <output prefix> <grids1.npy> [<grids2.npy> ...]
  The grids are put one after the other in the given order; the index of a patch in the output is its rank in that
  list. Example:
    python my_work/scripts/1_data/regrid_sst.py my_work/donnees/sst_GS_aleatoire my_work/donnees/coord_grids_GS_aleatoire.npy

Outputs:
  <prefix>_feuilles.npy  (n_patches, T, 128, 128) float32, in kelvin, 0 = no data
  <prefix>_dates.npy     (T,) dates (datetime64[D]), 01/07/2023 to 01/08/2025 (the days in input_data/mur_coarse_zarrs)
One process per patch.
"""
import datetime
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]          # root of the NeurOST repository
sys.path += [str(ROOT), str(ROOT / "src")]
from src.dataloaders import open_zarr_range     # opens the daily SST files (one .zarr per day)
from src.interp_utils import grid_sst_hr        # puts the SST on the 128 x 128 grid of a patch, as NeurOST

SST_FOLDER = ROOT / "input_data" / "mur_coarse_zarrs"
L, N = 960e3, 128
DAYS_PER_BLOCK = 30                                 # regrid 30 days at a time to limit memory
FIRST_DAY, LAST_DAY = datetime.date(2023, 7, 1), datetime.date(2025, 8, 1)
if len(sys.argv) < 3:
    sys.exit(__doc__)
OUTPUT = sys.argv[1]
grids = np.concatenate([np.load(f) for f in sys.argv[2:]])


def regrid_patch(r):
    """SST of every day on the grid of patch r, (T, 128, 128)."""
    sst = open_zarr_range(str(SST_FOLDER), FIRST_DAY, LAST_DAY)
    centre = grids[r, N // 2 - 1:N // 2 + 1, N // 2 - 1:N // 2 + 1]
    lon0, lat0 = centre[..., 0].mean(), centre[..., 1].mean()
    n_days = sst.sizes["time"]
    out = np.zeros((n_days, N, N), dtype=np.float32)
    for t0 in range(0, n_days, DAYS_PER_BLOCK):
        n = min(DAYS_PER_BLOCK, n_days - t0)
        out[t0:t0 + n] = grid_sst_hr(sst.isel(time=slice(t0, t0 + n)), n, N, L, L, lon0, lat0, grids[r])
    return r, out


if __name__ == "__main__":
    dates = open_zarr_range(str(SST_FOLDER), FIRST_DAY, LAST_DAY)["time"].values.astype("datetime64[D]")
    assert (np.diff(dates) == np.timedelta64(1, "D")).all(), "missing days in the SST"
    print(len(dates), "days,", dates[0], "->", dates[-1], flush=True)
    # Written straight to disk (memmap): the array can be several tens of GB.
    sst = np.lib.format.open_memmap(OUTPUT + "_feuilles.npy", mode="w+", dtype=np.float32,
                                    shape=(len(grids), len(dates), N, N))
    with Pool(len(grids)) as pool:
        for r, out in pool.imap_unordered(regrid_patch, range(len(grids))):
            sst[r] = out
            print("patch", r, "done", flush=True)
    sst.flush()
    np.save(OUTPUT + "_dates.npy", dates)
    print("done", sst.shape, flush=True)
