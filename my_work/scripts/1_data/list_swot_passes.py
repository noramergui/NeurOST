"""List the SWOT passes that cross a region, defined by a set of NeurOST patches.

The region is the lon/lat rectangle around all the patches, with a 0.1 degree margin. A pass is kept if it has at least
one valid KaRIn point there. Every file is opened once: about twenty minutes for two years of SWOT (about 19,000
files) with 16 processes.

Usage:
    python list_swot_passes.py <swot_folder> <patches.npy> <output.csv> [--processes 16]

Inputs:
  swot_folder   folder of the SWOT_L3_LR_SSH_Expert_*.nc files (sub-folders included)
  patches.npy   patch grids, (n_patches, 128, 128, 2) = (lon, lat): make_patches.py or input_data/coord_grids*.npy

Output: a .csv, one row per pass, sorted by date. The column names are in French because the existing data files use
them: fichier (file), cycle, passe (pass), t_debut / t_fin (first and last KaRIn time in the region), n_nadir, n_karin
(valid points in the region). Next step: build_examples.py.
"""
import argparse
import re
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

FILE_PATTERN = "SWOT_L3_LR_SSH_Expert_*.nc"
MARGIN = 0.1                                       # degrees


def wrap(lon, lon_start):
    """Longitudes brought between lon_start and lon_start + 360."""
    return (lon - lon_start) % 360 + lon_start


def patches_box(grids):
    """(lon_min, lon_max, lat_min, lat_max, lon_start); longitudes are counted from lon_start."""
    lon, lat = grids[..., 0], grids[..., 1]
    # Usually -180 to 180; 0 to 360 if the region crosses 180 degrees (it is then much narrower that way).
    lon_start = 0 if np.ptp(wrap(lon, 0)) < np.ptp(lon) - 1 else -180
    if lon_start == 0:
        lon = wrap(lon, 0)
    return lon.min() - MARGIN, lon.max() + MARGIN, lat.min() - MARGIN, lat.max() + MARGIN, lon_start


def pass_info(file, box):
    """Description of the pass inside the box (dict), or None if there is no valid KaRIn point."""
    lon_min, lon_max, lat_min, lat_max, lon_start = box
    with xr.open_dataset(file) as ds:
        lon, lat = wrap(ds["longitude"].values, lon_start), ds["latitude"].values
        in_box = (lon > lon_min) & (lon < lon_max) & (lat > lat_min) & (lat < lat_max)
        if not in_box.any():                       # quick test before reading the SSH
            return None
        # Same SSH as build_examples.py ("Wavelenght" is the spelling used in the product).
        ssh = (ds["ssha_unfiltered"].values
               - ds["LongWavelenghtError_cnst_swot_karin"].values
               - ds["LongWavelenghtError_lin_swot_karin"].values)
        # The product stores the nadir inside the KaRIn grid, at positions (i_num_line, i_num_pixel).
        is_nadir = np.zeros(ssh.shape, dtype=bool)
        is_nadir[ds["i_num_line"].values, ds["i_num_pixel"].values] = True
        times = ds["time"].values                  # one time per line
    valid = in_box & np.isfinite(ssh)
    karin = valid & ~is_nadir
    if not karin.any():
        return None
    times = times[karin.any(axis=1)]
    # The file name contains "_cycle_pass_date", for example _010_451_20240210T...
    cycle, number = map(int, re.search(r"_(\d{3})_(\d{3})_\d{8}T", Path(file).name).groups())
    return {"fichier": file, "cycle": cycle, "passe": number, "t_debut": times.min(), "t_fin": times.max(),
            "n_nadir": int((valid & is_nadir).sum()), "n_karin": int(karin.sum())}


def process(file, box):
    """One file -> (file, info, error): an unreadable file does not stop the whole run."""
    try:
        return file, pass_info(file, box), None
    except Exception as e:
        return file, None, f"{type(e).__name__}: {e}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("swot_folder", help="folder of the SWOT L3 Expert files")
    parser.add_argument("patches", help="patch grids (.npy)")
    parser.add_argument("output", help="list of passes (.csv)")
    parser.add_argument("--processes", type=int, default=16, help="number of parallel processes (default 16)")
    args = parser.parse_args()

    files = [str(f.absolute()) for f in sorted(Path(args.swot_folder).rglob(FILE_PATTERN), key=lambda f: f.name)]
    if not files:
        sys.exit(f"No {FILE_PATTERN} file in {args.swot_folder}")
    box = patches_box(np.load(args.patches))
    print(f"{len(files)} files; region: lon {box[0]:.2f} to {box[1]:.2f}, lat {box[2]:.2f} to {box[3]:.2f}", flush=True)

    passes, n_errors = [], 0
    with Pool(args.processes) as pool:
        for k, (file, info, error) in enumerate(pool.imap(partial(process, box=box), files, chunksize=20), 1):
            if error:
                n_errors += 1
                print("ERROR", file, error[:200], flush=True)
            elif info:
                passes.append(info)
            if k % 1000 == 0:
                print(f"{k} / {len(files)} files -> {len(passes)} passes", flush=True)
    if not passes:
        sys.exit(f"No pass in the region ({n_errors} unreadable files).")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(passes).sort_values("t_debut").to_csv(args.output, index=False)
    print(f"done: {len(passes)} passes, {n_errors} unreadable files -> {args.output}")


if __name__ == "__main__":
    main()
