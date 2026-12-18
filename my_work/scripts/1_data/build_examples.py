"""Build the SWOT training examples (nadir track -> KaRIn swath) for any region.

One example = one SWOT pass over one NeurOST patch (960 km square, 128 x 128 cells of 7.5 km):
  input:  nadir SSH, averaged per cell (0 = no measurement);
  target: KaRIn SSH, averaged per cell, as a list of points (x, y, SSH).
An example is kept as soon as it has at least 1 nadir cell and 1 KaRIn cell.

Usage:
    python build_examples.py <patches.npy> <passes.csv> <output> [--overlap] [--processes 16]

Inputs (the region is fully defined by these two files):
  patches.npy   patch grids, (n_patches, 128, 128, 2), last axis = (lon, lat) in degrees, row 0 to the north.
                Same format as input_data/coord_grids*.npy; make_patches.py or draw_random_patches.py make them.
  passes.csv    SWOT passes to read, one row per file, made by list_swot_passes.py.

Outputs (the keys and column names are in French, as in the data files already produced):
  <output>.npz  "entrees" (inputs, n x 128 x 128) and "cibles" (targets, n x P x 3), in metres; targets padded with 0
  <output>.csv  one row per example: fichier (file), cycle, passe (pass), t_debut (start time), feuille (index of the
                patch), n_nadir, n_cible (numbers of cells), jeu (train / val / test / trou = gap, from the date)

Overlapping patches: by default each measurement goes only to the patch whose centre is closest, so two examples
never share a measurement. With --overlap, every patch keeps all its measurements (used for the random patches).
"""
import argparse
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

# Root of the NeurOST repository: the first parent folder that contains src/interp_utils.py.
ROOT = next((p for p in Path(__file__).resolve().parents if (p / "src" / "interp_utils.py").exists()), None)
if ROOT is None:
    sys.exit("src/interp_utils.py not found: this script must stay inside the NeurOST repository.")
sys.path.append(str(ROOT))
from src.interp_utils import ll2xyz, transformer_ll2xyz

L, N = 960e3, 128                       # patch side in metres and number of cells per side (fixed by NeurOST)
EDGES = [[-L / 2, L / 2], [-L / 2, L / 2]]

# Time split: a 231-day pattern repeated from START. The 21-day gaps keep the sets apart.
START = pd.Timestamp("2023-07-26")
PATTERN = [("train", 105), ("trou", 21), ("val", 21), ("trou", 21), ("test", 42), ("trou", 21)]


def which_set(date):
    """Set (train / val / test / trou) of a date."""
    position = (date - START).days % sum(length for _, length in PATTERN)
    for name, length in PATTERN:
        if position < length:
            return name
        position -= length


def lon_difference(lon, lon0):
    """lon - lon0, brought between -180 and 180 (also works across 180 degrees)."""
    return (lon - lon0 + 180) % 360 - 180


def patch_centre(grid):
    """(lon0, lat0) of a patch: mean of the 4 central cells, as in NeurOST."""
    c = grid[N // 2 - 1:N // 2 + 1, N // 2 - 1:N // 2 + 1]
    lon, lat = c[..., 0], c[..., 1]
    if np.ptp(lon) > 180:                      # patch centred on 180 degrees: average longitudes in 0..360
        lon = lon % 360
    return lon.mean(), lat.mean()


def project(lon, lat, lon0, lat0):
    """(lon, lat) -> (x, y) in metres on the plane tangent at (lon0, lat0), and mask of the points inside the patch."""
    x, y, z = ll2xyz(lat, lon_difference(lon, lon0), 0, lat0, 0, 0, transformer_ll2xyz)
    # z > -1e6 removes points on the other side of the Earth (same test as NeurOST).
    inside = (z > -1e6) & (np.abs(x) < L / 2) & (np.abs(y) < L / 2)
    return x, y, inside


def read_pass(file, lat_min, lat_max):
    """Valid points of a SWOT file between two latitudes: lon, lat, ssh (m), is_nadir (1D arrays)."""
    with xr.open_dataset(file) as ds:
        lon, lat = ds["longitude"].values, ds["latitude"].values
        # Unfiltered SSH minus the KaRIn long-wavelength errors ("Wavelenght" is the spelling used in the product).
        ssh = (ds["ssha_unfiltered"].values
               - ds["LongWavelenghtError_cnst_swot_karin"].values
               - ds["LongWavelenghtError_lin_swot_karin"].values)
        # The product stores the nadir inside the KaRIn grid, at positions (i_num_line, i_num_pixel).
        is_nadir = np.zeros(ssh.shape, dtype=bool)
        is_nadir[ds["i_num_line"].values, ds["i_num_pixel"].values] = True
    ok = np.isfinite(ssh) & (lat > lat_min) & (lat < lat_max)
    return lon[ok], lat[ok], ssh[ok], is_nadir[ok]


def cell_mean(x, y, ssh):
    """Mean SSH per 7.5 km cell: (128, 128) array indexed [x, y], NaN = empty cell."""
    return stats.binned_statistic_2d(x, y, ssh, statistic="mean", bins=N, range=EDGES)[0]


def examples_of_pass(file, centres, lat_min, lat_max, split_points=True):
    """List of (patch, input, target, n_nadir, n_target): one example per patch with both nadir and KaRIn."""
    lon, lat, ssh, is_nadir = read_pass(file, lat_min, lat_max)
    if not is_nadir.any():
        return []
    projections = [project(lon, lat, *centre) for centre in centres]

    if split_points:
        # Each point goes to the patch whose centre is closest (distance max(|x|, |y|): the patches are squares).
        owner, best = np.full(lon.shape, -1), np.full(lon.shape, np.inf)
        for r, (x, y, inside) in enumerate(projections):
            distance = np.maximum(np.abs(x), np.abs(y))
            closer = inside & (distance < best)
            owner[closer], best[closer] = r, distance[closer]

    cell_centres = (np.arange(N) + 0.5) * L / N - L / 2
    X, Y = np.meshgrid(cell_centres, cell_centres, indexing="ij")
    examples = []
    for r, (x, y, inside) in enumerate(projections):
        points = owner == r if split_points else inside
        nadir, karin = points & is_nadir, points & ~is_nadir
        if not nadir.any() or not karin.any():
            continue
        # Input: image [row, column] with north at the top (hence rot90), 0 = no measurement.
        image = np.nan_to_num(np.rot90(cell_mean(x[nadir], y[nadir], ssh[nadir])))
        # Target: one row (x, y, SSH) per cell where KaRIn measured.
        mean = cell_mean(x[karin], y[karin], ssh[karin])
        filled = np.isfinite(mean)
        target = np.column_stack((X[filled], Y[filled], mean[filled]))
        examples.append((r, image.astype(np.float32), target.astype(np.float32), int((image != 0).sum()), len(target)))
    return examples


def process(swot_pass, **settings):
    """One pass -> (pass, examples, error): an unreadable file does not stop the whole run."""
    try:
        return swot_pass, examples_of_pass(swot_pass["fichier"], **settings), None
    except Exception as e:
        return swot_pass, [], f"{type(e).__name__}: {e}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("patches", help="patch grids (.npy)")
    parser.add_argument("passes", help="list of SWOT passes (.csv)")
    parser.add_argument("output", help="prefix of the output files, without extension")
    parser.add_argument("--overlap", action="store_true", help="every patch keeps all its measurements")
    parser.add_argument("--processes", type=int, default=16, help="number of parallel processes (default 16)")
    args = parser.parse_args()

    grids = np.load(args.patches)
    if grids.ndim != 4 or grids.shape[1:] != (N, N, 2):
        sys.exit(f"{args.patches}: shape {grids.shape}, expected (n_patches, {N}, {N}, 2)")
    passes = pd.read_csv(args.passes, parse_dates=["t_debut"])
    settings = dict(centres=[patch_centre(g) for g in grids], split_points=not args.overlap,
                    lat_min=grids[..., 1].min() - 0.1, lat_max=grids[..., 1].max() + 0.1)
    print(f"{len(passes)} passes, {len(grids)} patches, "
          f"{'overlapping' if args.overlap else 'no shared measurement'}", flush=True)

    inputs, targets, rows, n_errors = [], [], [], 0
    with Pool(args.processes) as pool:
        results = pool.imap(partial(process, **settings), passes.to_dict("records"), chunksize=4)
        for k, (swot_pass, examples, error) in enumerate(results, 1):
            if error:
                n_errors += 1
                print("ERROR", swot_pass["fichier"], error[:200], flush=True)
            for r, image, target, n_nadir, n_target in examples:
                inputs.append(image)
                targets.append(target)
                rows.append({**{c: swot_pass[c] for c in ("fichier", "cycle", "passe", "t_debut")}, "feuille": r,
                             "n_nadir": n_nadir, "n_cible": n_target, "jeu": which_set(swot_pass["t_debut"])})
            if k % 100 == 0:
                print(f"{k} / {len(passes)} passes -> {len(inputs)} examples", flush=True)
    if not rows:
        sys.exit(f"No example ({n_errors} unreadable files): check the patches and the list of passes.")

    # One array for all the targets: pad with zeros up to the longest one.
    padded = np.zeros((len(targets), max(map(len, targets)), 3), dtype=np.float32)
    for row, target in zip(padded, targets):
        row[:len(target)] = target
    rows = pd.DataFrame(rows)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f"{args.output}.npz", entrees=np.stack(inputs), cibles=padded)
    rows.to_csv(f"{args.output}.csv", index=False)
    print(f"done: {len(rows)} examples, {n_errors} unreadable files -> {args.output}.npz / .csv")
    print(rows.groupby("jeu").size().to_string())


if __name__ == "__main__":
    main()
