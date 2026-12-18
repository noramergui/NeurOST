"""Draw at random the centres of the training patches of a region, as NeurOST did for its own training.

A centre is kept only if:
  - it is at sea;
  - its whole 960 km patch is covered by the reference NeurOST maps of the region. Otherwise the anomaly experiment
    (nadir - reference) would have no reference on part of the patch.
The covered area is the union of the NeurOST patches used to make the maps (input_data/coord_grids_<region>.npy).
Any reference map (any day) gives the land / sea mask.

Patches often overlap: this is on purpose (the same place is seen with several framings).
Next: list_swot_passes.py, then build_examples.py with --overlap.

Usage:
    python draw_random_patches.py <output.npy> --coverage <coord_grids_region.npy> --map <reference_map.nc>
                                  --box LON_MIN LON_MAX LAT_MIN LAT_MAX [--n 30] [--seed 0]
Commands used in the report, from the root of the repository:
    Gulf Stream: ... draw_random_patches.py my_work/donnees/coord_grids_GS_aleatoire.npy
                 --coverage input_data/coord_grids_gulfstream.npy
                 --map predictions/merged_products/NeurOST_SSH-SST_GS_swon_s6lr_test/<any .nc file> --box -75 -45 28 47
    Azores:      ... draw_random_patches.py my_work/donnees/coord_grids_Azo_aleatoire.npy
                 --coverage input_data/coord_grids_azores.npy
                 --map predictions/merged_products/NeurOST_SSH-SST_Azo_swon_s6lr_test/<any .nc file> --box -43 -14 22 44

Outputs: <output.npy> (n, 128, 128, 2), same format as make_patches.py; <output>_centres.txt (lon, lat of each centre).
"""
import argparse
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.ndimage import binary_dilation

from make_patches import patch_grid


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", help="output file (.npy)")
    parser.add_argument("--coverage", required=True, help="NeurOST grids used for the reference maps (.npy)")
    parser.add_argument("--map", required=True, help="one merged reference map (.nc), for the land / sea mask")
    parser.add_argument("--box", nargs=4, type=float, required=True, metavar=("LON_MIN", "LON_MAX", "LAT_MIN", "LAT_MAX"),
                        help="rectangle where the centres are drawn (degrees, west longitudes negative)")
    parser.add_argument("--n", type=int, default=30, help="number of patches (default 30)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    # Grid of the map (0.1 degree, longitudes 0..360): sea mask, and cells covered by at least one NeurOST patch.
    with xr.open_dataset(args.map) as m:
        lat, lon = m.latitude.values, m.longitude.values
        sea = np.isfinite(m.sla.isel(time=0).values)
    step = lat[1] - lat[0]

    def cells(lo, la):
        i = np.clip(np.rint((la - lat[0]) / step).astype(int), 0, len(lat) - 1)
        j = np.clip(np.rint((lo % 360 - lon[0]) / step).astype(int), 0, len(lon) - 1)
        return i, j

    covered = np.zeros_like(sea)
    for grid in np.load(args.coverage):
        covered[cells(grid[..., 0].ravel(), grid[..., 1].ravel())] = True
    covered = binary_dilation(covered, iterations=2)   # 7.5 km cells leave holes on the 0.1 degree grid

    rng = np.random.default_rng(args.seed)
    lon_min, lon_max, lat_min, lat_max = args.box
    centres, tries = [], 0
    while len(centres) < args.n:
        tries += 1
        if tries > 1000 * args.n:
            parser.error("too few possible centres: enlarge --box or reduce --n")
        lon0, lat0 = rng.uniform(lon_min, lon_max), rng.uniform(lat_min, lat_max)
        if not sea[cells(np.array([lon0]), np.array([lat0]))][0]:
            continue
        grid = patch_grid(lon0, lat0)
        if covered[cells(grid[..., 0].ravel(), grid[..., 1].ravel())].mean() < 0.999:
            continue
        centres.append((round(lon0, 2), round(lat0, 2)))

    grids = np.array([patch_grid(*c) for c in centres], dtype=np.float32)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, grids)
    np.savetxt(Path(args.output).with_name(Path(args.output).stem + "_centres.txt"), centres, fmt="%.2f",
               header="lon lat")
    c = np.array(centres)
    print(f"{args.n} centres kept out of {tries} drawn; lon {c[:, 0].min():.1f} to {c[:, 0].max():.1f}, "
          f"lat {c[:, 1].min():.1f} to {c[:, 1].max():.1f}")
    print(f"done: {len(grids)} patches -> {args.output}")


if __name__ == "__main__":
    main()
