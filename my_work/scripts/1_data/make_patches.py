"""Create one or several NeurOST patches, centred where you choose.

A NeurOST patch is always 960 x 960 km (128 x 128 cells of 7.5 km): this is the scale the network was trained on.
So the only choice is the position of its centre.

Usage: python make_patches.py <output.npy> --centre <lon> <lat> [--centre <lon> <lat> ...]
    One patch near the Azores:     python make_patches.py patches.npy --centre -28.5 33
    Two patches side by side:      python make_patches.py patches.npy --centre -28.5 33 --centre -18.2 33

To put patches side by side: 960 km = 8.63 degrees of latitude, and 8.63 / cos(latitude) degrees of longitude.
The script warns when two patches overlap a lot (this is allowed).

Output: (n_patches, 128, 128, 2), last axis = (lon, lat) of the centre of each cell in degrees, row 0 to the north;
same format as input_data/coord_grids*.npy. Next step: list_swot_passes.py.
"""
import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

# Root of the NeurOST repository: the first parent folder that contains src/interp_utils.py.
ROOT = next((p for p in Path(__file__).resolve().parents if (p / "src" / "interp_utils.py").exists()), None)
if ROOT is None:
    sys.exit("src/interp_utils.py not found: this script must stay inside the NeurOST repository.")
sys.path.append(str(ROOT))
from src.interp_utils import xyz2ll, transformer_ll2xyz, transformer_xyz2ll

L, N = 960e3, 128                     # patch side in metres and number of cells per side (fixed by NeurOST)
KM_PER_DEGREE = 111.2                 # one degree of latitude


def patch_grid(lon0, lat0):
    """(128, 128, 2): lon, lat of the centre of each cell of the patch centred on (lon0, lat0)."""
    cells = (np.arange(N) + 0.5) * L / N - L / 2      # west to east; north to south with [::-1]
    X, Y = np.meshgrid(cells, cells[::-1])
    # The shape of the patch does not depend on longitude: build it at lon 0, then shift it by lon0.
    lat, lon = xyz2ll(X.ravel(), Y.ravel(), 0, lat0, 0, 0, transformer_ll2xyz, transformer_xyz2ll)
    lon = (lon + lon0 + 180) % 360 - 180
    return np.stack([lon.reshape(N, N), lat.reshape(N, N)], axis=-1)


def overlap(c1, c2):
    """Approximate fraction of one patch covered by the other (0 to 1)."""
    dlon = (c2[0] - c1[0] + 180) % 360 - 180
    dx = abs(dlon) * KM_PER_DEGREE * np.cos(np.radians((c1[1] + c2[1]) / 2))
    dy = abs(c2[1] - c1[1]) * KM_PER_DEGREE
    side = L / 1e3
    return max(0, 1 - dx / side) * max(0, 1 - dy / side)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", help="output file (.npy)")
    parser.add_argument("--centre", nargs=2, type=float, action="append", required=True, metavar=("LON", "LAT"),
                        help="centre of a patch in degrees (west longitudes negative); repeat for each patch")
    args = parser.parse_args()
    if any(abs(lat) > 80 for _, lat in args.centre):
        parser.error("latitude must be between -80 and 80 (check the order: longitude first, then latitude)")

    grids = np.array([patch_grid(*c) for c in args.centre], dtype=np.float32)
    for k, (lon0, lat0) in enumerate(args.centre):
        print(f"patch {k}: centre {lon0:7.2f} lon {lat0:6.2f} lat")
    for (i, a), (j, b) in combinations(enumerate(args.centre), 2):
        if overlap(a, b) > 0.05:
            print(f"note: patches {i} and {j} overlap on about {100 * overlap(a, b):.0f} % of their area")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, grids)
    print(f"done: {len(grids)} patch(es) -> {args.output}")


if __name__ == "__main__":
    main()
