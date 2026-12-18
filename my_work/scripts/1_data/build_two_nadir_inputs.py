"""Inputs of the "2 nadirs" experiments: for each example, the SSH along the tracks of SWOT nadir and Sentinel-6 LR
during the 30 days centred on the pass, gridded on the patch of the example.

This is exactly what NeurOST gets to make the reference map: same code (NeurOST_dataset, get_ssh_h5) and the same
satellites left out as in 2_reference/run_reference_*.sh. The SST is not here: it comes from regrid_sst.py.

Usage, from the root of the repository:
    python -u my_work/scripts/1_data/build_two_nadir_inputs.py <gulf_stream|azores> [--patches train|eval] [--check] [--overwrite]
--patches: only the training patches (train) or only the evaluation patch (eval); both by default.
--check:   compute 3 examples per period without writing anything, and compare them to the existing file if any.

Outputs (names in 3_training/common.py, REGIONS):
  my_work/donnees/entrees_2sats_<name>.npy         (n, 30, 128, 128) in metres, 0 = no measurement, one row per row
                                                  of the examples .csv (unused rows stay at 0)
  my_work/donnees/entrees_2sats_<name>_faites.npy  (n,) boolean: row computed or not
"""
import argparse
import datetime
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1] / "3_training"))
import common as C
from src.dataloaders import NeurOST_dataset
from src.interp_utils import get_ssh_h5

os.chdir(C.ROOT)                                   # NeurOST uses paths relative to the root of the repository
LEFT_OUT = ["al", "alg", "c2n", "h2b", "j3n", "s3a", "s3b", "s6a-hr"]   # all altimeters except SWOT nadir and S6 LR
# Periods with examples (the reference maps were computed on the same periods)
PERIODS = ["20230727:20231107", "20231129:20231219", "20240313:20240625", "20240717:20240806", "20241030:20250211",
           "20250305:20250325", "20250618:20250628",                        # training and validation
           "20240110:20240220", "20240828:20241008", "20250416:20250527"]    # test
SPLITS = {"train": ["train"], "eval": ["train", "val", "test"]}


def patch_grids(region, patches):
    """lon/lat grids (n_patches, 128, 128, 2) of the patches of a region."""
    if patches == "eval":
        return C.evaluation_grid(region)[None]
    return np.load(C.DATA / f"coord_grids_{C.REGIONS[region]['train']['examples']}.npy")


def build(region, patches, check, overwrite):
    r = C.REGIONS[region][patches]
    full = pd.read_csv(C.DATA / f"exemples_{r['examples']}.csv")
    dates = pd.to_datetime(full.t_debut, format="mixed").dt.date
    patch = full.feuille.values if "feuille" in full else np.zeros(len(full), int)
    rows = np.unique(np.concatenate([C.rows_in_full_csv(C.examples(region, patches, s), region, patches)
                                     for s in SPLITS[patches]]))

    path = f"{C.DATA}/entrees_2sats_{r['name']}"
    exists = os.path.exists(f"{path}.npy")
    if check:
        X = np.load(f"{path}.npy", mmap_mode="r") if exists else None
    elif exists and not overwrite:
        sys.exit(f"{path}.npy already exists (add --overwrite to replace it)")
    else:
        X = np.lib.format.open_memmap(f"{path}.npy", mode="w+", dtype=np.float32, shape=(len(full), 30, 128, 128))
    done = np.zeros(len(full), bool)
    grids, t0 = patch_grids(region, patches), time.time()
    for period in PERIODS:
        start, end = (datetime.datetime.strptime(d, "%Y%m%d").date() for d in period.split(":"))
        here = [k for k in rows if start <= dates[k] <= end][:3 if check else None]
        if not here:
            continue
        nd = NeurOST_dataset(sst_zarr="input_data/mur_coarse_zarrs", start_date=start, end_date=end, N_t=30,
                             mean_ssh=C.MEAN_SSH, std_ssh=C.STD_SSH, mean_sst=293.307, std_sst=8.726,
                             coord_grids=grids, leave_out_altimeters=True, withhold_sat=LEFT_OUT)
        with h5py.File(nd.sla_hdf5_path, "r") as h5:
            for k in here:
                t = (dates[k] - start).days + 15           # index of the day in NeurOST_dataset
                ssh, _ = get_ssh_h5(r=int(patch[k]), t=t + nd.sla_t_offset, coord_grid=grids,
                                    transformer_ll2xyz=nd.transformer_ll2xyz, time_bins=nd.time_bins,
                                    lon_bins=nd.lon_bins, lat_bins=nd.lat_bins, n_t=30, n=128,
                                    leave_out_altimeters=True, withhold_sat=LEFT_OUT, filtered=False, h5f=h5)
                if check:
                    print(f"{r['name']} row {k}: {int((ssh != 0).sum())} cells with data, days with data "
                          f"{int((ssh != 0).any((1, 2)).sum())} / 30"
                          + (f", same as the file: {np.array_equal(np.float32(ssh), X[k])}" if exists else ""),
                          flush=True)
                else:
                    X[k] = ssh
                done[k] = True
        print(f"{r['name']} {period}: {len(here)} examples ({time.time() - t0:.0f} s)", flush=True)
    if not check:
        X.flush()
        np.save(f"{path}_faites.npy", done)
        print(f"{r['name']}: {done.sum()} / {len(rows)} examples computed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("region", choices=C.REGIONS)
    parser.add_argument("--patches", choices=SPLITS, help="only these patches (default: both)")
    parser.add_argument("--check", action="store_true", help="3 examples per period, nothing written")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing file")
    args = parser.parse_args()
    for patches in [args.patches] if args.patches else SPLITS:
        build(args.region, patches, args.check, args.overwrite)
