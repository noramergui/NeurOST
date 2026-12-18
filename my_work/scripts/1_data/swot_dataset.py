"""PyTorch dataset of SWOT passes: the nadir track as input, the KaRIn swath as target, in the format NeurOST expects.

It reads the examples written by build_examples.py. Each example looks like one NeurOST sample, with a 30-day window
and a 128 x 128 patch:
  input  : (30, 1, 128, 128)  normalised nadir SSH on the day of the pass (day 15), zeros on the other days
           (30, 2, 128, 128)  with use_sst=True: channel 1 holds the normalised SST of the 30 days
  target : (30, P, 3)         KaRIn points (column, row, normalised SSH) on day 15, zeros elsewhere
Everywhere, 0 means "no data": the NeurOST loss ignores those points.

Example:
    from torch.utils.data import DataLoader
    from swot_dataset import SwotPassDataset

    train = SwotPassDataset("examples.npz", "examples.csv", split="train")
    for x, y in DataLoader(train, batch_size=4, shuffle=True):
        ...

To add the SST, give sst_prefix="sst_zone" and use_sst=True. Two files are then needed, for the same patches:
  sst_zone_feuilles.npy  (n_patches, n_days, 128, 128) in kelvin, 0 = land or no data
  sst_zone_dates.npy     (n_days,) dates (datetime64[D]), one per day, no gap
"""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

# NeurOST normalisation constants (predict_ssh.py), in metres and kelvin
MEAN_SSH, STD_SSH = 0.074, 0.0986
MEAN_SST, STD_SST = 293.307, 8.726
N_DAYS = 30          # length of the NeurOST time window
N = 128              # cells per patch side
L = 960e3            # patch side (m)


def normalise(image, mean, std):
    """Normalised copy of an image; empty cells (0) stay at 0."""
    image = np.array(image, dtype=np.float32)
    filled = image != 0
    image[filled] = (image[filled] - mean) / std
    return image


class SwotPassDataset(Dataset):
    """One split ("train", "val" or "test") of the examples of build_examples.py.

    npz_path, csv_path : the two files written by build_examples.py
    split       : value of the `jeu` column of the .csv to keep ("train", "val", "test")
    sst_prefix  : start of the name of the two SST files. As soon as it is given (even with use_sst=False), only the
                  examples with SST over the whole 30-day window are kept, so that models with and without SST are
                  compared on exactly the same examples.
    use_sst     : add the SST as a second channel
    sst_patch   : index of the patch in the SST file, the same for all examples. None = `feuille` column of the .csv
    """

    def __init__(self, npz_path, csv_path, split="train", sst_prefix=None, use_sst=False, sst_patch=None):
        if use_sst and sst_prefix is None:
            raise ValueError("use_sst=True needs sst_prefix")
        self.day = N_DAYS // 2                     # day of the pass in the window
        self.use_sst, self.sst_prefix = use_sst, sst_prefix
        self.sst = None                            # opened at the first read, in each worker

        # Choose the examples. The evaluation files of the report have a `garde` ("kept") column: True for the passes
        # with at least 75 nadir cells.
        meta = pd.read_csv(csv_path)
        keep = (meta["jeu"] == split).values
        if "garde" in meta:
            keep &= meta["garde"].astype(bool).values
        if sst_prefix is not None:
            self.sst_dates = np.load(f"{sst_prefix}_dates.npy")
            days = pd.to_datetime(meta["t_debut"], format="ISO8601").dt.normalize().values.astype("datetime64[D]")
            meta["sst_day"] = (days - self.sst_dates[0]).astype(int)      # index of the day of the pass in the SST file
            first = meta["sst_day"].values - self.day
            keep &= (first >= 0) & (first + N_DAYS <= len(self.sst_dates))
            if sst_patch is not None:
                meta["feuille"] = sst_patch
        indices = np.flatnonzero(keep)
        if len(indices) == 0:
            raise ValueError(f"no example for split={split!r} in {csv_path}")

        # Keep only the chosen examples in memory.
        self.meta = meta.iloc[indices].reset_index(drop=True)
        with np.load(npz_path) as d:
            self.inputs = d["entrees"][indices]    # nadir images (m), 0 = empty cell
            self.targets = d["cibles"][indices]    # KaRIn points (x, y, SSH) in m, padded with zeros

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, i):
        x = np.zeros((N_DAYS, 2 if self.use_sst else 1, N, N), dtype=np.float32)
        x[self.day, 0] = normalise(self.inputs[i], MEAN_SSH, STD_SSH)
        if self.use_sst:
            x[:, 1] = self.read_sst(i)
        return torch.from_numpy(x), torch.from_numpy(self.target(i))

    def karin_points(self, i):
        """KaRIn points of example i, without the padding: (n, 3) array of x (m), y (m), SSH (m)."""
        points = self.targets[i]
        return points[(points != 0).any(axis=1)]

    def read_sst(self, i):
        """Normalised SST (30, 128, 128) around pass i."""
        if self.sst is None:
            # mmap: only the needed days are read from disk
            self.sst = np.load(f"{self.sst_prefix}_feuilles.npy", mmap_mode="r")
        first = int(self.meta["sst_day"].iat[i]) - self.day
        return normalise(self.sst[int(self.meta["feuille"].iat[i]), first:first + N_DAYS], MEAN_SST, STD_SST)

    def target(self, i):
        """KaRIn points of pass i as (30, n_max, 3): column and row in pixels, normalised SSH, on day 15 only."""
        points = self.karin_points(i)
        # metres -> pixels, same formula as NeurOST; row 0 is the northern edge
        column = (points[:, 0] + 0.5 * L) * (N - 1) / L
        row = (0.5 * L - points[:, 1]) * (N - 1) / L
        ssh = (points[:, 2] - MEAN_SSH) / STD_SSH
        target = np.zeros((N_DAYS, self.targets.shape[1], 3), dtype=np.float32)
        target[self.day, :len(points)] = np.column_stack((column, row, ssh))
        return target
