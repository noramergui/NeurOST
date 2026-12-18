"""Précalcule la SST MUR de chaque jour sur la grille 128 x 128 de chaque patch, comme NeurOST (grid_sst_hr : même projection,
même grille ; 0 = terre ou pas de donnée). Les entraînements lisent ensuite ce fichier au lieu de reprojeter la SST.

Utilisation, depuis la racine du dépôt :
    python my_work/scripts/1_donnees/precalculer_sst.py <préfixe de sortie> <grilles1.npy> [<grilles2.npy> ...]
  Les grilles sont mises bout à bout dans l'ordre donné ; l'indice d'un patch dans la sortie est son rang dans cette liste.
  Ex. : python my_work/scripts/1_donnees/precalculer_sst.py my_work/donnees/sst_GS_aleatoire my_work/donnees/coord_grids_GS_aleatoire.npy

Sorties :
  <préfixe>_feuilles.npy  (n_patchs, T, 128, 128) float32, en kelvins, 0 = pas de donnée
  <préfixe>_dates.npy     (T,) dates (datetime64[D]), du 01/07/2023 au 01/08/2025 (jours présents dans input_data/mur_coarse_zarrs)
Un processus par patch.
"""
import datetime
import sys
from multiprocessing import Pool

import numpy as np

sys.path += ["/home/nora/projects/NeurOST", "/home/nora/projects/NeurOST/src"]
from src.dataloaders import open_zarr_range     # ouvre les fichiers SST journaliers (un .zarr par jour)
from src.interp_utils import grid_sst_hr        # met la SST sur la grille 128 x 128 d'une feuille, comme NeurOST

R = "/home/nora/projects/NeurOST"
ZARR = f"{R}/input_data/mur_coarse_zarrs"
if len(sys.argv) < 3:
    sys.exit(__doc__)
SORTIE = sys.argv[1]
coord_grids = np.concatenate([np.load(f) for f in sys.argv[2:]])
L, N, BLOC = 960e3, 128, 30
DEBUT, FIN = datetime.date(2023, 7, 1), datetime.date(2025, 8, 1)


def sst_feuille(r):
    ds = open_zarr_range(ZARR, DEBUT, FIN)
    lon0 = coord_grids[r, N // 2 - 1:N // 2 + 1, N // 2 - 1:N // 2 + 1, 0].mean()
    lat0 = coord_grids[r, N // 2 - 1:N // 2 + 1, N // 2 - 1:N // 2 + 1, 1].mean()
    T = ds.sizes["time"]
    out = np.zeros((T, N, N), dtype=np.float32)
    for t0 in range(0, T, BLOC):
        n_t = min(BLOC, T - t0)
        out[t0:t0 + n_t] = grid_sst_hr(ds.isel(time=slice(t0, t0 + n_t)), n_t, N, L, L, lon0, lat0, coord_grids[r])
    return r, out


if __name__ == "__main__":
    ds = open_zarr_range(ZARR, DEBUT, FIN)
    dates = ds["time"].values.astype("datetime64[D]")
    assert (np.diff(dates) == np.timedelta64(1, "D")).all(), "jours manquants dans la SST"
    print(len(dates), "jours,", dates[0], "->", dates[-1], flush=True)
    sst = np.lib.format.open_memmap(SORTIE + "_feuilles.npy", mode="w+", dtype=np.float32,
                                    shape=(coord_grids.shape[0], len(dates), N, N))
    with Pool(coord_grids.shape[0]) as pool:
        for r, out in pool.imap_unordered(sst_feuille, range(coord_grids.shape[0])):
            sst[r] = out
            print("feuille", r, "ok", flush=True)
    sst.flush()
    np.save(SORTIE + "_dates.npy", dates)
    print("FINI", sst.shape, flush=True)
