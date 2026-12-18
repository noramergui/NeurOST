"""Précalcule la SST MUR de chaque jour sur un ensemble de feuilles (par défaut : les 8 feuilles du pavage Gulf Stream
ET la feuille 23 (jeu A, val, test)).
Autres feuilles :  python precalculer_sst_pavage.py <préfixe de sortie> <grilles1.npy> [<grilles2.npy> ...]
  (les grilles sont mises bout à bout dans l'ordre donné ; ex. Açores : pavage (7) puis single patch (indice 7)).

Même méthode que archive/precalculer_sst_feuilles.py (grid_sst_hr de NeurOST : même projection, même grille
128 x 128, 0 = terre ou pas de donnée), sur 9 feuilles :
  indices 0 à 7 = le pavage (coord_grids_GS_pavage.npy), indice 8 = la feuille 23 (coord_grids_gulfstream.npy[23]).
Sorties (dans my_work/donnees) :
  sst_GS_pavage_f23_feuilles.npy  (9, T, 128, 128) float32, en kelvins, 0 = pas de donnée
  sst_GS_pavage_f23_dates.npy     (T,) dates (datetime64[D])
Lancer depuis la racine du projet :  python my_work/scripts/1_donnees/precalculer_sst_pavage.py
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
SORTIE = f"{R}/my_work/donnees/sst_GS_pavage_f23"
coord_grids = np.concatenate([np.load(f"{R}/my_work/donnees/coord_grids_GS_pavage.npy"),
                              np.load(f"{R}/input_data/coord_grids_gulfstream.npy")[23:24]])
if len(sys.argv) > 2:
    SORTIE = sys.argv[1]
    coord_grids = np.concatenate([np.load(f) for f in sys.argv[2:]])
F23 = 8                                          # indice de la feuille 23 dans ce fichier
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
