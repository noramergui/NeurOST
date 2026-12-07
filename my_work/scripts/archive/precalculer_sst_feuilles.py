"""Précalcule la SST MUR de chaque jour sur chaque feuille NeurOST du Gulf Stream.

Utilise grid_sst_hr de NeurOST (même projection, même grille 128 x 128, 0 = terre ou pas de donnée),
par blocs de 30 jours. Sorties (dans my_work/donnees) :
  sst_GS_feuilles.npy   (44, T, 128, 128) float32, en kelvins, 0 = pas de donnée
  sst_GS_dates.npy      (T,) les dates correspondantes (datetime64[D])
Lancer depuis la racine du projet :  python my_work/scripts/archive/precalculer_sst_feuilles.py
"""
import datetime
import sys
from multiprocessing import Pool         # une feuille par processus

import numpy as np

# Pour importer le code de NeurOST.
sys.path += ["/home/nora/projects/NeurOST", "/home/nora/projects/NeurOST/src"]
from src.dataloaders import open_zarr_range     # ouvre les fichiers SST journaliers (un .zarr par jour) d'une période
from src.interp_utils import grid_sst_hr        # met la SST sur la grille 128 x 128 d'une feuille, comme NeurOST

ZARR = "/home/nora/projects/NeurOST/input_data/mur_coarse_zarrs"   # SST MUR dégradée, un dossier .zarr par jour
SORTIE = "/home/nora/projects/NeurOST/my_work/donnees/archive_44_feuilles/sst_GS"
coord_grids = np.load("/home/nora/projects/NeurOST/input_data/coord_grids_gulfstream.npy")   # les 44 feuilles
# côté de la feuille (m), cases par côté, nb de jours traités d'un coup (pour limiter la mémoire)
L, N, BLOC = 960e3, 128, 30
# Période demandée : plus large que nos passages (juil. 2023 -> juin 2025, + 15 jours de chaque côté) ;
# open_zarr_range ne prend que les jours qui existent dans ZARR.
DEBUT, FIN = datetime.date(2023, 7, 1), datetime.date(2025, 8, 1)


def sst_feuille(r):
    # Toute la SST de la feuille r : un tableau (nb_jours, 128, 128).
    ds = open_zarr_range(ZARR, DEBUT, FIN)      # ouverture « paresseuse » : rien n'est lu tant qu'on ne demande rien
    # Centre de la feuille (moyenne des 4 cases centrales), comme pour la SSH.
    lon0 = coord_grids[r, N // 2 - 1:N // 2 + 1, N // 2 - 1:N // 2 + 1, 0].mean()
    lat0 = coord_grids[r, N // 2 - 1:N // 2 + 1, N // 2 - 1:N // 2 + 1, 1].mean()
    T = ds.sizes["time"]                        # nombre de jours disponibles
    out = np.zeros((T, N, N), dtype=np.float32)
    # Par blocs de 30 jours : grid_sst_hr découpe la zone autour de la feuille, projette sur le plan tangent,
    # moyenne par case de 7,5 km, applique rot90 et met 0 sur la terre (SST < 273 K).
    for t0 in range(0, T, BLOC):
        n_t = min(BLOC, T - t0)                 # le dernier bloc peut être plus court
        out[t0:t0 + n_t] = grid_sst_hr(ds.isel(time=slice(t0, t0 + n_t)), n_t, N, L, L, lon0, lat0, coord_grids[r])
    return r, out


if __name__ == "__main__":
    ds = open_zarr_range(ZARR, DEBUT, FIN)
    # Les dates disponibles, ramenées au jour (MUR est daté à 9 h UTC).
    dates = ds["time"].values.astype("datetime64[D]")
    # Le Dataset suppose un jour par case, sans trou : on vérifie avant de calculer.
    assert (np.diff(dates) == np.timedelta64(1, "D")).all(), "jours manquants dans la SST"
    print(len(dates), "jours,", dates[0], "->", dates[-1], flush=True)

    # Le fichier de sortie est créé sur le disque (memmap) et rempli feuille par feuille,
    # sans jamais avoir les 44 feuilles en mémoire en même temps.
    sst = np.lib.format.open_memmap(SORTIE + "_feuilles.npy", mode="w+", dtype=np.float32,
                                    shape=(coord_grids.shape[0], len(dates), N, N))
    # 11 processus, chacun calcule une feuille entière ; imap_unordered rend les feuilles dans l'ordre où elles finissent.
    with Pool(11) as pool:
        for r, out in pool.imap_unordered(sst_feuille, range(coord_grids.shape[0])):
            sst[r] = out
            print("feuille", r, "ok", flush=True)
    sst.flush()                                 # écrit sur le disque ce qui est encore en mémoire
    np.save(SORTIE + "_dates.npy", dates)
    print("FINI", sst.shape, flush=True)
