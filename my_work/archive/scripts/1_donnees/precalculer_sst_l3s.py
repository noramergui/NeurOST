"""Projette la SST L3S ODYSSEA (CMEMS SST_GLO_SST_L3S_NRT_OBSERVATIONS_010_010, infrarouge, 0,1°, sans interpolation sous les nuages)
sur les 9 feuilles de sst_GS_pavage_f23 (pavage Gulf Stream 0-7 + feuille 23 = indice 8), aux mêmes dates que la SST MUR
(sst_GS_pavage_f23_dates.npy) : le jeu de données garde donc exactement les mêmes exemples.
Méthode : la grille L3S (0,1°) est plus grossière que les cases de 7,5 km ; le moyennage par case de grid_sst_hr laisserait des cases vides
en damier. On interpole donc en bilinéaire au centre de chaque case (coord_grids), et un point touchant un pixel nuageux reste NaN -> 0.
Pixels gardés : quality_level >= 4. Même convention que MUR : kelvins, 0 = pas de donnée (terre, nuage, jour manquant).
Contrôle : "verif" applique la même interpolation à MUR et compare au fichier MUR existant (orientation et valeurs).
Sorties : my_work/donnees/sst_GS_l3s_pavage_f23_feuilles.npy (9, T, 128, 128) float32, sst_GS_l3s_pavage_f23_dates.npy
Lancer depuis la racine : python my_work/scripts/1_donnees/precalculer_sst_l3s.py [verif]"""
import glob, sys
from multiprocessing import Pool
import numpy as np, pandas as pd, xarray as xr

R = "/home/nora/projects/NeurOST"; D = f"{R}/my_work/donnees"
L3S = "/data1/data/obs/level3/SST_GLO_SST_L3S_NRT_OBSERVATIONS_010_010/cmems_obs-sst_glo_phy_l3s_pir_P1D-m_202311"
MUR = f"{R}/input_data/mur_coarse_zarrs"
SORTIE = f"{D}/sst_GS_l3s_pavage_f23"
G = np.concatenate([np.load(f"{D}/coord_grids_GS_pavage.npy"), np.load(f"{R}/input_data/coord_grids_gulfstream.npy")[23:24]])   # (9, 128, 128, 2)
DATES = np.load(f"{D}/sst_GS_pavage_f23_dates.npy")
LON, LAT = xr.DataArray(G[..., 0], dims=("f", "y", "x")), xr.DataArray(G[..., 1], dims=("f", "y", "x"))
B = dict(lat=slice(G[..., 1].min() - .3, G[..., 1].max() + .3), lon=slice(G[..., 0].min() - .3, G[..., 0].max() + .3))


def jour(k, source="l3s"):
    d = pd.Timestamp(DATES[k])
    if source == "mur":
        a = xr.open_zarr(f"{MUR}/{d:%Y%m%d}.zarr").analysed_sst.isel(time=0).sel(**B)
    else:
        f = glob.glob(f"{L3S}/{d:%Y/%m}/{d:%Y%m%d}*.nc")
        if not f: return k, np.zeros(G.shape[:3], np.float32)
        x = xr.open_dataset(f[0]).isel(time=0).sel(**B)
        a = x.sea_surface_temperature.where(x.quality_level >= 4)
    v = a.load().interp(lon=LON, lat=LAT).values                 # NaN si un des 4 pixels voisins manque
    v[~np.isfinite(v) | (v < 273)] = 0
    return k, v.astype(np.float32)


if __name__ == "__main__":
    if "verif" in sys.argv:
        mur = np.load(f"{D}/sst_GS_pavage_f23_feuilles.npy", mmap_mode="r")
        for k in (100, 430):
            _, v = jour(k, "mur"); m = np.array(mur[:, k]); ok = (v > 0) & (m > 0)
            print(DATES[k], "MUR interpolé vs MUR de NeurOST : écart moyen", float(np.abs(v - m)[ok].mean()), "K | corrélation",
                  float(np.corrcoef(v[ok], m[ok])[0, 1]), "| même chose retourné verticalement :", float(np.corrcoef(v[:, ::-1][ok[:, ::-1]], m[ok[:, ::-1]])[0, 1]))
            _, l = jour(k); print("   L3S : part des cases remplies", float((l > 0).mean()))
        sys.exit()
    out = np.lib.format.open_memmap(SORTIE + "_feuilles.npy", mode="w+", dtype=np.float32, shape=(G.shape[0], len(DATES), 128, 128))
    with Pool(16) as p:
        for k, v in p.imap_unordered(jour, range(len(DATES)), chunksize=4):
            out[:, k] = v
    out.flush(); np.save(SORTIE + "_dates.npy", DATES)
    print(len(DATES), "jours ; part des cases remplies", float((out > 0).mean()), "FINI")
