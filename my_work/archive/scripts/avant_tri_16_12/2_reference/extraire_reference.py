"""Valeurs de la référence NeurOST (cartes fusionnées) pour chaque exemple d'un jeu : aux points de la cible KaRIn et aux cases nadir
de l'entrée (centres des cases), le jour du passage. Pour l'apprentissage des anomalies : entrée = nadir − référence, cible = KaRIn − référence.
Usage (racine) : python my_work/scripts/2_reference/extraire_reference.py <jeu : GS_aleatoire|feuille23|Azo_aleatoire|Azo_single> <dossier des cartes> <date_debut> <date_fin>
  -> ajoute/complète my_work/donnees/reference_<jeu>.npz : ref_cible (N, P) et ref_entree (N, 128, 128), NaN si pas encore extrait ;
     ref_carte (N, 128, 128) : la référence au centre de TOUTES les cases (pour experience_ref_nadir.py).
"""
import glob, os, sys
import numpy as np, pandas as pd, xarray as xr
from scipy.ndimage import map_coordinates
R = "/home/nora/projects/NeurOST"; D = f"{R}/my_work/donnees"; L, N = 960e3, 128
# jeu -> (exemples, grilles des patchs) : patchs d'entraînement tirés au hasard et patch d'évaluation, par région
JEUX = {"feuille23": ("exemples_GS_feuille23", np.load(f"{R}/input_data/coord_grids_gulfstream.npy")[23:24]),
        "Azo_single": ("exemples_Azo_single", np.load(f"{D}/coord_grids_Azo_single.npy")),
        "GS_aleatoire": ("exemples_GS_aleatoire", f"{D}/coord_grids_GS_aleatoire.npy"),
        "Azo_aleatoire": ("exemples_Azo_aleatoire", f"{D}/coord_grids_Azo_aleatoire.npy")}


def lonlat(G, px, py):
    return [map_coordinates(G[..., k], [py, px], order=1, mode="nearest") for k in (0, 1)]


def extraire(jeu, dossier, debut, fin):
    nom, grilles = JEUX[jeu]; grilles = np.load(grilles) if isinstance(grilles, str) else grilles; meta = pd.read_csv(f"{D}/{nom}.csv"); z = np.load(f"{D}/{nom}.npz"); E, C = z["entrees"], z["cibles"]
    sortie = f"{D}/reference_{jeu}.npz"
    if os.path.exists(sortie):
        o = np.load(sortie); rc, re = o["ref_cible"], o["ref_entree"]
        rk = o["ref_carte"] if "ref_carte" in o else np.full(E.shape, np.nan, np.float32)
    else:
        rc, re, rk = np.full(C.shape[:2], np.nan, np.float32), np.full(E.shape, np.nan, np.float32), np.full(E.shape, np.nan, np.float32)
    jours = pd.to_datetime(meta.t_debut, format="mixed").dt.normalize()
    choisis = np.flatnonzero((jours >= pd.Timestamp(debut)) & (jours <= pd.Timestamp(fin)))
    centre = (np.arange(N) + .5) * (N - 1) / N                          # centre de case -> pixel fractionnaire (formule de NeurOST)
    for jour, idx in pd.Series(choisis).groupby(jours.values[choisis]):
        f = sorted(glob.glob(f"{dossier}/*_{pd.Timestamp(jour):%Y%m%d}_*.nc"))
        if not f: print("pas de carte", jour); continue
        with xr.open_dataset(f[-1]) as m: carte = m.sla.isel(time=0).load()
        for i in idx.values:
            G = grilles[int(meta.feuille.iat[i]) if "feuille" in meta else 0]
            c = C[i][(C[i] != 0).any(1)]
            px, py = (c[:, 0] + L / 2) * (N - 1) / L, (L / 2 - c[:, 1]) * (N - 1) / L      # comme SwotNadirKarinDataset
            lo, la = lonlat(G, px, py); rc[i, :len(c)] = carte.interp(longitude=xr.DataArray(lo % 360, dims="p"), latitude=xr.DataArray(la, dims="p")).values
            li, co = np.nonzero(E[i]); lo, la = lonlat(G, centre[co], centre[li])
            re[i, li, co] = carte.interp(longitude=xr.DataArray(lo % 360, dims="p"), latitude=xr.DataArray(la, dims="p")).values
            lo, la = lonlat(G, *np.meshgrid(centre, centre))           # toutes les cases (px = colonne, py = ligne)
            rk[i] = carte.interp(longitude=xr.DataArray((lo % 360).ravel(), dims="p"), latitude=xr.DataArray(la.ravel(), dims="p")).values.reshape(N, N)
    np.savez(sortie, ref_cible=rc, ref_entree=re, ref_carte=rk)
    print(jeu, debut, fin, ":", len(choisis), "exemples |", int(np.isfinite(rc).any(1).sum()), "exemples remplis en tout sur", len(meta), flush=True)


if __name__ == "__main__":
    extraire(*sys.argv[1:5])
