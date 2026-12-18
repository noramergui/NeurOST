"""PSD et RMSE le long de la fauchée : NeurOST de référence contre fine-tuning SSH + SST du jour (single et multi patch).

Passages : tous les exemples de TEST du patch d'évaluation (Gulf Stream, 2024 et 2025), les seuls que le fine-tuning
n'a pas vus ; les mêmes que evaluer_reference.py.
Pour chaque passage :
  - SWOT : ssh_corr = ssha_unfiltered − LongWavelenghtError_cnst − LongWavelenghtError_lin, boîte 65–55°W, 34–42°N ;
  - référence : carte fusionnée NeurOST_SSH-SST_GS_swon_s6lr_test du jour (swon + Sentinel-6 LR dt, 30 jours de SSH et de
    SST), interpolée aux points SWOT (extraire_colonne, copiée de psd_neurost_swot.ipynb) ;
  - fine-tuning : entrée du Dataset du fine-tuning (nadir SWOT du passage, SST du jour), sortie au jour 15 sur la grille
    du patch d'évaluation, interpolée en bilinéaire aux mêmes points SWOT (mêmes conventions de pixels que la loss).
PSD : méthode de psd_neurost_swot.ipynb (12 colonnes à ±10…60 km, trous communs à tous les modèles, segments de
200 points à 2 km, fenêtre glissante de 50 points). RMSE : méthode de comparaison_swot.ipynb (boîte stricte, tous
les points SWOT valides, chaque modèle avec ses propres points valides).
Sorties : my_work/donnees/analyses/reference_vs_ft/GS_psd.npz (swot, reference, ft_single, ft_multi)
          my_work/donnees/analyses/reference_vs_ft/GS_passages.csv (RMSE par passage, en m)
Figure : my_work/notebooks/figures_analyses.ipynb, partie 6.
Lancer depuis la racine du projet :  python my_work/scripts/4_analyses/psd_reference_vs_ft.py
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import torch
import xarray as xr
from scipy.ndimage import map_coordinates

R = "/home/nora/projects/NeurOST"
sys.path += [R, f"{R}/src", *[f"{R}/my_work/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
from dataset_swot import SwotNadirKarinDataset
from src.interp_utils import ll2xyz, transformer_ll2xyz
from src.simvp_model import SimVP_Model_no_skip_sst
from analyses_neurost_swot import ouvrir_swot, extraire_colonne, decouper_segments, COLONNES, NPT, PAS

D = f"{R}/my_work/donnees"
OUT = f"{D}/analyses/reference_vs_ft"
os.makedirs(OUT, exist_ok=True)
BOITE = (-65, -55, 34, 42)
REFERENCE = f"{R}/predictions/merged_products/NeurOST_SSH-SST_GS_swon_s6lr_test"
FT = {"ft_single": f"{R}/my_work/runs/experience_sst_1j/poids_ssh_sst_A.pt",
      "ft_multi": f"{R}/my_work/runs/experience_sst_1j/poids_ssh_sst_B.pt"}
L, N, J, STD, MOY = 960e3, 128, 15, 0.0986, 0.074
GRILLE = np.load(f"{R}/input_data/coord_grids_gulfstream.npy")[23]
# centre du patch : moyenne des 4 cases centrales, comme construire_dataset.py (centre_patch) et NeurOST
LON0, LAT0 = GRILLE[63:65, 63:65, 0].mean(), GRILLE[63:65, 63:65, 1].mean()


def ft_aux_points(carte, lon, lat):
    """Valeurs d'une sortie 128 x 128 du patch d'évaluation aux points (lon, lat) : bilinéaire, NaN hors du patch.
    Pixels comme dataset_swot.py : colonne = (x + L/2)(N−1)/L, ligne = (L/2 − y)(N−1)/L."""
    x, y, z = ll2xyz(lat, (lon - LON0 + 180) % 360 - 180, 0, LAT0, 0, 0, transformer_ll2xyz)
    dedans = (z > -1e6) & (np.abs(x) < L / 2) & (np.abs(y) < L / 2) & np.isfinite(lon) & np.isfinite(lat)
    v = np.full(lon.shape, np.nan)
    col = (x[dedans] + L / 2) * (N - 1) / L
    lig = (L / 2 - y[dedans]) * (N - 1) / L
    v[dedans] = map_coordinates(carte, [lig, col], order=1, mode="nearest")
    return v


# --- tous les exemples de test, entrée SSH + SST du jour ---
kw = dict(npz_path=f"{D}/exemples_GS_feuille23.npz", csv_path=f"{D}/exemples_GS_feuille23.csv")
jeu = SwotNadirKarinDataset(jeu="test", **kw, sst_prefix=f"{D}/sst_GS_pavage_f23", sst_feuille=8, use_sst=True, sst_jours="j15")
dates = pd.to_datetime(jeu.meta.t_debut, format="mixed")
garder = np.arange(len(dates))

modeles = {}
for nom, poids in FT.items():
    m = SimVP_Model_no_skip_sst(in_shape=(30, 2, N, N), model_type="gsta", hid_S=8, hid_T=128, drop=0.2, drop_path=0.15).cuda()
    m.load_state_dict(torch.load(poids, map_location="cuda", weights_only=False)); m.eval()
    modeles[nom] = m

NOMS = ["reference"] + list(FT)
seg = {k: [] for k in ["swot"] + NOMS}
lignes = []
lon_min, lon_max, lat_min, lat_max = BOITE
for i in garder:
    f = jeu.meta.fichier.iat[i]
    jour = dates.iat[i].strftime("%Y%m%d")
    ref = xr.open_dataset(sorted(glob.glob(f"{REFERENCE}/*_{jour}_*.nc"))[-1]).isel(time=0).load()
    x, _ = jeu[i]
    with torch.no_grad():
        sorties = {nom: m(x[None].cuda())[0, J, 0].cpu().numpy() * STD + MOY for nom, m in modeles.items()}

    ds = ouvrir_swot(f)
    lon, lat = ds.longitude.values, ds.latitude.values

    # --- RMSE (comme rmse_du_jour / comparaison_swot.ipynb : boîte stricte, chaque modèle ses points valides) ---
    swot = ds["ssh_corr"].values
    lon_norm = (lon + 180) % 360 - 180
    masque = (lon_norm > lon_min) & (lon_norm < lon_max) & (lat > lat_min) & (lat < lat_max) & np.isfinite(swot)
    valeurs = {"reference": ref.sla.interp(longitude=xr.DataArray(lon[masque] % 360, dims="points"),
                                           latitude=xr.DataArray(lat[masque], dims="points")).values}
    for nom, s in sorties.items():
        valeurs[nom] = ft_aux_points(s, lon_norm[masque], lat[masque])
    ligne = {"fichier": os.path.basename(f), "date": dates.iat[i], "n_swot": int(masque.sum())}
    for nom, v in valeurs.items():
        e = v - swot[masque]
        ligne[nom] = float(np.sqrt(np.nanmean(e ** 2)))
        ligne[f"n_{nom}"] = int(np.isfinite(e).sum())
    lignes.append(ligne)

    # --- segments PSD (comme segments_du_jour de psd_neurost_swot.ipynb, avec trois modèles) ---
    ctd = ds.cross_track_distance.values
    for cible in COLONNES:
        j = np.nanargmin(np.abs(ctd - cible))
        if np.abs(ctd[j] - cible) > 1.0:
            continue
        ssh_col, ref_col = extraire_colonne(ds, ref, j, BOITE)
        lon_col = (ds.longitude.values[:, j] + 180) % 360 - 180
        cols = {"reference": ref_col}
        for nom, s in sorties.items():
            cols[nom] = np.where(np.isfinite(ssh_col), ft_aux_points(s, lon_col, ds.latitude.values[:, j]), np.nan)
        # trous communs à tous les modèles : mêmes segments SWOT pour tous
        commun = np.all([np.isfinite(c) for c in cols.values()], axis=0)
        ssh_col = np.where(commun, ssh_col, np.nan)
        for k, (nom, c) in enumerate(cols.items()):
            s_swot, s_mod = decouper_segments(ssh_col, c, NPT, PAS)
            if k == 0:
                seg["swot"].extend(s_swot)
            seg[nom].extend(s_mod)
    ds.close()
    print(ligne["date"], " | ".join(f"{nom} {100 * ligne[nom]:.2f}" for nom in NOMS), "cm", flush=True)

df = pd.DataFrame(lignes)
df.to_csv(f"{OUT}/GS_passages.csv", index=False)
np.savez(f"{OUT}/GS_psd.npz", **{k: np.array(v) for k, v in seg.items()})
print(len(df), "passages,", len(seg["swot"]), "segments")
for nom in NOMS:
    tout = np.sqrt(np.nansum(df[nom] ** 2 * df[f"n_{nom}"]) / df[f"n_{nom}"].sum())
    print(f"RMSE globale {nom} : {100 * tout:.2f} cm (moyenne par passage {100 * df[nom].mean():.2f} cm)")
