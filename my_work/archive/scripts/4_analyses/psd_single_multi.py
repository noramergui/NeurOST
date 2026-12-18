"""PSD et RMSE le long de la fauchée, pour le choix single / multi patch, sur un patch de test (Gulf Stream ou Kuroshio).

Même méthode que psd_reference_vs_ft.py (donc que psd_neurost_swot.ipynb et comparaison_swot.ipynb), étendue à
tous les modèles : référence NeurOST (cartes fusionnées), NeurOST d'origine sans fine-tuning (SST 30 j), et les
fine-tunings SSH seule, SST du jour, SST 30 j en single et multi patch (graine 0).
Passages : tous les exemples de test du patch. SWOT : ssh_corr dans la boîte de la zone. Modèles du patch : sortie au
jour 15 interpolée en bilinéaire aux points SWOT ; référence : carte du jour interpolée aux points SWOT (extraire_colonne).
PSD : 12 colonnes à ±10…60 km, trous communs à TOUS les modèles, segments de 200 points à 2 km, fenêtre glissante de 50.
Usage (depuis la racine du projet) :  python my_work/scripts/4_analyses/psd_single_multi.py <zone>     zone : GS, Kuro, Azo
Sorties : my_work/donnees/analyses/single_multi/<zone>_psd.npz (swot + une clé par modèle + passage : indice du passage
          de chaque segment, ligne de <zone>_passages.csv)
          my_work/donnees/analyses/single_multi/<zone>_passages.csv (RMSE par passage, en m, et nombre de points)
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
from src.simvp_model import SimVP_Model_no_skip, SimVP_Model_no_skip_sst
from analyses_neurost_swot import ouvrir_swot, extraire_colonne, decouper_segments, COLONNES, NPT, PAS

D, RUNS, NST = f"{R}/my_work/donnees", f"{R}/my_work/runs", f"{R}/predictions/merged_products"
OUT = f"{D}/analyses/single_multi"
os.makedirs(OUT, exist_ok=True)
L, N, J, STD, MOY = 960e3, 128, 15, 0.0986, 0.074
ZONES = {
    "GS": dict(npz=f"{D}/exemples_GS_feuille23.npz", csv=f"{D}/exemples_GS_feuille23.csv", sst=f"{D}/sst_GS_pavage_f23", sst_feuille=8,
               grille=np.load(f"{R}/input_data/coord_grids_gulfstream.npy")[23], boite=(-65, -55, 34, 42),
               reference=f"{NST}/NeurOST_SSH-SST_GS_swon_s6lr_test"),
    "Kuro": dict(npz=f"{D}/exemples_Kuro_single.npz", csv=f"{D}/exemples_Kuro_single.csv", sst=f"{D}/sst_Kuro_single", sst_feuille=None,
                 grille=np.load(f"{D}/coord_grids_Kuro_single.npy")[0], boite=(141, 151, 31.5, 39.5),
                 reference=f"{NST}/NeurOST_SSH-SST_Kuro_swon_s6lr_test"),
    # boîte des Açores de analyses_neurost_swot.py
    "Azo": dict(npz=f"{D}/exemples_Azo_single.npz", csv=f"{D}/exemples_Azo_single.csv", sst=f"{D}/sst_Azo_single", sst_feuille=None,
                grille=np.load(f"{D}/coord_grids_Azo_single.npy")[0], boite=(-33, -24, 29, 37),
                reference=f"{NST}/NeurOST_SSH-SST_Azo_swon_s6lr_test"),
}
MODELES = {  # clé : (poids, jours de SST : None = SSH seule, "j15" = jour du passage, "tous" = 30 jours)
    "origine_sst30": (f"{R}/input_data/model_weights/simvp_ssh_sst_ns1000000global_weights_epoch46", "tous"),
    "ssh_single": (f"{RUNS}/experience1/poids_base_A.pt", None),
    "ssh_multi": (f"{RUNS}/experience1/poids_base_B.pt", None),
    "sst1j_single": (f"{RUNS}/experience_sst_1j/poids_ssh_sst_A.pt", "j15"),
    "sst1j_multi": (f"{RUNS}/experience_sst_1j/poids_ssh_sst_B.pt", "j15"),
    "sst30_single": (f"{RUNS}/experience_sst/poids_ssh_sst_A.pt", "tous"),
    "sst30_multi": (f"{RUNS}/experience_sst/poids_ssh_sst_B.pt", "tous"),
}
for _g in (1, 2):   # graines 1 et 2 du SST 30 j (experience_sst_graines.py)
    for _jeu, _nom in (("A", "single"), ("B", "multi")):
        MODELES[f"sst30_{_nom}_g{_g}"] = (f"{RUNS}/experience_sst/poids_ssh_sst_{_jeu}_g{_g}.pt", "tous")

zone = sys.argv[1]
if zone == "Azo":   # Açores : modèle du Gulf Stream et modèles réentraînés aux Açores (experience_azores_sst30.py), graine 0
    MODELES = {k: MODELES[k] for k in ("origine_sst30", "sst30_multi")}
    MODELES.update({"azo_single": (f"{RUNS}/experience_azores_sst30/poids_S1_g0.pt", "tous"),
                    "azo_multi": (f"{RUNS}/experience_azores_sst30/poids_A1_g0.pt", "tous")})
Z = ZONES[zone]
G = Z["grille"]
LON0, LAT0 = G[63:65, 63:65, 0].mean(), G[63:65, 63:65, 1].mean()
lon_min, lon_max, lat_min, lat_max = Z["boite"]


def aux_points(carte, lon, lat):
    """Sortie 128 x 128 du patch lue aux points (lon, lat) en bilinéaire ; NaN hors du patch (comme psd_reference_vs_ft)."""
    x, y, z = ll2xyz(lat, (lon - LON0 + 180) % 360 - 180, 0, LAT0, 0, 0, transformer_ll2xyz)
    dedans = (z > -1e6) & (np.abs(x) < L / 2) & (np.abs(y) < L / 2) & np.isfinite(lon) & np.isfinite(lat)
    v = np.full(lon.shape, np.nan)
    v[dedans] = map_coordinates(carte, [(L / 2 - y[dedans]) * (N - 1) / L, (x[dedans] + L / 2) * (N - 1) / L], order=1, mode="nearest")
    return v


# --- données : une entrée par configuration de SST ---
kw = dict(npz_path=Z["npz"], csv_path=Z["csv"])
jeux = {None: SwotNadirKarinDataset(jeu="test", **kw)}
for jours in ("j15", "tous"):
    opt = dict(sst_prefix=Z["sst"], use_sst=True, sst_jours=jours)
    if Z["sst_feuille"] is not None:
        opt["sst_feuille"] = Z["sst_feuille"]
    jeux[jours] = SwotNadirKarinDataset(jeu="test", **kw, **opt)
    assert list(jeux[jours].meta.fichier) == list(jeux[None].meta.fichier)
meta = jeux[None].meta
dates = pd.to_datetime(meta.t_debut, format="mixed")

# --- sorties de tous les modèles sur tous les exemples (jour 15, en mètres) ---
sorties = {k: [] for k in MODELES}
for nom, (poids, jours) in MODELES.items():
    avec_sst = jours is not None
    m = (SimVP_Model_no_skip_sst if avec_sst else SimVP_Model_no_skip)(
        in_shape=(30, 2 if avec_sst else 1, N, N), model_type="gsta", hid_S=8, hid_T=128, drop=0.2, drop_path=0.15).cuda()
    sd = torch.load(poids, map_location="cuda", weights_only=False)
    sd = sd.get("model_state_dict", sd)
    m.load_state_dict({k.removeprefix("module."): v for k, v in sd.items()}); m.eval()
    for i in range(len(meta)):
        with torch.no_grad():
            sorties[nom].append(m(jeux[jours][i][0][None].cuda())[0, J, 0].cpu().numpy() * STD + MOY)
    del m

NOMS = ["reference"] + list(MODELES)
seg = {k: [] for k in ["swot"] + NOMS}
seg_passage = []                                         # indice du passage de chaque segment (pour les sous-ensembles)
lignes = []
for i in range(len(meta)):
    f = meta.fichier.iat[i]
    ref = xr.open_dataset(sorted(glob.glob(f"{Z['reference']}/*_{dates.iat[i]:%Y%m%d}_*.nc"))[-1]).isel(time=0).load()
    ds = ouvrir_swot(f)
    lon, lat = ds.longitude.values, ds.latitude.values
    # RMSE (comme comparaison_swot.ipynb : boîte stricte, chaque modèle ses points valides)
    swot = ds["ssh_corr"].values
    lon_n = (lon + 180) % 360 - 180
    masque = (lon_n > lon_min) & (lon_n < lon_max) & (lat > lat_min) & (lat < lat_max) & np.isfinite(swot)
    valeurs = {"reference": ref.sla.interp(longitude=xr.DataArray(lon[masque] % 360, dims="points"),
                                           latitude=xr.DataArray(lat[masque], dims="points")).values}
    for nom in MODELES:
        valeurs[nom] = aux_points(sorties[nom][i], lon_n[masque], lat[masque])
    ligne = {"fichier": os.path.basename(f), "date": dates.iat[i], "rms_swot": float(np.sqrt(np.mean(swot[masque] ** 2))),
             "n_swot": int(masque.sum())}
    for nom, v in valeurs.items():
        e = v - swot[masque]
        ligne[nom] = float(np.sqrt(np.nanmean(e ** 2))); ligne[f"n_{nom}"] = int(np.isfinite(e).sum())
    lignes.append(ligne)
    # segments PSD (comme segments_du_jour de psd_neurost_swot.ipynb, trous communs à tous les modèles)
    ctd = ds.cross_track_distance.values
    for cible in COLONNES:
        j = np.nanargmin(np.abs(ctd - cible))
        if np.abs(ctd[j] - cible) > 1.0:
            continue
        ssh_col, ref_col = extraire_colonne(ds, ref, j, Z["boite"])
        lon_col = (ds.longitude.values[:, j] + 180) % 360 - 180
        cols = {"reference": ref_col}
        for nom in MODELES:
            cols[nom] = np.where(np.isfinite(ssh_col), aux_points(sorties[nom][i], lon_col, ds.latitude.values[:, j]), np.nan)
        commun = np.all([np.isfinite(c) for c in cols.values()], axis=0)
        ssh_col = np.where(commun, ssh_col, np.nan)
        for k, (nom, c) in enumerate(cols.items()):
            s_swot, s_mod = decouper_segments(ssh_col, c, NPT, PAS)
            if k == 0:
                seg["swot"].extend(s_swot)
                seg_passage.extend([i] * len(s_swot))
            seg[nom].extend(s_mod)
    ds.close()

df = pd.DataFrame(lignes)
df.to_csv(f"{OUT}/{zone}_passages.csv", index=False)
np.savez(f"{OUT}/{zone}_psd.npz", passage=np.array(seg_passage), **{k: np.array(v) for k, v in seg.items()})
print(zone, len(df), "passages,", len(seg["swot"]), "segments")
for nom in NOMS:
    print(f"  RMSE globale {nom:14s} : {100 * np.sqrt(np.nansum(df[nom] ** 2 * df[f'n_{nom}']) / df[f'n_{nom}'].sum()):.2f} cm")
