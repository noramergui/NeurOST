"""Diagnostic : une pseudo-fauchée prédite par le fine-tuning peut-elle apporter de l'information au produit 2 satellites ?

Aux points KaRIn (jour 15) de chaque passage de test, on compare l'erreur de la référence NeurOST (swon + Sentinel-6 LR,
SSH + SST 30 j, carte du jour lue à la lon/lat exacte) et celle des fine-tunings (sortie lue au point exact en bilinéaire,
comme la loss). Combiner deux estimations d'erreurs σ_ref < σ_ft bat la meilleure si la corrélation de leurs erreurs
ρ < σ_ref / σ_ft. On calcule ρ et la RMSE de la meilleure combinaison  w·ref + (1−w)·ft.
Le poids w est ajusté par validation croisée entre périodes : pour chaque période de test, w est estimé sur les deux
autres (les cartes de référence n'existent que sur les périodes de test). C'est une borne optimiste du gain possible.
Usage (depuis la racine du projet) :  python my_work/scripts/4_analyses/diagnostic_combinaison.py
Sorties : my_work/donnees/analyses/combinaison/points_<zone>.parquet (une ligne par point KaRIn)
          my_work/donnees/analyses/combinaison/resume.csv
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
from src.simvp_model import SimVP_Model_no_skip_sst
from src.pytorch_losses import interpolate_values

D, NST, RUNS = f"{R}/my_work/donnees", f"{R}/predictions/merged_products", f"{R}/my_work/runs"
OUT = f"{D}/analyses/combinaison"
os.makedirs(OUT, exist_ok=True)
STD, MOY, J = 0.0986, 0.074, 15
ZONES = {
    "GS": dict(npz=f"{D}/exemples_GS_feuille23.npz", csv=f"{D}/exemples_GS_feuille23.csv", sst=f"{D}/sst_GS_pavage_f23", sst_feuille=8,
               grille=np.load(f"{R}/input_data/coord_grids_gulfstream.npy")[23], reference=f"{NST}/NeurOST_SSH-SST_GS_swon_s6lr_test"),
    "Kuro": dict(npz=f"{D}/exemples_Kuro_single.npz", csv=f"{D}/exemples_Kuro_single.csv", sst=f"{D}/sst_Kuro_single", sst_feuille=None,
                 grille=np.load(f"{D}/coord_grids_Kuro_single.npy")[0], reference=f"{NST}/NeurOST_SSH-SST_Kuro_swon_s6lr_test"),
}
MODELES = {  # nom : (poids, jours de SST)
    "sst30_multi": (f"{RUNS}/experience_sst/poids_ssh_sst_B.pt", "tous"),
    "sst30_single": (f"{RUNS}/experience_sst/poids_ssh_sst_A.pt", "tous"),
    "sst1j_multi": (f"{RUNS}/experience_sst_1j/poids_ssh_sst_B.pt", "j15"),
}
PERIODES = {1: "Jan–fév 2024", 2: "Jan–fév 2024", 8: "Août–oct 2024", 9: "Août–oct 2024", 10: "Août–oct 2024",
            4: "Avr–mai 2025", 5: "Avr–mai 2025"}


def points(zone):
    Z = ZONES[zone]
    G = Z["grille"]
    kw = dict(npz_path=Z["npz"], csv_path=Z["csv"])
    jeux = {}
    for jours in ("j15", "tous"):
        opt = dict(sst_prefix=Z["sst"], use_sst=True, sst_jours=jours)
        if Z["sst_feuille"] is not None:
            opt["sst_feuille"] = Z["sst_feuille"]
        jeux[jours] = SwotNadirKarinDataset(jeu="test", **kw, **opt)
    assert list(jeux["j15"].meta.fichier) == list(jeux["tous"].meta.fichier)
    meta = jeux["tous"].meta
    dates = pd.to_datetime(meta.t_debut, format="mixed")
    blocs = []
    for k in range(len(meta)):
        _, y = jeux["tous"][k]
        c = y[J][y[J, :, 2] != 0].numpy()
        lon = map_coordinates(G[..., 0], [c[:, 1], c[:, 0]], order=1)
        lat = map_coordinates(G[..., 1], [c[:, 1], c[:, 0]], order=1)
        f = sorted(glob.glob(f"{Z['reference']}/*_{dates.iat[k]:%Y%m%d}_*.nc"))[-1]
        ref = xr.open_dataset(f).isel(time=0).sla.interp(longitude=xr.DataArray(lon % 360, dims="p"),
                                                         latitude=xr.DataArray(lat, dims="p")).values
        blocs.append(pd.DataFrame({"exemple": k + 1, "date": dates.iat[k], "periode": PERIODES[dates.iat[k].month],
                                   "lon": lon, "lat": lat, "swot": c[:, 2] * STD + MOY, "reference": ref}))
    for nom, (poids, jours) in MODELES.items():
        m = SimVP_Model_no_skip_sst(in_shape=(30, 2, 128, 128), model_type="gsta", hid_S=8, hid_T=128, drop=0.2, drop_path=0.15).cuda()
        sd = torch.load(poids, map_location="cuda", weights_only=False)
        sd = sd.get("model_state_dict", sd)
        m.load_state_dict({kk.removeprefix("module."): v for kk, v in sd.items()}); m.eval()
        for k in range(len(meta)):
            x, y = jeux[jours][k]
            with torch.no_grad():
                p = m(x[None].cuda())[:, J]
            c = y[J][y[J, :, 2] != 0].cuda()
            blocs[k][nom] = (interpolate_values(p, c[None, :, :2])[0] * STD + MOY).cpu().numpy()
        del m
    df = pd.concat(blocs, ignore_index=True)
    return df[np.isfinite(df.reference)]


def rmse(e):
    return 100 * np.sqrt(np.mean(e ** 2))


lignes = []
for zone in ZONES:
    df = points(zone)
    df.to_parquet(f"{OUT}/points_{zone}.parquet")
    er = df.reference - df.swot
    for nom in MODELES:
        ef = df[nom] - df.swot
        comb = np.full(len(df), np.nan)
        poids = {}
        for per in df.periode.unique():               # w ajusté sur les deux autres périodes
            a, t = df.periode != per, df.periode == per
            d = er[a] - ef[a]
            w = -np.sum(ef[a] * d) / np.sum(d ** 2)   # min_w  Σ (w·er + (1−w)·ef)²
            poids[per] = w
            comb[t] = w * er[t] + (1 - w) * ef[t]
        for per, sel in [("toutes", slice(None))] + [(p, (df.periode == p).values) for p in df.periode.unique()]:
            e1, e2, e3 = er[sel].values, ef[sel].values, comb[sel]
            lignes.append(dict(zone=zone, modele=nom, periode=per, n_points=len(e1), rmse_ref=rmse(e1), rmse_ft=rmse(e2),
                               rho=np.corrcoef(e1, e2)[0, 1], seuil=rmse(e1) / rmse(e2), rmse_combinaison=rmse(e3),
                               poids_ref=np.mean(list(poids.values())) if per == "toutes" else poids[per],
                               part_passages_ameliores=np.mean([
                                   rmse(comb[(df.exemple == i).values & np.asarray(sel if not isinstance(sel, slice) else np.ones(len(df), bool))]) <
                                   rmse(er[(df.exemple == i).values & np.asarray(sel if not isinstance(sel, slice) else np.ones(len(df), bool))])
                                   for i in df.exemple[sel].unique()])))
res = pd.DataFrame(lignes)
res["gain_pct"] = 100 * (1 - res.rmse_combinaison / res.rmse_ref)
res.to_csv(f"{OUT}/resume.csv", index=False)
pd.set_option("display.width", 200)
print(res.round(3).to_string(index=False))
