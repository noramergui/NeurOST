"""Évalue les modèles fine-tunés au Gulf Stream sur un patch qu'AUCUN n'a vu à l'entraînement (test de généralisation
single patch contre multi patch), avec la même RMSE que le test du fine-tuning (aux points KaRIn du jour 15, prédiction
lue au point exact par interpolation bilinéaire, comme la loss).

Modèles (poids de la graine 0) :
  - NeurOST d'origine, sans fine-tuning, dans notre configuration (SSH + SST 30 jours, poids epoch46) ;
  - fine-tunings Gulf Stream SSH seule, SST du jour, SST 30 jours, en single et en multi patch ;
  - la référence NeurOST (cartes fusionnées swon + Sentinel-6, SSH + SST 30 jours, périodes de test), si elle existe.
Exemples : le jeu de TEST du patch (mêmes périodes de test que le Gulf Stream, mêmes règles de construction).
Usage (depuis la racine du projet) :  python my_work/scripts/4_analyses/evaluer_autre_patch.py <zone>     zone : Azo, Kuro
Sorties : my_work/runs/evaluation_autre_patch/<zone>/rmse_par_exemple.csv et resume.json
"""
import glob
import json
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
from src.simvp_model import SimVP_Model_no_skip, SimVP_Model_no_skip_sst
from src.pytorch_losses import interpolate_values

D = f"{R}/my_work/donnees"
NST = f"{R}/predictions/merged_products"
RUNS = f"{R}/my_work/runs"
STD, MOY, J = 0.0986, 0.074, 15
ZONES = {   # zone : exemples, SST, grille du patch, référence NeurOST
    "Azo": dict(npz=f"{D}/exemples_Azo_single.npz", csv=f"{D}/exemples_Azo_single.csv", sst=f"{D}/sst_Azo_single",
                grille=f"{D}/coord_grids_Azo_single.npy", reference=f"{NST}/NeurOST_SSH-SST_Azo_swon_s6lr_test"),
    # Kuroshio : patch NeurOST natif n° 4864 de input_data/coord_grids.npy (centre 145,9°E, 35,25°N), courant de bord ouest
    "Kuro": dict(npz=f"{D}/exemples_Kuro_single.npz", csv=f"{D}/exemples_Kuro_single.csv", sst=f"{D}/sst_Kuro_single",
                 grille=f"{D}/coord_grids_Kuro_single.npy", reference=f"{NST}/NeurOST_SSH-SST_Kuro_swon_s6lr_test"),
}
MODELES = {  # nom : (poids, jours de SST : None = SSH seule, "j15" = jour du passage, "tous" = 30 jours)
    "NeurOST d'origine (SST 30 j, sans fine-tuning)": (f"{R}/input_data/model_weights/simvp_ssh_sst_ns1000000global_weights_epoch46", "tous"),
    "SSH seule, single patch": (f"{RUNS}/experience1/poids_base_A.pt", None),
    "SSH seule, multi patch": (f"{RUNS}/experience1/poids_base_B.pt", None),
    "SST 1 j, single patch": (f"{RUNS}/experience_sst_1j/poids_ssh_sst_A.pt", "j15"),
    "SST 1 j, multi patch": (f"{RUNS}/experience_sst_1j/poids_ssh_sst_B.pt", "j15"),
    "SST 30 j, single patch": (f"{RUNS}/experience_sst/poids_ssh_sst_A.pt", "tous"),
    "SST 30 j, multi patch": (f"{RUNS}/experience_sst/poids_ssh_sst_B.pt", "tous"),
}
for _g in (1, 2):   # graines 1 et 2 du SST 30 j (experience_sst_graines.py)
    for _jeu, _nom in (("A", "single"), ("B", "multi")):
        MODELES[f"SST 30 j, {_nom} patch (graine {_g})"] = (f"{RUNS}/experience_sst/poids_ssh_sst_{_jeu}_g{_g}.pt", "tous")

zone = sys.argv[1]
Z = ZONES[zone]
SORTIE = f"{RUNS}/evaluation_autre_patch/{zone}"
os.makedirs(SORTIE, exist_ok=True)
GRILLE = np.load(Z["grille"])[0]

kw = dict(npz_path=Z["npz"], csv_path=Z["csv"])
jeux = {None: SwotNadirKarinDataset(jeu="test", **kw)}
for jours in ("j15", "tous"):
    jeux[jours] = SwotNadirKarinDataset(jeu="test", **kw, sst_prefix=Z["sst"], use_sst=True, sst_jours=jours)
    assert list(jeux[jours].meta.fichier) == list(jeux[None].meta.fichier), f"exemples différents (SST {jours})"
meta = jeux[None].meta
dates = pd.to_datetime(meta.t_debut, format="mixed")
lignes = [{"fichier": f.split("/")[-1], "date": d} for f, d in zip(meta.fichier, dates)]
erreurs = {}

# référence : carte du jour du passage, lue à la lon/lat exacte de chaque point KaRIn
if os.path.isdir(Z["reference"]):
    nom = "NeurOST référence (swon + Sentinel-6, SSH + SST 30 j)"
    erreurs[nom] = []
    for k in range(len(meta)):
        _, y = jeux[None][k]
        c = y[J][y[J, :, 2] != 0].numpy()
        lon = map_coordinates(GRILLE[..., 0], [c[:, 1], c[:, 0]], order=1)
        lat = map_coordinates(GRILLE[..., 1], [c[:, 1], c[:, 0]], order=1)
        f = sorted(glob.glob(f"{Z['reference']}/*_{dates.iat[k]:%Y%m%d}_*.nc"))[-1]
        v = xr.open_dataset(f).isel(time=0).sla.interp(longitude=xr.DataArray(lon % 360, dims="p"),
                                                         latitude=xr.DataArray(lat, dims="p")).values
        e = (v - (c[:, 2] * STD + MOY))[np.isfinite(v)]
        erreurs[nom].append((np.sum(e ** 2), len(e)))
        lignes[k][nom] = 100 * np.sqrt(np.mean(e ** 2))

for nom, (poids, jours) in MODELES.items():
    avec_sst = jours is not None
    m = (SimVP_Model_no_skip_sst if avec_sst else SimVP_Model_no_skip)(
        in_shape=(30, 2 if avec_sst else 1, 128, 128), model_type="gsta", hid_S=8, hid_T=128, drop=0.2, drop_path=0.15).cuda()
    sd = torch.load(poids, map_location="cuda", weights_only=False)
    sd = sd.get("model_state_dict", sd)
    m.load_state_dict({k.removeprefix("module."): v for k, v in sd.items()}); m.eval()
    erreurs[nom] = []
    for k in range(len(meta)):
        x, y = jeux[jours][k]
        with torch.no_grad():
            p = m(x[None].cuda())[:, J]
        c = y[J][y[J, :, 2] != 0].cuda()
        v = interpolate_values(p, c[None, :, :2])[0]
        e = ((v - c[:, 2]) * STD).cpu().numpy()
        erreurs[nom].append((np.sum(e ** 2), len(e)))
        lignes[k][nom] = 100 * np.sqrt(np.mean(e ** 2))

df = pd.DataFrame(lignes)
df.to_csv(f"{SORTIE}/rmse_par_exemple.csv", index=False)
resume = {"zone": zone, "n_exemples": len(df), "rmse_globale_cm": {}, "rmse_moyenne_par_exemple_cm": {}}
for nom, liste in erreurs.items():
    s, n = np.sum([a for a, _ in liste]), np.sum([b for _, b in liste])
    resume["rmse_globale_cm"][nom] = float(100 * np.sqrt(s / n))
    resume["rmse_moyenne_par_exemple_cm"][nom] = float(df[nom].mean())
json.dump(resume, open(f"{SORTIE}/resume.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(resume, indent=1, ensure_ascii=False))
