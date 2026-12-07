"""Évalue la référence NeurOST (cartes fusionnées swon + Sentinel-6, SSH + SST sur 30 jours) sur les exemples de test du patch
d'évaluation, et les modèles fine-tunés sur exactement les mêmes exemples.

Pour chaque exemple de test : carte NeurOST du jour du passage, interpolée aux centres des cases KaRIn (lon/lat des cases
lus dans la grille du patch), comparée à KaRIn ; même RMSE que pour le fine-tuning (aux points KaRIn du jour 15).
Référence : NeurOST SSH + SST, swon + Sentinel-6 (s6a-lr, temps différé), 30 jours de SSH et de SST, calculé seulement
sur les périodes de test
(lancer_reference_test.sh) : tous les exemples de test sont évalués (2024 et 2025).
Sorties : my_work/runs/evaluation_reference/rmse_par_exemple.csv (une ligne par exemple, une colonne par modèle)
          my_work/runs/evaluation_reference/resume.json (RMSE globale = sur tous les points, comme le test)
Lancer depuis la racine du projet :  python my_work/scripts/evaluer_reference.py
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
sys.path += [R, f"{R}/src", f"{R}/my_work/scripts"]
from dataset_swot import SwotNadirKarinDataset
from src.simvp_model import SimVP_Model_no_skip, SimVP_Model_no_skip_sst
from src.pytorch_losses import interpolate_values

D = f"{R}/my_work/donnees"
SORTIE = f"{R}/my_work/runs/evaluation_reference"
os.makedirs(SORTIE, exist_ok=True)
GRILLE = np.load(f"{R}/input_data/coord_grids_gulfstream.npy")[23]          # (128, 128, 2) lon, lat du patch d'évaluation
NST = f"{R}/predictions/merged_products"
STD, MOY, J = 0.0986, 0.074, 15
REFERENCES = {"NeurOST référence (swon + Sentinel-6, SSH + SST 30 j)": f"{NST}/NeurOST_SSH-SST_GS_swon_s6lr_test"}
MODELES = {  # nom : (poids de la graine 0, jours de SST en entrée : None = SSH seule, "j15" = jour du passage, "tous" = 30 jours)
    "SSH seule, fine-tuning single patch": (f"{R}/my_work/runs/experience1/poids_base_A.pt", None),
    "SSH seule, fine-tuning multi patch": (f"{R}/my_work/runs/experience1/poids_base_B.pt", None),
    "SSH + SST du jour, fine-tuning single patch": (f"{R}/my_work/runs/experience_sst_1j/poids_ssh_sst_A.pt", "j15"),
    "SSH + SST du jour, fine-tuning multi patch": (f"{R}/my_work/runs/experience_sst_1j/poids_ssh_sst_B.pt", "j15"),
    "SSH + SST 30 j, fine-tuning single patch": (f"{R}/my_work/runs/experience_sst/poids_ssh_sst_A.pt", "tous"),
    "SSH + SST 30 j, fine-tuning multi patch": (f"{R}/my_work/runs/experience_sst/poids_ssh_sst_B.pt", "tous"),
}
# graines 1 et 2 du SST 30 j (experience_sst_graines.py), pour la variabilité entre graines
for _g in (1, 2):
    for _jeu, _nom in (("A", "single"), ("B", "multi")):
        MODELES[f"SSH + SST 30 j, fine-tuning {_nom} patch (graine {_g})"] = (f"{R}/my_work/runs/experience_sst/poids_ssh_sst_{_jeu}_g{_g}.pt", "tous")
kw = dict(npz_path=f"{D}/exemples_GS_feuille23.npz", csv_path=f"{D}/exemples_GS_feuille23.csv")
ssh = SwotNadirKarinDataset(jeu="test", **kw)
jeux = {None: ssh}
for jours in ("j15", "tous"):
    jeux[jours] = SwotNadirKarinDataset(jeu="test", **kw, sst_prefix=f"{D}/sst_GS_pavage_f23", sst_feuille=8, use_sst=True, sst_jours=jours)
    # les exemples sont appariés par position : ils doivent être les mêmes, dans le même ordre
    assert list(jeux[jours].meta.fichier) == list(ssh.meta.fichier), f"exemples différents (SST {jours})"
dates = pd.to_datetime(ssh.meta.t_debut, format="mixed")
garder = np.arange(len(dates))                                              # tous les exemples de test

# erreurs au carré par exemple (somme, nombre de points), pour la RMSE par exemple et la RMSE globale
erreurs = {nom: [] for nom in list(REFERENCES) + list(MODELES)}
lignes = []
for i in garder:
    x, y = ssh[i]
    c = y[J][y[J, :, 2] != 0].numpy()                                       # (colonne, ligne, SSH normalisée)
    verite = c[:, 2] * STD + MOY
    lon = map_coordinates(GRILLE[..., 0], [c[:, 1], c[:, 0]], order=1)      # lon/lat de chaque case KaRIn
    lat = map_coordinates(GRILLE[..., 1], [c[:, 1], c[:, 0]], order=1)
    jour = dates.iat[i].strftime("%Y%m%d")
    ligne = {"fichier": ssh.meta.fichier.iat[i].split("/")[-1], "date": dates.iat[i]}
    for nom, dossier in REFERENCES.items():
        carte = xr.open_dataset(sorted(glob.glob(f"{dossier}/*_{jour}_*.nc"))[-1]).isel(time=0).sla
        v = carte.interp(longitude=xr.DataArray(lon % 360, dims="p"), latitude=xr.DataArray(lat, dims="p")).values
        e = (v - verite)[np.isfinite(v)]
        erreurs[nom].append((np.sum(e ** 2), len(e)))
        ligne[nom] = 100 * np.sqrt(np.mean(e ** 2))
    lignes.append(ligne)

for nom, (poids, jours_sst) in MODELES.items():
    avec_sst = jours_sst is not None
    m = (SimVP_Model_no_skip_sst if avec_sst else SimVP_Model_no_skip)(
        in_shape=(30, 2 if avec_sst else 1, 128, 128), model_type="gsta", hid_S=8, hid_T=128, drop=0.2, drop_path=0.15).cuda()
    m.load_state_dict(torch.load(poids, map_location="cuda", weights_only=False)); m.eval()
    jeu = jeux[jours_sst]
    for k, i in enumerate(garder):
        x, y = jeu[i]
        with torch.no_grad():
            p = m(x[None].cuda())[:, J]
        c = y[J][y[J, :, 2] != 0].cuda()
        v = interpolate_values(p, c[None, :, :2])[0]
        e = ((v - c[:, 2]) * STD).cpu().numpy()                            # en mètres
        erreurs[nom].append((np.sum(e ** 2), len(e)))
        lignes[k][nom] = 100 * np.sqrt(np.mean(e ** 2))

df = pd.DataFrame(lignes)
df.to_csv(f"{SORTIE}/rmse_par_exemple.csv", index=False)
resume = {"n_exemples": len(garder), "rmse_globale_cm": {}, "rmse_moyenne_par_exemple_cm": {}}
for nom, liste in erreurs.items():
    s, n = np.sum([a for a, _ in liste]), np.sum([b for _, b in liste])
    resume["rmse_globale_cm"][nom] = float(100 * np.sqrt(s / n))
    resume["rmse_moyenne_par_exemple_cm"][nom] = float(df[nom].mean())
json.dump(resume, open(f"{SORTIE}/resume.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(resume, indent=1, ensure_ascii=False))
