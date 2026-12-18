"""Influence du seuil de cases nadir sur le fine-tuning SSH seule, sur les 44 feuilles du Gulf Stream.

Question : faut-il garder les exemples où la trace ne fait que traverser un coin de la feuille (peu de cases nadir) ?
On fait varier le seuil n_nadir_min de l'ENTRAÎNEMENT seulement (1 = tous les exemples, 75 = notre choix actuel).
La validation, elle, est la même pour tous les runs : tous les exemples val (seuil 1), puis on sépare
  - « longues » : traces d'au moins 75 cases (notre validation habituelle) ;
  - « courtes » : traces de 1 à 74 cases, pour voir si les entraîner aide sur ce type d'exemple.
Même nombre de pas pour tous (le gain arrive en ~500 pas) : on compare la qualité des exemples à calcul égal.
Réglage retenu sinon : lr 3e-5, batch 4, BatchNorm figées, dropout actif. 3 graines par seuil.
Sortie : my_work/runs/archive/44_feuilles/seuil_nadir.json.
Lancer depuis la racine du projet :
  python -u my_work/scripts/archive/tester_seuil_nadir.py > my_work/runs/archive/logs_divers/log_seuil_nadir.txt
"""
import json
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

RACINE = "/home/nora/projects/NeurOST"
sys.path += [RACINE, f"{RACINE}/src", *[f"{RACINE}/my_work/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
from dataset_swot import SwotNadirKarinDataset
from src.simvp_model import SimVP_Model_no_skip
from src.pytorch_losses import torch_tracked_mse_interp, interpolate_values

DONNEES = f"{RACINE}/my_work/donnees"
SORTIE = f"{RACINE}/my_work/runs/archive/44_feuilles/seuil_nadir.json"
POIDS = f"{RACINE}/input_data/model_weights/simvp_ssh_ns1000000_global_weights_epoch45"
SEUILS = [1, 30, 60, 75, 105, 120]          # n_nadir_min de l'entraînement
GRAINES = [0, 1, 2]
N_PAS, VAL_TOUS_LES = 2500, 500             # 2 500 pas = environ une époque avec le seuil 75
LR, BATCH, J, STD_SSH, SEUIL_LONG = 3e-5, 4, 15, 0.0986, 75
device = "cuda"

kw = dict(npz_path=f"{DONNEES}/archive_44_feuilles/exemples_GS_toutes_feuilles.npz", csv_path=f"{DONNEES}/archive_44_feuilles/exemples_GS_toutes_feuilles.csv")
# Validation commune : TOUS les exemples val, puis masque longues / courtes.
ds_val = SwotNadirKarinDataset(jeu="val", n_nadir_min=1, **kw)
dl_val = DataLoader(ds_val, batch_size=8, num_workers=4)
longues = (ds_val.meta["n_nadir"] >= SEUIL_LONG).values
print(f"val : {len(ds_val)} ex., dont {longues.sum()} longues (>= {SEUIL_LONG} cases) et {(~longues).sum()} courtes",
      flush=True)
sd = torch.load(POIDS, map_location=device, weights_only=False)["model_state_dict"]
POIDS_INIT = {k.removeprefix("module."): v for k, v in sd.items()}


def nouveau_modele():
    m = SimVP_Model_no_skip(in_shape=(30, 1, 128, 128), model_type="gsta", hid_S=8, hid_T=128,
                            drop=0.2, drop_path=0.15).to(device)
    m.load_state_dict(POIDS_INIT)
    return m


def rmse_val(model):
    # RMSE (cm) sur les points KaRIn du jour 15 : val longues, val courtes, val entière.
    model.eval()
    se, n = [], []
    with torch.no_grad():
        for x, y in dl_val:
            x, y = x.to(device), y.to(device)
            c = y[:, J]
            reel = c[..., 2] != 0
            v = interpolate_values(model(x)[:, J], c[..., :2])
            se.append((((v - c[..., 2]) ** 2) * reel).sum(1).cpu())
            n.append(reel.sum(1).cpu())
    se, n = torch.cat(se).numpy(), torch.cat(n).numpy()
    r = lambda k: float(100 * STD_SSH * np.sqrt(se[k].sum() / n[k].sum()))
    return {"longues": r(longues), "courtes": r(~longues), "toutes": r(np.ones_like(longues))}


def mode_entrainement(model):
    model.train()
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.eval()


# Point de départ : NeurOST d'origine, le même pour tous les seuils.
avant = rmse_val(nouveau_modele())
print("avant fine-tuning :", {k: round(v, 2) for k, v in avant.items()}, flush=True)
resultats = []
for seuil in SEUILS:
    ds_train = SwotNadirKarinDataset(jeu="train", n_nadir_min=seuil, **kw)
    n_passages = ds_train.meta.fichier.nunique()
    for g in GRAINES:
        t0 = time.time()
        torch.manual_seed(g)
        model = nouveau_modele()
        opt = torch.optim.Adam(model.parameters(), lr=LR)
        dl_train = DataLoader(ds_train, batch_size=BATCH, shuffle=True, num_workers=4)
        historique, pas = [{"pas": 0, **avant}], 0
        mode_entrainement(model)
        while pas < N_PAS:                                    # on boucle sur les époques jusqu'à N_PAS pas
            for x, y in dl_train:
                x, y = x.to(device), y.to(device)
                opt.zero_grad()
                loss = torch_tracked_mse_interp(model(x)[:, J:J + 1], y[:, J:J + 1])
                loss.backward()
                opt.step()
                pas += 1
                if pas % VAL_TOUS_LES == 0:
                    historique.append({"pas": pas, **rmse_val(model)})
                    mode_entrainement(model)
                if pas >= N_PAS:
                    break
        meilleur = min(historique[1:], key=lambda h: h["longues"])      # arrêt précoce sur la val habituelle
        resultats.append({"seuil": seuil, "graine": g, "n_train": len(ds_train), "n_passages": n_passages,
                          "historique": historique, "meilleur": meilleur})
        print(f"seuil {seuil:3d} ({len(ds_train):5d} ex., {n_passages} passages) graine {g} | meilleur pas "
              f"{meilleur['pas']} : longues {meilleur['longues']:.2f}  courtes {meilleur['courtes']:.2f}  "
              f"toutes {meilleur['toutes']:.2f} cm  ({time.time() - t0:.0f} s)", flush=True)
        json.dump({"avant": avant, "runs": resultats}, open(SORTIE, "w"), indent=1)
print("FINI", flush=True)
