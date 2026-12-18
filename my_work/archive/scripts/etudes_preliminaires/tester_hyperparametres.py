"""Étude des hyperparamètres du fine-tuning, sur la feuille 23 (là où on les a choisis).

On part du réglage retenu (lr = 3e-5, batch 4, BatchNorm figées, dropout actif) et on ne change
qu'une chose à la fois. Chaque réglage est entraîné 30 époques avec 3 graines (0, 1, 2) :
la graine change l'ordre des batchs et le dropout, donc l'écart entre graines montre ce qui relève du hasard.
Sortie : my_work/runs/archive/etude_hyperparametres_feuille23/hyperparametres.json, une entrée par (réglage, graine) avec la RMSE val à chaque époque.
Lancer depuis la racine du projet :
  python -u my_work/scripts/archive/tester_hyperparametres.py > my_work/runs/archive/logs_divers/log_hyperparametres.txt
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
SORTIE = f"{RACINE}/my_work/runs/archive/etude_hyperparametres_feuille23/hyperparametres.json"
POIDS = f"{RACINE}/input_data/model_weights/simvp_ssh_ns1000000_global_weights_epoch45"
N_EPOQUES, GRAINES, J, STD_SSH = 30, [0, 1, 2], 15, 0.0986
device = "cuda"

# Le réglage retenu, puis les variantes : (groupe, nom affiché, réglages modifiés).
BASE = dict(lr=3e-5, batch=4, bn_figees=True, dropout=True, gel="")
VARIANTES = [
    ("lr", "lr = 1e-4", dict(lr=1e-4)),
    ("lr", "lr = 3e-5 (retenu)", dict()),
    ("lr", "lr = 1e-5", dict(lr=1e-5)),
    ("batchnorm", "BatchNorm figées (retenu)", dict()),
    ("batchnorm", "BatchNorm libres", dict(bn_figees=False)),
    ("dropout", "dropout actif (retenu)", dict()),
    ("dropout", "sans dropout", dict(dropout=False)),
    ("batch", "batch 4 (retenu)", dict()),
    ("batch", "batch 8", dict(batch=8)),
    ("batch", "batch 16", dict(batch=16)),
    # gel : les blocs nommés ne sont plus entraînés (enc = encodeur, hid = traducteur, dec = décodeur)
    ("gel", "tout entraîné (retenu)", dict()),
    ("gel", "encodeur gelé", dict(gel="enc")),
    ("gel", "traducteur gelé", dict(gel="hid")),
]
# Groupes à lancer : ceux donnés en argument (ex. « gel »), sinon tous.
# Les résultats déjà présents dans le .json sont gardés et ne sont pas recalculés.
GROUPES = sys.argv[1:] or sorted({v[0] for v in VARIANTES})

# Les données ne changent pas d'un run à l'autre : on les charge une seule fois.
kw = dict(npz_path=f"{DONNEES}/exemples_GS_feuille23.npz", csv_path=f"{DONNEES}/exemples_GS_feuille23.csv")
ds_train = SwotNadirKarinDataset(jeu="train", **kw)
dl_val = DataLoader(SwotNadirKarinDataset(jeu="val", **kw), batch_size=8)
sd = torch.load(POIDS, map_location=device, weights_only=False)["model_state_dict"]
POIDS_INIT = {k.removeprefix("module."): v for k, v in sd.items()}


def rmse_val(model):
    # RMSE (cm) sur tous les points KaRIn de la validation, au jour 15, modèle en évaluation.
    model.eval()
    se, n = 0.0, 0
    with torch.no_grad():
        for x, y in dl_val:
            x, y = x.to(device), y.to(device)
            c = y[:, J]
            reel = c[..., 2] != 0                                   # vrais points, pas le remplissage
            v = interpolate_values(model(x)[:, J], c[..., :2])      # carte lue aux positions KaRIn
            se += (((v - c[..., 2]) ** 2) * reel).sum().item()
            n += reel.sum().item()
    return 100 * STD_SSH * np.sqrt(se / n)


def mode_entrainement(model, bn_figees, dropout):
    # train() active dropout et BatchNorm ; on remet ensuite en évaluation ce qu'on veut figer.
    model.train()
    for m in model.modules():
        if bn_figees and isinstance(m, torch.nn.BatchNorm2d):
            m.eval()                                                # BatchNorm : statistiques d'origine
        if not dropout and isinstance(m, torch.nn.Dropout):
            m.eval()                                                # dropout éteint
        if not dropout and type(m).__name__ == "DropPath":
            m.eval()                                                # drop_path : l'autre forme de dropout de SimVP


def entrainer(lr, batch, bn_figees, dropout, gel, graine):
    torch.manual_seed(graine)                                       # même graine = même ordre de batchs et même dropout
    model = SimVP_Model_no_skip(in_shape=(30, 1, 128, 128), model_type="gsta", hid_S=8, hid_T=128,
                                drop=0.2, drop_path=0.15).to(device)
    model.load_state_dict(POIDS_INIT)
    # Geler un bloc : ses poids ne reçoivent plus de gradient, et on ne les donne pas à l'optimiseur.
    for nom_bloc in gel.split(","):
        if nom_bloc:
            for p in getattr(model, nom_bloc).parameters():
                p.requires_grad = False
    dl_train = DataLoader(ds_train, batch_size=batch, shuffle=True)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    val = [rmse_val(model)]                                         # époque 0 = avant fine-tuning
    loss = []
    for _ in range(N_EPOQUES):
        mode_entrainement(model, bn_figees, dropout)
        tot = 0.0
        for x, y in dl_train:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            l = torch_tracked_mse_interp(model(x)[:, J:J + 1], y[:, J:J + 1])
            l.backward()
            opt.step()
            tot += l.item()
        loss.append(tot / len(dl_train))
        val.append(rmse_val(model))
    return loss, val


import os
resultats = json.load(open(SORTIE)) if os.path.exists(SORTIE) else []
resultats = [r for r in resultats if r["groupe"] not in GROUPES]   # on refait les groupes demandés
deja_fait = {}       # le réglage retenu apparaît dans chaque groupe : on ne l'entraîne qu'une fois par graine
for groupe, nom, modif in VARIANTES:
    if groupe not in GROUPES:
        continue
    reglage = {**BASE, **modif}
    for g in GRAINES:
        t0 = time.time()
        cle = (tuple(sorted(reglage.items())), g)
        if cle not in deja_fait:
            deja_fait[cle] = entrainer(graine=g, **reglage)
        loss, val = deja_fait[cle]
        best = int(np.argmin(val))
        resultats.append({"groupe": groupe, "nom": nom, **reglage, "graine": g, "loss_train": loss, "rmse_val": val})
        print(f"{groupe:9s} {nom:26s} graine {g} | avant {val[0]:.2f}  meilleure {val[best]:.2f} cm (ép. {best})"
              f"  ép. 30 {val[-1]:.2f} cm  ({time.time() - t0:.0f} s)", flush=True)
        json.dump(resultats, open(SORTIE, "w"), indent=1)          # sauvegarde au fur et à mesure
print("FINI", flush=True)
