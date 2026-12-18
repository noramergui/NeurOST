"""Fine-tuning de NeurOST SSH + SST sur les 44 feuilles du Gulf Stream.

Même méthode que entrainer_toutes_feuilles.py, avec la version SSH + SST de NeurOST :
- entrée (30, 2, 128, 128) : SSH nadir au jour 15 (canal 0), SST MUR (canal 1) sur les jours choisis :
  "tous" (30 jours, comme NeurOST), "j15" (jour du passage seulement) ou "passe" (jours 0 à 15) ;
- poids de départ : simvp_ssh_sst_ns1000000global_weights_epoch46 ;
- seuls les exemples dont la fenêtre de 30 jours a de la SST (toute la période téléchargée).

Évaluation sur le même test (exemples avec SST), pour quatre modèles : SSH seule (origine, fine-tuné 44 feuilles)
et SSH + SST (origine, fine-tuné ici).
Lancer depuis la racine du projet, une fois par mode :
  python my_work/scripts/archive/entrainer_sst.py tous  > my_work/runs/archive/logs_divers/log_entrainement_sst_tous.txt
  python my_work/scripts/archive/entrainer_sst.py j15   > my_work/runs/archive/logs_divers/log_entrainement_sst_j15.txt
  python my_work/scripts/archive/entrainer_sst.py passe > my_work/runs/archive/logs_divers/log_entrainement_sst_passe.txt
"""
import copy
import json
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

RACINE = "/home/nora/projects/NeurOST"
sys.path += [RACINE, f"{RACINE}/src", *[f"{RACINE}/my_work/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
from dataset_swot import SwotNadirKarinDataset
# Deux architectures : SSH seule (1 canal) et SSH + SST (2 canaux, un encodeur par canal).
from src.simvp_model import SimVP_Model_no_skip, SimVP_Model_no_skip_sst
from src.pytorch_losses import torch_tracked_mse_interp, interpolate_values

# ---------- réglages ----------
# Quels jours de SST on donne au réseau : 1er argument de la ligne de commande ("tous" par défaut).
SST_JOURS = sys.argv[1] if len(sys.argv) > 1 else "tous"
DOSSIER = f"{RACINE}/my_work/donnees"
SORTIE = f"{RACINE}/my_work/runs/archive/sst_44_feuilles/runs_sst_{SST_JOURS}"     # un jeu de fichiers par mode
# Les trois jeux de poids utilisés : SSH seule d'origine, SSH + SST d'origine, SSH seule fine-tuné sur 44 feuilles.
POIDS = {"ssh": f"{RACINE}/input_data/model_weights/simvp_ssh_ns1000000_global_weights_epoch45",
         "ssh_sst": f"{RACINE}/input_data/model_weights/simvp_ssh_sst_ns1000000global_weights_epoch46",
         "ssh_ft": f"{RACINE}/my_work/runs/archive/44_feuilles/runs_toutes_feuilles_poids.pt"}
# Validation tous les 250 pas : il y a deux fois moins d'exemples qu'en SSH seule (seulement les dates avec SST).
LR, N_EPOQUES, BATCH, VAL_TOUS_LES = 3e-5, 3, 4, 250
J, STD_SSH = 15, 0.0986

# ---------- données ----------
torch.manual_seed(0)
device = "cuda"
# sst_prefix : le Dataset ne garde que les exemples dont les 30 jours ont de la SST.
kw = dict(npz_path=f"{DOSSIER}/archive_44_feuilles/exemples_GS_toutes_feuilles.npz", csv_path=f"{DOSSIER}/archive_44_feuilles/exemples_GS_toutes_feuilles.csv",
          sst_prefix=f"{DOSSIER}/archive_44_feuilles/sst_GS")
print("SST donnée au réseau :", SST_JOURS, flush=True)
# use_sst=True : l'entrée a 2 canaux (SSH, SST).
ds_train = SwotNadirKarinDataset(jeu="train", use_sst=True, sst_jours=SST_JOURS, **kw)
ds_val = SwotNadirKarinDataset(jeu="val", use_sst=True, sst_jours=SST_JOURS, **kw)
dl_train = DataLoader(ds_train, batch_size=BATCH, shuffle=True, num_workers=4)
dl_val = DataLoader(ds_val, batch_size=8, num_workers=4)
# On affiche aussi le nombre de passages distincts : c'est la vraie taille du jeu (les feuilles se recouvrent).
print(f"train {len(ds_train)} ex. ({ds_train.meta.fichier.nunique()} passages, {len(dl_train)} pas par époque), "
      f"val {len(ds_val)} ex. ({ds_val.meta.fichier.nunique()} passages)", flush=True)


def charger(chemin):
    # Lit des poids, enlève l'enveloppe "model_state_dict" et le préfixe "module." s'ils existent.
    sd = torch.load(chemin, map_location=device, weights_only=False)
    sd = sd.get("model_state_dict", sd)
    return {k.removeprefix("module."): v for k, v in sd.items()}


def nouveau_modele(sst):
    # Construit l'architecture SSH seule (1 canal) ou SSH + SST (2 canaux), avec les réglages de predict_ssh.py.
    cls, c = (SimVP_Model_no_skip_sst, 2) if sst else (SimVP_Model_no_skip, 1)
    return cls(in_shape=(30, c, 128, 128), model_type="gsta", hid_S=8, hid_T=128, drop=0.2, drop_path=0.15).to(device)


def perte(pred, cible):
    # Loss NeurOST au jour 15 seulement (J:J+1 garde l'axe du temps).
    return torch_tracked_mse_interp(pred[:, J:J + 1], cible[:, J:J + 1])


def erreurs_par_exemple(model, dl):
    # Par exemple : somme des écarts au carré aux points KaRIn du jour 15, et nombre de points (SSH normalisée).
    model.eval()
    se, n = [], []
    with torch.no_grad():
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            p = model(x)                                    # le modèle rend toujours 1 carte de SSH par jour
            c = y[:, J]
            reel = c[..., 2] != 0                           # vrais points, pas le remplissage
            v = interpolate_values(p[:, J], c[..., :2])     # carte lue aux positions KaRIn
            se.append((((v - c[..., 2]) ** 2) * reel).sum(1).cpu())
            n.append(reel.sum(1).cpu())
    return torch.cat(se).numpy(), torch.cat(n).numpy()


def rmse_cm(se, n):
    # RMSE sur tous les points, en cm.
    return 100 * STD_SSH * np.sqrt(se.sum() / n.sum())


def mode_entrainement(model):
    # Dropout actif, BatchNorm figées (comme dans le notebook 03).
    model.train()
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.eval()


# ---------- modèle SSH + SST, poids NeurOST d'origine ----------
model = nouveau_modele(sst=True)
poids_init = charger(POIDS["ssh_sst"])
model.load_state_dict(poids_init)
model.eval()

# Point de départ, sur la validation avec SST.
rmse_avant = rmse_cm(*erreurs_par_exemple(model, dl_val))
print(f"RMSE val avant fine-tuning : {rmse_avant:.2f} cm", flush=True)

# ---------- entraînement : exactement la même boucle que entrainer_toutes_feuilles.py ----------
opt = torch.optim.Adam(model.parameters(), lr=LR)
historique = []
meilleure_rmse, meilleurs_poids, meilleur_pas = rmse_avant, copy.deepcopy(model.state_dict()), 0
pas, somme_loss, n_loss, t0 = 0, 0.0, 0, time.time()
for epoque in range(1, N_EPOQUES + 1):
    mode_entrainement(model)
    for x, y in dl_train:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()                  # 1. effacer les gradients
        loss = perte(model(x), y)        # 2. prédire, mesurer l'erreur
        loss.backward()                  # 3. gradients
        opt.step()                       # 4. bouger les poids
        pas += 1
        somme_loss += loss.item()
        n_loss += 1
        if pas % VAL_TOUS_LES == 0:
            rmse_val = rmse_cm(*erreurs_par_exemple(model, dl_val))
            historique.append({"pas": pas, "epoque": round(pas / len(dl_train), 2),
                               "loss_train": somme_loss / n_loss, "rmse_val": rmse_val})
            if rmse_val < meilleure_rmse:                    # nouveau record : on copie les poids
                meilleure_rmse, meilleurs_poids, meilleur_pas = rmse_val, copy.deepcopy(model.state_dict()), pas
            print(f"pas {pas:5d} (époque {pas / len(dl_train):.2f})  loss train {somme_loss / n_loss:.3f}  "
                  f"RMSE val {rmse_val:.2f} cm  ({time.time() - t0:.0f} s)", flush=True)
            somme_loss, n_loss = 0.0, 0
            mode_entrainement(model)

print(f"meilleur pas : {meilleur_pas} (époque {meilleur_pas / len(dl_train):.2f}), "
      f"RMSE val {meilleure_rmse:.2f} cm (avant : {rmse_avant:.2f} cm)", flush=True)
torch.save(meilleurs_poids, f"{SORTIE}_poids.pt")
json.dump(historique, open(f"{SORTIE}_historique.json", "w"), indent=1)

# ---------- test : quatre modèles, mêmes exemples (ceux qui ont de la SST) ----------
lignes = []
# (nom affiché, avec SST ?, poids)
for nom, sst, poids in [("SSH seule, NeurOST d'origine", False, charger(POIDS["ssh"])),
                        ("SSH seule, fine-tuné 44 feuilles", False, charger(POIDS["ssh_ft"])),
                        (f"SSH + SST {SST_JOURS}, NeurOST d'origine", True, poids_init),
                        (f"SSH + SST {SST_JOURS}, fine-tuné", True, meilleurs_poids)]:
    # Même sst_prefix pour tous : les modèles SSH seule sont évalués sur exactement les mêmes exemples,
    # seulement sans le canal SST (use_sst=False).
    # Pour les modèles SST, les mêmes jours de SST qu'à l'entraînement.
    ds_test = SwotNadirKarinDataset(jeu="test", use_sst=sst, sst_jours=SST_JOURS, **kw)
    m = nouveau_modele(sst)
    m.load_state_dict(poids)
    se, n = erreurs_par_exemple(m, DataLoader(ds_test, batch_size=8, num_workers=4))
    f23 = (ds_test.meta["feuille"] == 23).values
    print(f"TEST {nom:40s} : {len(ds_test)} ex. {rmse_cm(se, n):.2f} cm | feuille 23 ({f23.sum()} ex.) "
          f"{rmse_cm(se[f23], n[f23]):.2f} cm", flush=True)
    # Détail par feuille.
    for r in sorted(ds_test.meta["feuille"].unique()):
        k = (ds_test.meta["feuille"] == r).values
        lignes.append({"modele": nom, "feuille": r, "n_exemples": int(k.sum()), "rmse_cm": rmse_cm(se[k], n[k])})
pd.DataFrame(lignes).to_csv(f"{SORTIE}_test_par_feuille.csv", index=False)
print("FINI", flush=True)
