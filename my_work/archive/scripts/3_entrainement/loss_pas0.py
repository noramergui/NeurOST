"""Loss d'entraînement AU PAS 0 (modèle NeurOST d'origine, avant toute correction des poids), pour les courbes de loss.

Les courbes de loss des expériences sont des moyennes sur des tranches de 100 pas : leur premier point (pas 100) est
la moyenne des pas 1 à 100, qui contient déjà l'essentiel de la baisse. Ce script mesure le point de départ, dans les
mêmes conditions que l'entraînement : loss du jour 15 sur tout le jeu d'entraînement, BatchNorm figées, dropout actif
(moyenne sur 3 passages, comme 3 graines) — et aussi sans dropout, pour la variante « sans dropout ».
Sortie : my_work/runs/loss_pas0.json   {"<entrée>_<jeu>": {"avec_dropout": ..., "sans_dropout": ...}}
  entrée : ssh (SSH seule), sst30 (SSH + SST sur 30 jours), sst15 (SSH + SST du jour) ; jeu : A (single), B (multi)
Lancer depuis la racine du projet :  python my_work/scripts/3_entrainement/loss_pas0.py
"""
import json
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

R = "/home/nora/projects/NeurOST"
sys.path += [R, f"{R}/src", *[f"{R}/my_work/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
from dataset_swot import SwotNadirKarinDataset
from src.simvp_model import SimVP_Model_no_skip, SimVP_Model_no_skip_sst
from src.pytorch_losses import torch_tracked_mse_interp

D = f"{R}/my_work/donnees"
W = f"{R}/input_data/model_weights"
J = 15
JEUX = {"A": dict(npz_path=f"{D}/exemples_GS_feuille23.npz", csv_path=f"{D}/exemples_GS_feuille23.csv"),
        "B": dict(npz_path=f"{D}/exemples_GS_pavage.npz", csv_path=f"{D}/exemples_GS_pavage.csv")}
SST = {"A": dict(sst_prefix=f"{D}/sst_GS_pavage_f23", sst_feuille=8), "B": dict(sst_prefix=f"{D}/sst_GS_pavage_f23")}


def modele(avec_sst):
    if avec_sst:
        m = SimVP_Model_no_skip_sst(in_shape=(30, 2, 128, 128), model_type="gsta", hid_S=8, hid_T=128, drop=0.2, drop_path=0.15)
        poids = f"{W}/simvp_ssh_sst_ns1000000global_weights_epoch46"
    else:
        m = SimVP_Model_no_skip(in_shape=(30, 1, 128, 128), model_type="gsta", hid_S=8, hid_T=128, drop=0.2, drop_path=0.15)
        poids = f"{W}/simvp_ssh_ns1000000_global_weights_epoch45"
    sd = torch.load(poids, map_location="cuda", weights_only=False)["model_state_dict"]
    m.load_state_dict({k.removeprefix("module."): v for k, v in sd.items()})
    return m.cuda()


def loss_moyenne(m, ds, dropout, repetitions):
    """Moyenne de la loss (comme à l'entraînement, batch 4) sur tout le jeu, répétée `repetitions` fois."""
    m.train()
    for couche in m.modules():               # BatchNorm toujours figées ; dropout selon le cas
        if isinstance(couche, torch.nn.BatchNorm2d) or (not dropout and (isinstance(couche, torch.nn.Dropout)
                                                                          or type(couche).__name__ == "DropPath")):
            couche.eval()
    valeurs = []
    with torch.no_grad():
        for graine in range(repetitions):
            torch.manual_seed(graine)
            pertes = [torch_tracked_mse_interp(m(x.cuda())[:, J:J + 1], y.cuda()[:, J:J + 1]).item()
                      for x, y in DataLoader(ds, batch_size=4, num_workers=4)]
            valeurs.append(np.mean(pertes))
    return float(np.mean(valeurs))


resultats = {}
for entree, avec_sst, jours in [("ssh", False, None), ("sst30", True, "tous"), ("sst15", True, "j15")]:
    m = modele(avec_sst)
    for jeu in "AB":
        kw = dict(**JEUX[jeu], **(dict(**SST[jeu], use_sst=True, sst_jours=jours) if avec_sst else {}))
        ds = SwotNadirKarinDataset(jeu="train", **kw)
        resultats[f"{entree}_{jeu}"] = {"avec_dropout": loss_moyenne(m, ds, True, 3),
                                        "sans_dropout": loss_moyenne(m, ds, False, 1)}
        print(entree, jeu, resultats[f"{entree}_{jeu}"], flush=True)
json.dump(resultats, open(f"{R}/my_work/runs/loss_pas0.json", "w"), indent=1)
print("écrit my_work/runs/loss_pas0.json")
