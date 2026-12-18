"""Loss d'entraînement au pas 0 (NeurOST d'origine, avant fine-tuning) de chaque expérience, pour compléter les courbes
d'entraînement, dont le premier point est au pas 100.

Pour chaque expérience, région et graine : 100 batchs de 4 exemples d'entraînement tirés au hasard (graine de l'entraînement),
loss de NeurOST d'origine calculée exactement comme pendant l'entraînement (même loss, dropout actif, BatchNorm figées).
C'est donc un point de même nature que ceux de la courbe (moyenne de la loss sur 100 pas).
Pour l'apprentissage des anomalies, on calcule aussi la loss de la référence seule (anomalie prédite nulle) sur tout le jeu
d'entraînement : c'est le niveau à battre.

Utilisation, depuis la racine du dépôt :
    python my_work/scripts/4_analyses/loss_pas0.py
Sortie : my_work/donnees/analyses/courbes/loss_pas0.json, lu par 5_figures/figure_courbes.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.append(str(Path(__file__).resolve().parents[1] / "3_entrainement"))
import outils_entrainement as O

N_BATCHS = O.VAL_TOUS_LES          # un point de courbe = moyenne de la loss sur 100 pas
GRAINES = (0, 1, 2)
SORTIE = O.RACINE / "my_work/donnees/analyses/courbes/loss_pas0.json"


def jeu_train(experience, region):
    """(jeu d'entraînement, modèle) tels que l'expérience les utilise."""
    if experience in ("1_nadir_ssh", "1_nadir_ssh_sst"):
        sst = "mur" if experience.endswith("sst") else None
        return O.exemples(region, "aleatoire", "train", sst), ("ssh_sst" if sst else "ssh")
    if experience in ("2_nadirs_ssh_sst", "2_nadirs_ssh"):
        sst = experience.endswith("sst")
        ds = O.DeuxNadirs(region, "aleatoire", "train", sst=sst)
        return Subset(ds, np.flatnonzero(ds.disponible)), ("ssh_sst" if sst else "ssh")
    return O.jeux_anomalies(region)[0], "ssh"


def loss_reference(ds):
    """Loss d'une prédiction nulle (référence seule), moyenne sur des batchs de 4 couvrant tout le jeu."""
    pertes = []
    for _, y in DataLoader(ds, batch_size=O.BATCH, shuffle=True, num_workers=4, generator=torch.Generator().manual_seed(0)):
        y = y[:, O.J:O.J + 1].to(O.device)
        pertes.append(O.torch_tracked_mse_interp(torch.zeros(y.shape[0], 1, 1, 128, 128, device=O.device), y).item())
    return float(np.mean(pertes))


def main():
    res = json.load(open(SORTIE)) if SORTIE.exists() else {}
    for experience in ("1_nadir_ssh", "1_nadir_ssh_sst", "2_nadirs_ssh_sst", "2_nadirs_ssh", "anomalies"):
        for region in ("gulf_stream", "acores"):
            ds, nom = jeu_train(experience, region)
            m = O.modele(nom)
            r = {"pas0": []}
            for g in GRAINES:
                torch.manual_seed(g)
                O.mode_entrainement(m)
                dl = DataLoader(ds, batch_size=O.BATCH, shuffle=True, num_workers=4, generator=torch.Generator().manual_seed(g))
                pertes = []
                with torch.no_grad():
                    for k, (x, y) in enumerate(dl):
                        if k == N_BATCHS:
                            break
                        x, y = x.to(O.device), y.to(O.device)
                        pertes.append(O.torch_tracked_mse_interp(m(x)[:, O.J:O.J + 1], y[:, O.J:O.J + 1]).item())
                r["pas0"].append(float(np.mean(pertes)))
            if experience == "anomalies":
                r["reference_seule"] = loss_reference(ds)
            res.setdefault(experience, {})[region] = r
            print(experience, region, r, flush=True)
            del m
            torch.cuda.empty_cache()
    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(SORTIE, "w"), indent=1)
    print("écrit", SORTIE)


if __name__ == "__main__":
    main()
