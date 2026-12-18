"""Expérience SST 30 jours, entraînement long : même protocole que experience_sst.py (phase final, SSH + SST),
mais sans plafond fixe à 3 000 pas, avec un arrêt précoce à patience.

Critère d'arrêt :
  - validation (RMSE en cm sur le patch d'évaluation) tous les 100 pas ;
  - une validation compte comme une amélioration si elle bat la meilleure de plus de MIN_DELTA (0,02 cm) ;
  - arrêt quand il n'y a eu aucune amélioration depuis PATIENCE pas (1 500), ou au plus tard à N_PAS_MAX (10 000) ;
  - on garde les poids du meilleur point (la plus petite validation, même sous le seuil), puis test une seule fois.
Réglage de base : lr 3e-5 constant, batch 4, dropout actif, BatchNorm figées, tout entraîné, départ des poids epoch46.
Jeux : A = single patch, B = multi patch (pavage) ; 3 graines chacun ; poids de la graine 0 sauvés (pour les cartes).
Reprenable : les runs déjà dans resultats.json sont sautés.
Sortie : my_work/runs/experience_sst_long/resultats.json et poids_ssh_sst_<jeu>.pt
Lancer depuis la racine du projet :
  python -u my_work/scripts/3_entrainement/experience_sst_long.py > my_work/runs/logs/log_experience_sst_long.txt
"""
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

RACINE = "/home/nora/projects/NeurOST"
sys.path += [RACINE, *[f"{RACINE}/my_work/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
import experience_sst as E   # mêmes données, modèle, RMSE et mode d'entraînement que l'expérience SST
from src.pytorch_losses import torch_tracked_mse_interp

SORTIE = f"{RACINE}/my_work/runs/experience_sst_long"
os.makedirs(SORTIE, exist_ok=True)
N_PAS_MAX, VAL_TOUS_LES, PATIENCE, MIN_DELTA = 10000, 100, 1500, 0.02
GRAINES = [0, 1, 2]


def entrainer(ds_train, dl_val, dl_test, graine):
    torch.manual_seed(graine)
    model = E.modele("ssh_sst")
    opt = torch.optim.Adam(model.parameters(), lr=E.LR)
    dl = DataLoader(ds_train, batch_size=E.BATCH, shuffle=True, num_workers=4)
    histo = [E.rmse_cm(model, dl_val)]
    meilleure, meilleurs, pas_meilleur = histo[0], {k: v.clone() for k, v in model.state_dict().items()}, 0
    reference, pas_reference = histo[0], 0          # dernière amélioration de plus de MIN_DELTA (pour la patience)
    pas, cumul, loss_train, fini = 0, 0.0, [], False
    E.mode_entrainement(model)
    while not fini:
        for x, y in dl:
            x, y = x.to(E.device), y.to(E.device)
            opt.zero_grad()
            loss = torch_tracked_mse_interp(model(x)[:, E.J:E.J + 1], y[:, E.J:E.J + 1])
            loss.backward()
            opt.step()
            cumul += loss.item()
            pas += 1
            if pas % VAL_TOUS_LES == 0:
                loss_train.append(cumul / VAL_TOUS_LES)
                cumul = 0.0
                v = E.rmse_cm(model, dl_val)
                histo.append(v)
                if v < meilleure:
                    meilleure, pas_meilleur = v, pas
                    meilleurs = {k: t.clone() for k, t in model.state_dict().items()}
                if v < reference - MIN_DELTA:
                    reference, pas_reference = v, pas
                E.mode_entrainement(model)
                if pas - pas_reference >= PATIENCE or pas >= N_PAS_MAX:
                    fini = True
                    break
    model.load_state_dict(meilleurs)
    res = {"loss_train": loss_train, "rmse_val": histo, "meilleure_val": meilleure, "pas_meilleur": pas_meilleur,
           "pas_arret": pas, "test": E.rmse_cm(model, dl_test)}
    return res, meilleurs


if __name__ == "__main__":
    t0 = time.time()
    chemin = f"{SORTIE}/resultats.json"
    out = json.load(open(chemin)) if os.path.exists(chemin) else {
        "critere": {"n_pas_max": N_PAS_MAX, "val_tous_les": VAL_TOUS_LES, "patience": PATIENCE, "min_delta_cm": MIN_DELTA},
        "avant": {}, "n": {}, "runs": []}
    faits = {(r["jeu"], r["graine"]) for r in out["runs"]}
    train, dl_val, dl_test = E.donnees(True)
    out["n"] = {"train_A": len(train["A"]), "train_B": len(train["B"]), "val": len(dl_val.dataset), "test": len(dl_test.dataset)}
    if not out["avant"]:
        m0 = E.modele("ssh_sst")
        out["avant"] = {"val": E.rmse_cm(m0, dl_val), "test": E.rmse_cm(m0, dl_test)}
    print(f"SSH + SST d'origine : val {out['avant']['val']:.2f} test {out['avant']['test']:.2f} cm | {out['n']}", flush=True)
    for jeu in ["A", "B"]:
        for g in GRAINES:
            if (jeu, g) in faits:
                continue
            r, poids = entrainer(train[jeu], dl_val, dl_test, g)
            out["runs"].append({"modele": "ssh_sst", "jeu": jeu, "graine": g, **r})
            if g == 0:
                torch.save(poids, f"{SORTIE}/poids_ssh_sst_{jeu}.pt")
            print(f"{jeu} graine {g} | meilleure val {r['meilleure_val']:.2f} cm au pas {r['pas_meilleur']:5d}, "
                  f"arrêt au pas {r['pas_arret']:5d}, test {r['test']:.2f} cm ({time.time() - t0:.0f} s)", flush=True)
            json.dump(out, open(chemin, "w"), indent=1)
    print("FINI", flush=True)
