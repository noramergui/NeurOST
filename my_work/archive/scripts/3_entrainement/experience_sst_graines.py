"""Expérience SST 30 jours : refait les graines 1 et 2 (single patch A, multi patch B) en SAUVEGARDANT leurs poids,
pour évaluer la variabilité entre graines sur d'autres patchs (le Kuroshio). La graine 0 existe déjà
(runs/experience_sst/poids_ssh_sst_{A,B}.pt).
Même protocole et même code que experience_sst.py (phase final, SST sur 30 jours) : données, modèle, entraînement.
Sorties : my_work/runs/experience_sst/poids_ssh_sst_{A,B}_g{1,2}.pt et graines.json
Lancer depuis la racine du projet :  python -u my_work/scripts/3_entrainement/experience_sst_graines.py > my_work/runs/logs/log_experience_sst_graines.txt
"""
import json
import os
import sys
import time

import torch

sys.path += ["/home/nora/projects/NeurOST", *["/home/nora/projects/NeurOST/my_work/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
import experience_sst as E          # SST_JOURS = "tous" (pas de 2e argument), SORTIE = runs/experience_sst

chemin = f"{E.SORTIE}/graines.json"
out = json.load(open(chemin)) if os.path.exists(chemin) else {"runs": []}
faits = {(r["jeu"], r["graine"]) for r in out["runs"]}
train, dl_val, dl_test = E.donnees(True)
t0 = time.time()
for jeu in ["A", "B"]:
    for g in [1, 2]:
        if (jeu, g) in faits:
            continue
        r, poids = E.entrainer("ssh_sst", train[jeu], dl_val, dl_test, g)
        torch.save(poids, f"{E.SORTIE}/poids_ssh_sst_{jeu}_g{g}.pt")
        out["runs"].append({"modele": "ssh_sst", "jeu": jeu, "graine": g, **r})
        json.dump(out, open(chemin, "w"), indent=1)
        print(f"{jeu} graine {g} | meilleure val {r['meilleure_val']:.2f} cm au pas {r['pas_meilleur']}, test {r['test']:.2f} cm "
              f"({time.time() - t0:.0f} s)", flush=True)
print("FINI", flush=True)
