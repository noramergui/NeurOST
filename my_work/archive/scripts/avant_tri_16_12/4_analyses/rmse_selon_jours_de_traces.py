"""Bilan de la partie 1 : comment l'erreur de NeurOST (sans fine-tuning) baisse quand on lui donne plus de traces nadir.

Sur les passages de test du patch d'évaluation (Gulf Stream), NeurOST d'origine reçoit les traces de SWOT nadir et de
Sentinel-6 (entrées de construire_entrees_2sats.py) des jours J−k à J+k autour du passage (J = jour 15), et rien les autres
jours ; k = 0 (traces du jour seulement) à 15 (les 30 jours). Deux modèles : SSH seule et SSH + SST (30 jours de SST MUR).
Points de comparaison, sur les mêmes passages :
  - la trace du passage seule (entrée de la partie 1), avant et après fine-tuning (experience_1_nadir.py, 3 graines) ;
  - « prédire 0 » : la variabilité de la SSH sous la fauchée.
RMSE aux points KaRIn du jour 15, comme pour les tableaux.

Utilisation, depuis la racine du dépôt :  python my_work/scripts/4_analyses/rmse_selon_jours_de_traces.py
Sortie : my_work/donnees/analyses/rmse/rmse_selon_jours_de_traces.json (lu par 5_figures/figure_bilan_partie1.py)
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "3_entrainement"))
import outils_entrainement as O

K = [0, 1, 2, 3, 5, 7, 10, 15]
SORTIE = O.DONNEES / "analyses/rmse/rmse_selon_jours_de_traces.json"


def rmse(model, xs, ys):
    """RMSE globale (cm) aux points KaRIn du jour 15 ; model None = prédire 0 (SSH nulle)."""
    se = n = 0.
    with torch.no_grad():
        for x, y in zip(xs, ys):
            c = y[O.J][y[O.J, :, 2] != 0].to(O.device)
            if model is None:
                v = torch.full_like(c[:, 2], -O.MOY_SSH / O.STD_SSH)          # SSH = 0 m en unités normalisées
            else:
                v = O.interpolate_values(model(x[None].to(O.device))[:, O.J], c[None, :, :2])[0]
            se += float(((v - c[:, 2]) ** 2).sum()); n += len(c)
    return 100 * O.STD_SSH * np.sqrt(se / n)


def main():
    deux = O.DeuxNadirs("gulf_stream", "single", "test")              # 2 nadirs x 30 jours + SST
    un = O.exemples("gulf_stream", "single", "test", sst="mur")       # trace du passage seule + SST
    assert list(deux.ds.meta.fichier) == list(un.meta.fichier)
    X2, Y = zip(*[deux[i] for i in range(len(deux))])
    X1 = [un[i][0] for i in range(len(un))]
    jours = torch.arange(30)
    res = {"n_passages": len(Y), "k": K, "prédire 0": rmse(None, X1, Y), "NeurOST": {}, "1 trace": {}}
    for nom in ("ssh", "ssh_sst"):
        canaux = slice(None) if nom == "ssh_sst" else slice(0, 1)
        m = O.modele(nom)
        res["NeurOST"][nom] = []
        for k in K:
            garde = ((jours - O.J).abs() <= k).float()[:, None, None]
            xs = []
            for x in X2:
                x = x.clone(); x[:, 0] *= garde; xs.append(x[:, canaux])
            res["NeurOST"][nom].append(rmse(m, xs, Y))
            print(nom, f"±{k} j : {res['NeurOST'][nom][-1]:.2f} cm", flush=True)
        res["1 trace"][nom] = {"avant": rmse(m, [x[:, canaux] for x in X1], Y),
                               "fine-tuning": [rmse(O.modele(nom, O.RUNS / f"experience_1_nadir/gulf_stream_{nom}_aleatoire_g{g}.pt"),
                                                    [x[:, canaux] for x in X1], Y) for g in range(3)]}
        print(nom, "1 trace :", res["1 trace"][nom], flush=True)
    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(SORTIE, "w"), indent=1, ensure_ascii=False)
    print("écrit", SORTIE)


if __name__ == "__main__":
    main()
