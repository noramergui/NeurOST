"""Trace les courbes de loss d'entraînement et de RMSE de validation d'un ou plusieurs entraînements.

Formats lus (reconnus automatiquement) :
  - log texte des scripts (entrainer_toutes_feuilles.py, entrainer_sst.py) :
        pas   250 (époque 0.10)  loss train 0.398  RMSE val 6.09 cm  (39 s)
  - log texte du notebook 03 (sortie de la cellule d'entraînement copiée dans un .txt) :
        époque  1  loss train 1.701  RMSE val 12.25 cm
    dans les deux cas, la ligne « RMSE val avant fine-tuning : 13.24 cm » donne le point de départ (pas 0) ;
  - historique .json des scripts (runs_*_historique.json) : liste de {"pas", "epoque", "loss_train", "rmse_val"} ;
  - .json de tester_hyperparametres.py : une courbe par réglage, moyenne des graines (bande = min-max).

Exemples, depuis la racine du projet :
  python my_work/scripts/3_entrainement/tracer_courbes.py my_work/runs/archive/sst_44_feuilles/log_entrainement_sst_tous.txt
  python my_work/scripts/3_entrainement/tracer_courbes.py my_work/runs/archive/sst_44_feuilles/log_entrainement_sst_*.txt -o my_work/figures/sst.png
  python my_work/scripts/3_entrainement/tracer_courbes.py my_work/runs/archive/feuille23_notebook03/run*.txt --noms "sans dropout" "avec dropout"
  python my_work/scripts/3_entrainement/tracer_courbes.py my_work/runs/archive/etude_hyperparametres_feuille23/hyperparametres.json --groupe lr
Options :
  -o FICHIER   image de sortie (défaut : my_work/runs/courbes.png)
  --noms ...   noms des courbes, dans l'ordre des fichiers (défaut : le nom du fichier)
  --x pas|epoque   axe horizontal (défaut : pas si tous les fichiers en ont, sinon epoque)
  --groupe G   pour le .json de tester_hyperparametres.py : seulement ce groupe (lr, batch, dropout, ...)
  --montrer    ouvre aussi la figure dans une fenêtre
"""
import argparse
import json
import os
import re

import matplotlib
import numpy as np

# Expressions régulières : chaque (...) capture un nombre de la ligne.
RE_PAS = re.compile(r"pas\s+(\d+)\s+\(époque\s+([\d.]+)\)\s+loss train\s+([\d.]+)\s+RMSE val\s+([\d.]+)")
RE_EPOQUE = re.compile(r"époque\s+(\d+)\s+loss train\s+([\d.]+)\s+RMSE val\s+([\d.]+)")
RE_AVANT = re.compile(r"RMSE val avant fine-tuning\s*:\s*([\d.]+)")


def lire_texte(chemin):
    """Log texte -> dict de listes : pas, epoque, loss (None si absent), rmse. Le point de départ a pas = 0."""
    txt = open(chemin, encoding="utf-8").read()
    c = {"pas": [], "epoque": [], "loss": [], "rmse": []}
    avant = RE_AVANT.search(txt)
    lignes_pas = RE_PAS.findall(txt)
    if lignes_pas:                                   # format des scripts : pas + époque fractionnaire
        for p, e, l, r in lignes_pas:
            c["pas"].append(int(p)); c["epoque"].append(float(e)); c["loss"].append(float(l)); c["rmse"].append(float(r))
    else:                                            # format du notebook : une ligne par époque, pas de « pas »
        for e, l, r in RE_EPOQUE.findall(txt):
            c["epoque"].append(float(e)); c["loss"].append(float(l)); c["rmse"].append(float(r))
        c["pas"] = None
    if not c["rmse"]:
        raise ValueError(f"{chemin} : aucune ligne « loss train ... RMSE val ... » trouvée")
    if avant:                                        # le modèle avant fine-tuning : RMSE seulement, pas de loss
        if c["pas"] is not None:
            c["pas"].insert(0, 0)
        c["epoque"].insert(0, 0.0); c["loss"].insert(0, None); c["rmse"].insert(0, float(avant[1]))
    return [(None, c)]


def lire_json(chemin, groupe=None):
    """.json -> liste de (nom ou None, courbes). Historique des scripts, ou résultats de tester_hyperparametres.py."""
    d = json.load(open(chemin))
    # Historique des scripts : [{"pas", "epoque", "loss_train", "rmse_val"}, ...]
    if isinstance(d, list) and d and "pas" in d[0]:
        return [(None, {"pas": [h["pas"] for h in d], "epoque": [h.get("epoque", np.nan) for h in d],
                        "loss": [h.get("loss_train") for h in d], "rmse": [h["rmse_val"] for h in d]})]
    # tester_hyperparametres.py : [{"groupe", "nom", "graine", "loss_train": [...], "rmse_val": [...]}, ...]
    if isinstance(d, list) and d and "nom" in d[0]:
        sortie = []
        for nom in dict.fromkeys(r["nom"] for r in d if groupe is None or r["groupe"] == groupe):
            rs = [r for r in d if r["nom"] == nom]
            v = np.array([r["rmse_val"] for r in rs])                    # (graines, époques + 1), époque 0 = avant
            l = np.array([r["loss_train"] for r in rs])                  # (graines, époques)
            ep = list(range(v.shape[1]))
            sortie.append((nom, {"pas": None, "epoque": ep, "loss": [None] + list(l.mean(0)),
                                 "rmse": list(v.mean(0)), "rmse_min": list(v.min(0)), "rmse_max": list(v.max(0))}))
        return sortie
    raise ValueError(f"{chemin} : format .json non reconnu")


def main():
    ap = argparse.ArgumentParser(description="Courbes de loss et de RMSE d'un ou plusieurs entraînements.")
    ap.add_argument("fichiers", nargs="+")
    ap.add_argument("-o", "--sortie", default="/home/nora/projects/NeurOST/my_work/runs/courbes.png")
    ap.add_argument("--noms", nargs="+")
    ap.add_argument("--x", choices=["pas", "epoque"])
    ap.add_argument("--groupe")
    ap.add_argument("--montrer", action="store_true")
    a = ap.parse_args()
    if not a.montrer:
        matplotlib.use("Agg")                        # pas de fenêtre : on écrit seulement l'image
    import matplotlib.pyplot as plt

    # Lecture : une ou plusieurs courbes par fichier.
    courbes = []
    for i, f in enumerate(a.fichiers):
        lu = lire_json(f, a.groupe) if f.endswith(".json") else lire_texte(f)
        base = a.noms[i] if a.noms and i < len(a.noms) else os.path.splitext(os.path.basename(f))[0]
        for nom, c in lu:
            courbes.append((nom if nom and len(a.fichiers) == 1 else f"{base} · {nom}" if nom else base, c))

    # Axe horizontal : les pas si tout le monde en a, sinon les époques.
    x = a.x or ("pas" if all(c["pas"] is not None for _, c in courbes) else "epoque")
    if x == "pas" and any(c["pas"] is None for _, c in courbes):
        raise SystemExit("--x pas impossible : un des logs n'a que des époques (notebook). Utilise --x epoque.")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    for k, (nom, c) in enumerate(courbes):
        col = f"C{k}"
        xs = np.array(c[x], dtype=float)
        # Loss d'entraînement : sans le point de départ (il n'y a pas de loss avant d'avoir entraîné).
        ok = np.array([v is not None for v in c["loss"]])
        a1.plot(xs[ok], np.array(c["loss"], dtype=object)[ok].astype(float), "-", color=col, lw=1.8, label=nom)
        # RMSE de validation, avec la bande min-max des graines s'il y en a une.
        r = np.array(c["rmse"], dtype=float)
        a2.plot(xs, r, "-", color=col, lw=1.8, label=nom)
        if "rmse_min" in c:
            a2.fill_between(xs, c["rmse_min"], c["rmse_max"], color=col, alpha=0.18, lw=0)
        # Le meilleur point (celui qu'on garde avec l'arrêt précoce), entouré.
        b = int(np.nanargmin(r))
        a2.plot(xs[b], r[b], "o", ms=9, mfc="none", mec=col, mew=2)
        print(f"{nom:45s} départ {r[0]:.2f} cm | meilleure {r[b]:.2f} cm à {x} {xs[b]:g} | fin {r[-1]:.2f} cm")

    etiquette = "pas d'apprentissage" if x == "pas" else "époque"
    a1.set(title="Loss d'entraînement (SSH normalisée²)", xlabel=etiquette)
    a2.set(title="RMSE de validation (cm) · ○ = meilleur point", xlabel=etiquette)
    for ax in (a1, a2):
        ax.grid(alpha=0.3)
    a2.legend(fontsize=9)
    os.makedirs(os.path.dirname(os.path.abspath(a.sortie)), exist_ok=True)
    fig.savefig(a.sortie, dpi=150)
    print("écrit", a.sortie)
    if a.montrer:
        plt.show()


if __name__ == "__main__":
    main()
