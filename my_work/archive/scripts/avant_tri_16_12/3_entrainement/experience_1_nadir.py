"""Expérience 1 : référence à 1 nadir. Le réseau ne reçoit que la trace nadir du passage, avec ou sans SST, et doit
prédire la SSH KaRIn de la fauchée.

Utilisation, depuis la racine du dépôt :
    python -u my_work/scripts/3_entrainement/experience_1_nadir.py <région> [--sst] [--patchs aleatoire|single] [--graine 0] [--verif]
Exemples :
    ... experience_1_nadir.py gulf_stream                 SSH seule
    ... experience_1_nadir.py acores --sst --graine 1     SSH + SST MUR sur 30 jours

Entraînement sur les patchs tirés au hasard dans la région (aleatoire, défaut) ou sur le seul patch d'évaluation (single) ; validation et test toujours
sur le patch d'évaluation. --verif : évalue NeurOST d'origine et s'arrête avant l'entraînement.

Sorties : my_work/runs/experience_1_nadir/<région>_<ssh|ssh_sst>_<aleatoire|single>_g<graine>.json (courbes, scores) et .pt (poids)
"""
import argparse
import json
import time

import torch

import outils_entrainement as O


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("region", choices=O.REGIONS)
    p.add_argument("--sst", action="store_true", help="ajoute la SST MUR (30 jours) en entrée")
    p.add_argument("--patchs", choices=["aleatoire", "single"], default="aleatoire", help="patchs d'entraînement (défaut : aleatoire)")
    p.add_argument("--graine", type=int, default=0)
    p.add_argument("--verif", action="store_true", help="s'arrêter avant l'entraînement")
    p.add_argument("--refaire", action="store_true", help="remplacer un résultat existant")
    a = p.parse_args()

    nom, sst = ("ssh_sst", "mur") if a.sst else ("ssh", None)
    sortie = O.RUNS / "experience_1_nadir" / f"{a.region}_{nom}_{a.patchs}_g{a.graine}"
    if not a.verif and not a.refaire and sortie.with_suffix(".json").exists():
        p.error(f"{sortie}.json existe déjà (ajouter --refaire pour le remplacer)")

    train = O.exemples(a.region, a.patchs, "train", sst)
    val, test = (O.chargeur(O.exemples(a.region, "single", jeu, sst)) for jeu in ("val", "test"))
    n = {"train": len(train), "val": len(val.dataset), "test": len(test.dataset)}
    m = O.modele(nom)
    avant = {"val": O.rmse_cm(m, val), "test": O.rmse_cm(m, test)}
    del m
    print(f"{a.region}, 1 nadir, {nom}, {a.patchs} patch | {n}\n"
          f"avant entraînement : val {avant['val']:.3f}, test {avant['test']:.3f} cm", flush=True)
    if a.verif:
        return

    t0 = time.time()
    r, poids = O.entrainer(nom, train, val, test, a.graine)
    sortie.parent.mkdir(parents=True, exist_ok=True)
    torch.save(poids, sortie.with_suffix(".pt"))
    with open(sortie.with_suffix(".json"), "w") as f:
        json.dump(dict(region=a.region, modele=nom, patchs=a.patchs, graine=a.graine, n=n, avant=avant,
                       secondes=time.time() - t0, **r), f, indent=1)
    print(f"FINI : test {avant['test']:.3f} -> {r['test']:.3f} cm (meilleur pas {r['pas_meilleur']}) -> {sortie}.json")


if __name__ == "__main__":
    main()
