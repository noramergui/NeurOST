"""Expérience 2 : référence à 2 nadirs + SST. On part de la carte NeurOST faite avec SWOT nadir, Sentinel-6 et la SST sur
30 jours, et on cherche à la rapprocher de KaRIn sous la fauchée. Deux façons, au choix (--cible) :

  ssh        fine-tuning direct : le réseau reçoit les mêmes entrées que la référence (2 nadirs x 30 jours + SST) et prédit
             la SSH KaRIn. Données : construire_entrees_2sats.py <région>.
  anomalies  le réseau reçoit l'anomalie nadir - référence au jour du passage et prédit l'anomalie KaRIn - référence ;
             résultat final = référence + sortie. Données : cartes de référence (scripts/2_reference/).

Utilisation, depuis la racine du dépôt :
    python -u my_work/scripts/3_entrainement/experience_2_nadirs.py <région> --cible <ssh|anomalies> [--patchs aleatoire|single] [--graine 0] [--verif]
Exemples :
    ... experience_2_nadirs.py gulf_stream --cible ssh                   2 nadirs x 30 jours + SST MUR
    ... experience_2_nadirs.py gulf_stream --cible ssh --sst aucune      2 nadirs x 30 jours, sans SST
    ... experience_2_nadirs.py acores --cible anomalies --graine 1
    ... experience_2_nadirs.py gulf_stream --cible anomalies --sst mur      anomalies, avec la SST en plus (mur ou l3s)

Entraînement sur les patchs tirés au hasard dans la région (aleatoire, défaut) ou sur le seul patch d'évaluation (single) ; validation et test toujours
sur le patch d'évaluation. --verif : contrôles seulement, sans entraîner.

Sorties : <nom>_g<graine>.json (courbes, scores) et poids_<nom>_g<graine>.pt, dans my_work/runs/<dossier> (voir SORTIES),
ou <dossier>_single pour un entraînement en single patch.
"""
import argparse
import json
import time

import numpy as np
import torch
from torch.utils.data import Subset

import outils_entrainement as O

# (région, cible, SST ajoutée aux anomalies) -> (dossier de runs/, nom) ; les scripts d'analyse lisent ces fichiers.
SORTIES = {("gulf_stream", "ssh", "mur"): ("experience_2sats", "2sats"),
           ("acores", "ssh", "mur"): ("experience_2sats_azores", "2sats_azo"),
           ("gulf_stream", "ssh", None): ("experience_2sats_sans_sst", "2sats_sans_sst"),
           ("acores", "ssh", None): ("experience_2sats_azores_sans_sst", "2sats_azo_sans_sst"),
           ("gulf_stream", "anomalies", None): ("experience_anomalies", "anomalies"),
           ("acores", "anomalies", None): ("experience_anomalies_azores", "anomalies_azo"),
           ("gulf_stream", "anomalies", "mur"): ("experience_anomalies_sst", "anomalies_sst"),
           ("gulf_stream", "anomalies", "l3s"): ("experience_anomalies_sst_l3s", "anomalies_sst_l3s"),
           ("acores", "anomalies", "mur"): ("experience_anomalies_azores_sst", "anomalies_azo_sst")}


def rmse_reference(dl, echelle):
    """RMSE (cm) de la référence seule : celle d'un réseau qui prédirait une anomalie nulle."""
    se = n = 0
    for _, y in dl:
        c = y[:, O.J, :, 2]
        se, n = se + float((c ** 2).sum()), n + float((c != 0).sum())
    return 100 * echelle * np.sqrt(se / n)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("region", choices=O.REGIONS)
    p.add_argument("--cible", choices=["ssh", "anomalies"], required=True)
    p.add_argument("--sst", choices=["mur", "l3s", "aucune"],
                   help="SST en entrée. --cible ssh : mur (défaut) ou aucune (modèle NeurOST SSH seule) ; "
                        "--cible anomalies : aucune (défaut), mur ou l3s (l3s : Gulf Stream seulement)")
    p.add_argument("--patchs", choices=["aleatoire", "single"], default="aleatoire", help="patchs d'entraînement (défaut : aleatoire)")
    p.add_argument("--graine", type=int, default=0)
    p.add_argument("--verif", action="store_true", help="s'arrêter avant l'entraînement")
    p.add_argument("--refaire", action="store_true", help="remplacer un résultat existant")
    a = p.parse_args()
    if a.cible == "ssh" and a.sst == "l3s":
        p.error("--cible ssh : --sst mur ou aucune")
    a.sst = (a.sst or "mur") if a.cible == "ssh" else a.sst
    a.sst = None if a.sst == "aucune" else a.sst
    if (a.region, a.cible, a.sst) not in SORTIES:
        p.error(f"pas de SST {a.sst} pour la région {a.region}")
    dossier, nom = SORTIES[a.region, a.cible, a.sst]
    dossier, nom = O.RUNS / (dossier + ("" if a.patchs == "aleatoire" else f"_{a.patchs}")), f"{nom}_g{a.graine}"
    if not a.verif and not a.refaire and (dossier / f"{nom}.json").exists():
        p.error(f"{dossier / nom}.json existe déjà (ajouter --refaire pour le remplacer)")

    res = {"graine": a.graine, "patchs": a.patchs}
    if a.cible == "ssh":
        modele, echelle = ("ssh_sst" if a.sst else "ssh"), O.STD_SSH
        train, val, test = (O.DeuxNadirs(a.region, patchs, jeu, sst=a.sst is not None) for patchs, jeu in ((a.patchs, "train"), ("single", "val"), ("single", "test")))
        assert val.disponible.all() and test.disponible.all(), "entrées 2 nadirs manquantes en validation ou en test"
        train = Subset(train, np.flatnonzero(train.disponible))
    else:
        modele = "ssh_sst" if a.sst else "ssh"
        train, val, test, echelle = O.jeux_anomalies(a.region, a.sst, a.patchs)
        res["s_res_m"] = echelle
    print(f"{a.region}, 2 nadirs, {a.patchs} patch, cible {a.cible}{f' + SST {a.sst}' if a.sst else ', sans SST'} | {len(train)} train, {len(val)} val, "
          f"{len(test)} test | échelle {100 * echelle:.2f} cm", flush=True)
    val, test = O.chargeur(val), O.chargeur(test)
    if a.cible == "anomalies":
        res["reference_seule"] = {"val": rmse_reference(val, echelle), "test": rmse_reference(test, echelle)}
        print("référence seule :", res["reference_seule"], flush=True)
    m = O.modele(modele)
    res["avant"] = {"val": O.rmse_cm(m, val, echelle), "test": O.rmse_cm(m, test, echelle)}
    del m
    print("NeurOST d'origine sur ces entrées, avant entraînement :", res["avant"], flush=True)
    if a.verif:
        return

    t0 = time.time()
    r, poids = O.entrainer(modele, train, val, test, a.graine, echelle)
    dossier.mkdir(parents=True, exist_ok=True)
    torch.save(poids, dossier / f"poids_{nom}.pt")
    with open(dossier / f"{nom}.json", "w") as f:
        json.dump(dict(**res, secondes=time.time() - t0, **r), f, indent=1)
    print(f"FINI : test {r['test']:.3f} cm (meilleur pas {r['pas_meilleur']}) -> {dossier / nom}.json")


if __name__ == "__main__":
    main()
