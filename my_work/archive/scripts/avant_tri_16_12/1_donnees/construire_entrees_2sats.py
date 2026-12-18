"""Entrées « 2 nadirs x 30 jours » de l'expérience 2 (--cible ssh) : pour chaque exemple, la SSH le long des traces de SWOT
nadir et de Sentinel-6 LR pendant les 30 jours centrés sur le passage, mise en grille sur le patch de l'exemple.

C'est exactement ce que NeurOST reçoit pour faire la carte de référence : même code (NeurOST_dataset, get_ssh_h5) et mêmes
satellites retirés que lancer_reference_*.sh. La SST n'est pas ici : elle vient de precalculer_sst.py.

Utilisation, depuis la racine du dépôt :
    python -u my_work/scripts/1_donnees/construire_entrees_2sats.py <gulf_stream|acores> [--patchs aleatoire|single] [--verif] [--refaire]
--patchs : se limiter aux patchs d'entraînement (aleatoire) ou au patch d'évaluation (single) ; par défaut, les deux.
--verif : calcule 3 exemples par période sans rien écrire, et les compare au fichier existant s'il y en a un.

Sorties (noms dans outils_entrainement.REGIONS) :
  my_work/donnees/entrees_2sats_<nom>.npy         (n, 30, 128, 128) en mètres, 0 = pas de mesure, une ligne par ligne du .csv
                                                  des exemples (lignes inutiles à 0)
  my_work/donnees/entrees_2sats_<nom>_faites.npy  (n,) booléen : ligne calculée ou non
"""
import argparse
import datetime
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1] / "3_entrainement"))
import outils_entrainement as O
from src.dataloaders import NeurOST_dataset
from src.interp_utils import get_ssh_h5

os.chdir(O.RACINE)                                 # NeurOST utilise des chemins relatifs à la racine du dépôt
RETIRES = ["al", "alg", "c2n", "h2b", "j3n", "s3a", "s3b", "s6a-hr"]
PERIODES = ["20230727:20231107", "20231129:20231219", "20240313:20240625", "20240717:20240806", "20241030:20250211",
            "20250305:20250325", "20250618:20250628",                       # entraînement et validation
            "20240110:20240220", "20240828:20241008", "20250416:20250527"]   # test
JEUX = {"aleatoire": ["train"], "single": ["train", "val", "test"]}


def grilles(region, patchs):
    """Grilles lon/lat (n_patchs, 128, 128, 2) des patchs d'une région."""
    if (region, patchs) == ("gulf_stream", "single"):
        return np.load("input_data/coord_grids_gulfstream.npy")[23:24]
    return np.load(O.DONNEES / f"coord_grids_{O.REGIONS[region][patchs]['exemples']}.npy")


def calculer(region, patchs, verif, refaire):
    r = O.REGIONS[region][patchs]
    complet = pd.read_csv(O.DONNEES / f"exemples_{r['exemples']}.csv")
    dates = pd.to_datetime(complet.t_debut, format="mixed").dt.date
    patch = complet.feuille.values if "feuille" in complet else np.zeros(len(complet), int)
    lignes = np.unique(np.concatenate([O.lignes_completes(O.exemples(region, patchs, j), region, patchs) for j in JEUX[patchs]]))

    chemin = f"{O.DONNEES}/entrees_2sats_{r['nom']}"
    existe = os.path.exists(f"{chemin}.npy")
    if verif:
        X = np.load(f"{chemin}.npy", mmap_mode="r") if existe else None
    elif existe and not refaire:
        sys.exit(f"{chemin}.npy existe déjà (ajouter --refaire pour le remplacer)")
    else:
        X = np.lib.format.open_memmap(f"{chemin}.npy", mode="w+", dtype=np.float32, shape=(len(complet), 30, 128, 128))
    faites = np.zeros(len(complet), bool)
    G, t0 = grilles(region, patchs), time.time()
    for periode in PERIODES:
        debut, fin = (datetime.datetime.strptime(d, "%Y%m%d").date() for d in periode.split(":"))
        ici = [l for l in lignes if debut <= dates[l] <= fin][:3 if verif else None]
        if not ici:
            continue
        nd = NeurOST_dataset(sst_zarr="input_data/mur_coarse_zarrs", start_date=debut, end_date=fin, N_t=30, mean_ssh=O.MOY_SSH,
                             std_ssh=O.STD_SSH, mean_sst=293.307, std_sst=8.726, coord_grids=G, leave_out_altimeters=True,
                             withhold_sat=RETIRES)
        with h5py.File(nd.sla_hdf5_path, "r") as h5:
            for l in ici:
                t = (dates[l] - debut).days + 15           # indice du jour dans NeurOST_dataset
                ssh, _ = get_ssh_h5(r=int(patch[l]), t=t + nd.sla_t_offset, coord_grid=G, transformer_ll2xyz=nd.transformer_ll2xyz,
                                    time_bins=nd.time_bins, lon_bins=nd.lon_bins, lat_bins=nd.lat_bins, n_t=30, n=128,
                                    leave_out_altimeters=True, withhold_sat=RETIRES, filtered=False, h5f=h5)
                if verif:
                    print(f"{r['nom']} ligne {l} : {int((ssh != 0).sum())} cases mesurées, jours avec mesures "
                          f"{int((ssh != 0).any((1, 2)).sum())} / 30"
                          + (f", identique au fichier : {np.array_equal(np.float32(ssh), X[l])}" if existe else ""), flush=True)
                else:
                    X[l] = ssh
                faites[l] = True
        print(f"{r['nom']} {periode} : {len(ici)} exemples ({time.time() - t0:.0f} s)", flush=True)
    if not verif:
        X.flush()
        np.save(f"{chemin}_faites.npy", faites)
        print(f"{r['nom']} : {faites.sum()} / {len(lignes)} exemples calculés", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("region", choices=O.REGIONS)
    p.add_argument("--patchs", choices=JEUX, help="se limiter à ces patchs (défaut : les deux)")
    p.add_argument("--verif", action="store_true", help="3 exemples par période, sans rien écrire")
    p.add_argument("--refaire", action="store_true", help="remplacer un fichier existant")
    a = p.parse_args()
    for patchs in [a.patchs] if a.patchs else JEUX:
        calculer(a.region, patchs, a.verif, a.refaire)
