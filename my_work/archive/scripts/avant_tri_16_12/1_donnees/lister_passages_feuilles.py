"""Liste les passages SWOT qui traversent une zone, définie par un ensemble de patchs NeurOST.

La zone est le rectangle lon/lat qui entoure tous les patchs, avec 0,1° de marge. Un passage est gardé s'il y a au
moins un point KaRIn valide. Tous les fichiers sont ouverts une fois : compter une vingtaine de minutes pour 2 ans
de SWOT (environ 19 000 fichiers) avec 16 processus.

Utilisation :
    python lister_passages_feuilles.py <dossier_swot> <patchs.npy> <sortie.csv> [--processus 16]

Entrées :
  dossier_swot  dossier des fichiers SWOT_L3_LR_SSH_Expert_*.nc (sous-dossiers compris)
  patchs.npy    grilles des patchs, (n_patchs, 128, 128, 2) = (lon, lat) : creer_patchs.py ou input_data/coord_grids*.npy

Sortie : un .csv, une ligne par passage, trié par date : fichier, cycle, passe, t_debut, t_fin (premier et dernier
instant KaRIn dans la zone), n_nadir, n_karin (points valides dans la zone). Étape suivante : construire_dataset.py.
"""
import argparse
import re
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

MOTIF_FICHIERS = "SWOT_L3_LR_SSH_Expert_*.nc"
MARGE = 0.1                                        # degrés


def ramener(lon, lon_debut):
    """Longitudes ramenées entre lon_debut et lon_debut + 360."""
    return (lon - lon_debut) % 360 + lon_debut


def boite_des_patchs(grilles):
    """(lon_min, lon_max, lat_min, lat_max, lon_debut) ; les longitudes sont comptées à partir de lon_debut."""
    lon, lat = grilles[..., 0], grilles[..., 1]
    # De -180 à 180 d'habitude ; de 0 à 360 si la zone est à cheval sur 180° (elle y est alors bien moins large).
    lon_debut = 0 if np.ptp(ramener(lon, 0)) < np.ptp(lon) - 1 else -180
    if lon_debut == 0:
        lon = ramener(lon, 0)
    return lon.min() - MARGE, lon.max() + MARGE, lat.min() - MARGE, lat.max() + MARGE, lon_debut


def infos_passage(fichier, boite):
    """Description du passage dans la boîte (dict), ou None s'il n'y a pas de KaRIn valide."""
    lon_min, lon_max, lat_min, lat_max, lon_debut = boite
    with xr.open_dataset(fichier) as ds:
        lon, lat = ramener(ds["longitude"].values, lon_debut), ds["latitude"].values
        dans_boite = (lon > lon_min) & (lon < lon_max) & (lat > lat_min) & (lat < lat_max)
        if not dans_boite.any():                   # tri rapide, avant de lire la SSH
            return None
        # Même SSH que construire_dataset.py (« Wavelenght » : nom du produit).
        ssh = (ds["ssha_unfiltered"].values
               - ds["LongWavelenghtError_cnst_swot_karin"].values
               - ds["LongWavelenghtError_lin_swot_karin"].values)
        # Le produit range le nadir dans la grille KaRIn, aux positions (i_num_line, i_num_pixel).
        est_nadir = np.zeros(ssh.shape, dtype=bool)
        est_nadir[ds["i_num_line"].values, ds["i_num_pixel"].values] = True
        temps = ds["time"].values                  # un instant par ligne
    valide = dans_boite & np.isfinite(ssh)
    karin = valide & ~est_nadir
    if not karin.any():
        return None
    instants = temps[karin.any(axis=1)]
    # Le nom du fichier contient « _cycle_passe_date », par exemple _010_451_20240210T...
    cycle, passe = map(int, re.search(r"_(\d{3})_(\d{3})_\d{8}T", Path(fichier).name).groups())
    return {"fichier": fichier, "cycle": cycle, "passe": passe, "t_debut": instants.min(), "t_fin": instants.max(),
            "n_nadir": int((valide & est_nadir).sum()), "n_karin": int(karin.sum())}


def traiter(fichier, boite):
    """Un fichier -> (fichier, infos, erreur) : un fichier illisible n'arrête pas tout le calcul."""
    try:
        return fichier, infos_passage(fichier, boite), None
    except Exception as e:
        return fichier, None, f"{type(e).__name__} : {e}"


def lire_arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dossier_swot", help="dossier des fichiers SWOT L3 Expert")
    p.add_argument("patchs", help="grilles des patchs (.npy)")
    p.add_argument("sortie", help="liste des passages (.csv)")
    p.add_argument("--processus", type=int, default=16, help="nombre de processus en parallèle (défaut : 16)")
    return p.parse_args()


def main():
    args = lire_arguments()
    fichiers = [str(f.absolute()) for f in sorted(Path(args.dossier_swot).rglob(MOTIF_FICHIERS), key=lambda f: f.name)]
    if not fichiers:
        sys.exit(f"Aucun fichier {MOTIF_FICHIERS} dans {args.dossier_swot}")
    boite = boite_des_patchs(np.load(args.patchs))
    print(f"{len(fichiers)} fichiers ; zone : lon {boite[0]:.2f} à {boite[1]:.2f}, lat {boite[2]:.2f} à {boite[3]:.2f}",
          flush=True)

    passages, n_erreurs = [], 0
    with Pool(args.processus) as pool:
        for k, (fichier, infos, erreur) in enumerate(pool.imap(partial(traiter, boite=boite), fichiers, chunksize=20), 1):
            if erreur:
                n_erreurs += 1
                print("ERREUR", fichier, erreur[:200], flush=True)
            elif infos:
                passages.append(infos)
            if k % 1000 == 0:
                print(f"{k} / {len(fichiers)} fichiers -> {len(passages)} passages", flush=True)
    if not passages:
        sys.exit(f"Aucun passage dans la zone ({n_erreurs} fichiers en erreur).")

    Path(args.sortie).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(passages).sort_values("t_debut").to_csv(args.sortie, index=False)
    print(f"FINI : {len(passages)} passages, {n_erreurs} fichiers en erreur -> {args.sortie}")


if __name__ == "__main__":
    main()
