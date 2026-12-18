"""Construit les paires d'entraînement (trace nadir -> fauchée KaRIn) de SWOT, pour n'importe quelle zone.

Un exemple = un passage SWOT sur un patch NeurOST (carré de 960 km, 128 x 128 cases de 7,5 km) :
  entrée : SSH nadir, moyennée par case (0 = pas de mesure) ;
  cible  : SSH KaRIn, moyennée par case, sous forme de liste de points (x, y, SSH).
Un exemple est gardé dès qu'il a au moins 1 case nadir et 1 case KaRIn.

Utilisation :
    python construire_dataset.py <patchs.npy> <passages.csv> <sortie> [--chevauchement] [--processus 16]

Entrées (la zone est entièrement définie par ces deux fichiers) :
  patchs.npy    grilles des patchs, (n_patchs, 128, 128, 2), dernier axe = (lon, lat) en degrés, ligne 0 au nord.
                Même format que input_data/coord_grids*.npy ; creer_patchs.py en fabrique aux centres choisis.
  passages.csv  passages SWOT à lire, une ligne par fichier, colonnes : fichier (chemin du .nc SWOT L3 LR SSH
                Expert), cycle, passe, t_debut. Fait par lister_passages_feuilles.py.

Sorties :
  <sortie>.npz  entrees (n, 128, 128) et cibles (n, P, 3), en mètres ; cibles complétées par des zéros
  <sortie>.csv  une ligne par exemple : fichier, cycle, passe, t_debut, feuille (indice du patch), n_nadir,
                n_cible (nombres de cases), jeu (train / val / test / trou, selon la date)

Patchs qui se recouvrent : par défaut, chaque mesure n'est donnée qu'au patch dont elle est le plus près du centre,
donc deux exemples ne partagent jamais de mesure. Avec --chevauchement, chaque patch garde toutes ses mesures.
"""
import argparse
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

# Racine du dépôt NeurOST : le premier dossier parent qui contient src/interp_utils.py.
RACINE = next((p for p in Path(__file__).resolve().parents if (p / "src" / "interp_utils.py").exists()), None)
if RACINE is None:
    sys.exit("src/interp_utils.py introuvable : ce script doit être rangé dans le dépôt NeurOST.")
sys.path.append(str(RACINE))
from src.interp_utils import ll2xyz, transformer_ll2xyz

# Taille d'un patch, imposée par NeurOST : côté en mètres et nombre de cases par côté.
L, N = 960e3, 128
BORDS = [[-L / 2, L / 2], [-L / 2, L / 2]]

# Découpage temporel : un motif de 231 jours répété depuis DEBUT. Les trous de 21 jours séparent les jeux.
DEBUT = pd.Timestamp("2023-07-26")
MOTIF = [("train", 105), ("trou", 21), ("val", 21), ("trou", 21), ("test", 42), ("trou", 21)]


def quel_jeu(date):
    """Jeu (train / val / test / trou) d'une date."""
    position = (date - DEBUT).days % sum(duree for _, duree in MOTIF)
    for nom, duree in MOTIF:
        if position < duree:
            return nom
        position -= duree


def ecart_lon(lon, lon0):
    """lon - lon0, ramené entre -180 et 180 (marche aussi de part et d'autre de 180°)."""
    return (lon - lon0 + 180) % 360 - 180


def centre_patch(grille):
    """(lon0, lat0) d'un patch : moyenne des 4 cases centrales, comme NeurOST."""
    c = grille[N // 2 - 1:N // 2 + 1, N // 2 - 1:N // 2 + 1]
    lon, lat = c[..., 0], c[..., 1]
    if np.ptp(lon) > 180:                          # patch centré sur 180° : on moyenne des longitudes de 0 à 360
        lon = lon % 360
    return lon.mean(), lat.mean()


def projeter(lon, lat, lon0, lat0):
    """(lon, lat) -> (x, y) en mètres sur le plan tangent en (lon0, lat0), et masque des points dans le patch."""
    x, y, z = ll2xyz(lat, ecart_lon(lon, lon0), 0, lat0, 0, 0, transformer_ll2xyz)
    # z > -1e6 écarte les points de l'autre côté de la Terre (même test que NeurOST).
    dedans = (z > -1e6) & (np.abs(x) < L / 2) & (np.abs(y) < L / 2)
    return x, y, dedans


def lire_passage(fichier, lat_min, lat_max):
    """Points valides d'un fichier SWOT entre deux latitudes : lon, lat, ssh (m), est_nadir (tableaux 1D)."""
    with xr.open_dataset(fichier) as ds:
        lon, lat = ds["longitude"].values, ds["latitude"].values
        # SSH non filtrée, moins les erreurs de grande longueur d'onde de KaRIn (« Wavelenght » : nom du produit).
        ssh = (ds["ssha_unfiltered"].values
               - ds["LongWavelenghtError_cnst_swot_karin"].values
               - ds["LongWavelenghtError_lin_swot_karin"].values)
        # Le produit range le nadir dans la grille KaRIn, aux positions (i_num_line, i_num_pixel).
        est_nadir = np.zeros(ssh.shape, dtype=bool)
        est_nadir[ds["i_num_line"].values, ds["i_num_pixel"].values] = True
    ok = np.isfinite(ssh) & (lat > lat_min) & (lat < lat_max)
    return lon[ok], lat[ok], ssh[ok], est_nadir[ok]


def moyenne_par_case(x, y, ssh):
    """Moyenne de la SSH par case de 7,5 km : tableau (128, 128) rangé en [x, y], NaN = case vide."""
    return stats.binned_statistic_2d(x, y, ssh, statistic="mean", bins=N, range=BORDS)[0]


def exemples_du_passage(fichier, centres, lat_min, lat_max, partition=True):
    """Liste de (patch, entrée, cible, n_nadir, n_cible) : un exemple par patch où il y a du nadir et du KaRIn."""
    lon, lat, ssh, est_nadir = lire_passage(fichier, lat_min, lat_max)
    if not est_nadir.any():
        return []
    projections = [projeter(lon, lat, *centre) for centre in centres]

    if partition:
        # Chaque point va au patch dont il est le plus près du centre (distance max(|x|, |y|) : patchs carrés).
        proprietaire, meilleure = np.full(lon.shape, -1), np.full(lon.shape, np.inf)
        for r, (x, y, dedans) in enumerate(projections):
            distance = np.maximum(np.abs(x), np.abs(y))
            mieux = dedans & (distance < meilleure)
            proprietaire[mieux], meilleure[mieux] = r, distance[mieux]

    centres_cases = (np.arange(N) + 0.5) * L / N - L / 2
    X, Y = np.meshgrid(centres_cases, centres_cases, indexing="ij")
    exemples = []
    for r, (x, y, dedans) in enumerate(projections):
        points = proprietaire == r if partition else dedans
        nadir, karin = points & est_nadir, points & ~est_nadir
        if not nadir.any() or not karin.any():
            continue
        # Entrée : image [ligne, colonne] avec le nord en haut (d'où rot90), 0 = pas de mesure.
        entree = np.nan_to_num(np.rot90(moyenne_par_case(x[nadir], y[nadir], ssh[nadir])))
        # Cible : une ligne (x, y, SSH) par case où KaRIn a mesuré.
        moyenne = moyenne_par_case(x[karin], y[karin], ssh[karin])
        remplie = np.isfinite(moyenne)
        cible = np.column_stack((X[remplie], Y[remplie], moyenne[remplie]))
        exemples.append((r, entree.astype(np.float32), cible.astype(np.float32),
                         int((entree != 0).sum()), len(cible)))
    return exemples


def traiter(passage, **reglages):
    """Un passage -> (passage, exemples, erreur) : un fichier illisible n'arrête pas tout le calcul."""
    try:
        return passage, exemples_du_passage(passage["fichier"], **reglages), None
    except Exception as e:
        return passage, [], f"{type(e).__name__} : {e}"


def lire_arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("patchs", help="grilles des patchs (.npy)")
    p.add_argument("passages", help="liste des passages SWOT (.csv)")
    p.add_argument("sortie", help="préfixe des fichiers de sortie, sans extension")
    p.add_argument("--chevauchement", action="store_true", help="chaque patch garde toutes ses mesures")
    p.add_argument("--processus", type=int, default=16, help="nombre de processus en parallèle (défaut : 16)")
    return p.parse_args()


def main():
    args = lire_arguments()
    grilles = np.load(args.patchs)
    if grilles.ndim != 4 or grilles.shape[1:] != (N, N, 2):
        sys.exit(f"{args.patchs} : forme {grilles.shape}, attendu (n_patchs, {N}, {N}, 2)")
    passages = pd.read_csv(args.passages, parse_dates=["t_debut"])
    reglages = dict(centres=[centre_patch(g) for g in grilles], partition=not args.chevauchement,
                    lat_min=grilles[..., 1].min() - 0.1, lat_max=grilles[..., 1].max() + 0.1)
    print(f"{len(passages)} passages, {len(grilles)} patchs, "
          f"{'avec chevauchement' if args.chevauchement else 'sans mesure partagée'}", flush=True)

    entrees, cibles, infos, n_erreurs = [], [], [], 0
    with Pool(args.processus) as pool:
        resultats = pool.imap(partial(traiter, **reglages), passages.to_dict("records"), chunksize=4)
        for k, (passage, exemples, erreur) in enumerate(resultats, 1):
            if erreur:
                n_erreurs += 1
                print("ERREUR", passage["fichier"], erreur[:200], flush=True)
            for r, entree, cible, n_nadir, n_cible in exemples:
                entrees.append(entree)
                cibles.append(cible)
                infos.append({**{c: passage[c] for c in ("fichier", "cycle", "passe", "t_debut")}, "feuille": r,
                              "n_nadir": n_nadir, "n_cible": n_cible, "jeu": quel_jeu(passage["t_debut"])})
            if k % 100 == 0:
                print(f"{k} / {len(passages)} passages -> {len(entrees)} exemples", flush=True)
    if not infos:
        sys.exit(f"Aucun exemple ({n_erreurs} fichiers en erreur) : vérifier les patchs et la liste des passages.")

    # Un seul tableau pour toutes les cibles : on complète par des zéros jusqu'à la plus longue.
    cibles_tab = np.zeros((len(cibles), max(map(len, cibles)), 3), dtype=np.float32)
    for tab, cible in zip(cibles_tab, cibles):
        tab[:len(cible)] = cible
    infos = pd.DataFrame(infos)
    Path(args.sortie).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f"{args.sortie}.npz", entrees=np.stack(entrees), cibles=cibles_tab)
    infos.to_csv(f"{args.sortie}.csv", index=False)
    print(f"FINI : {len(infos)} exemples, {n_erreurs} fichiers en erreur -> {args.sortie}.npz / .csv")
    print(infos.groupby("jeu").size().to_string())


if __name__ == "__main__":
    main()
