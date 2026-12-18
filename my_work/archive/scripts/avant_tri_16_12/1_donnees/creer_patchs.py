"""Crée un ou plusieurs patchs NeurOST, aux centres choisis par l'utilisateur.

Un patch NeurOST fait toujours 960 x 960 km (128 x 128 cases de 7,5 km) : c'est l'échelle apprise par le réseau.
On ne choisit donc que la position de son centre, selon la zone étudiée (courants, îles, plateau continental...).

Utilisation : python creer_patchs.py <sortie.npy> --centre <lon> <lat> [--centre <lon> <lat> ...]
    Un patch aux Açores :          python creer_patchs.py patchs.npy --centre -28.5 33
    Deux patchs côte à côte :      python creer_patchs.py patchs.npy --centre -28.5 33 --centre -18.2 33

Pour placer des patchs côte à côte : 960 km = 8,63° de latitude, et 8,63° / cos(latitude) de longitude (10,3° à 33°N).
Le script signale les patchs qui se recouvrent nettement. Ce n'est pas une erreur : construire_dataset.py peut gérer les
recouvrements.

Sortie : (n_patchs, 128, 128, 2), dernier axe = (lon, lat) du centre de chaque case en degrés, ligne 0 au nord ; même
format que input_data/coord_grids*.npy. Les patchs sont numérotés dans l'ordre des --centre.
Étape suivante : lister_passages_feuilles.py.
"""
import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

# Racine du dépôt NeurOST : le premier dossier parent qui contient src/interp_utils.py.
RACINE = next((p for p in Path(__file__).resolve().parents if (p / "src" / "interp_utils.py").exists()), None)
if RACINE is None:
    sys.exit("src/interp_utils.py introuvable : ce script doit être rangé dans le dépôt NeurOST.")
sys.path.append(str(RACINE))
from src.interp_utils import xyz2ll, transformer_ll2xyz, transformer_xyz2ll

# Taille d'un patch, imposée par NeurOST : côté en mètres et nombre de cases par côté.
L, N = 960e3, 128
KM_PAR_DEGRE = 111.2                               # un degré de latitude, en km


def grille_patch(lon0, lat0):
    """(128, 128, 2) : lon, lat du centre de chaque case du patch centré en (lon0, lat0)."""
    cases = (np.arange(N) + 0.5) * L / N - L / 2    # d'ouest en est ; du nord au sud avec [::-1]
    X, Y = np.meshgrid(cases, cases[::-1])
    # La forme du patch ne dépend pas de la longitude : on le construit à lon 0, puis on le décale de lon0.
    lat, lon = xyz2ll(X.ravel(), Y.ravel(), 0, lat0, 0, 0, transformer_ll2xyz, transformer_xyz2ll)
    lon = (lon + lon0 + 180) % 360 - 180
    return np.stack([lon.reshape(N, N), lat.reshape(N, N)], axis=-1)


def recouvrement(c1, c2):
    """Part (approchée) d'un patch recouverte par l'autre, entre 0 et 1."""
    dlon = (c2[0] - c1[0] + 180) % 360 - 180
    dx = abs(dlon) * KM_PAR_DEGRE * np.cos(np.radians((c1[1] + c2[1]) / 2))
    dy = abs(c2[1] - c1[1]) * KM_PAR_DEGRE
    cote = L / 1e3
    return max(0, 1 - dx / cote) * max(0, 1 - dy / cote)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sortie", help="fichier de sortie (.npy)")
    p.add_argument("--centre", nargs=2, type=float, action="append", required=True, metavar=("LON", "LAT"),
                   help="centre d'un patch, en degrés (longitude ouest négative) ; à répéter pour chaque patch")
    args = p.parse_args()
    if any(abs(lat) > 80 for _, lat in args.centre):
        p.error("la latitude d'un centre doit être entre -80 et 80 (attention à l'ordre : longitude, puis latitude)")

    grilles = np.array([grille_patch(*c) for c in args.centre], dtype=np.float32)
    for k, (lon0, lat0) in enumerate(args.centre):
        print(f"patch {k} : centre {lon0:7.2f}° lon {lat0:6.2f}° lat")
    for (i, a), (j, b) in combinations(enumerate(args.centre), 2):
        if recouvrement(a, b) > 0.05:
            print(f"attention : les patchs {i} et {j} se recouvrent sur environ {100 * recouvrement(a, b):.0f} % de leur surface")
    Path(args.sortie).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.sortie, grilles)
    print(f"FINI : {len(grilles)} patch(s) -> {args.sortie}")


if __name__ == "__main__":
    main()
