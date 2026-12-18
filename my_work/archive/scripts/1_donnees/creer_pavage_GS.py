"""Pave une boîte lon/lat avec des patchs NeurOST qui ne se chevauchent pas (ou presque), pour n'importe quelle zone.

Un patch NeurOST fait toujours 960 x 960 km (128 x 128 cases de 7,5 km) : c'est l'échelle apprise par le réseau.
Les patchs sont rangés par rangées espacées de 960 km du sud au nord ; dans chaque rangée, ils sont espacés de 960 km
d'ouest en est. Le pavage est centré sur la boîte et la couvre en entier : il déborde donc un peu sur les côtés.
Comme la Terre est ronde, deux voisins peuvent se recouvrir légèrement : construire_dataset.py s'en occupe (chaque
mesure n'est donnée qu'à un seul patch).

Utilisation :
    python creer_pavage_GS.py <lon_min> <lon_max> <lat_min> <lat_max> <sortie.npy>
Exemple, Gulf Stream (8 patchs) :
    python creer_pavage_GS.py -80 -40 30 45 coord_grids_GS_pavage.npy
Boîte à cheval sur 180° de longitude : donner lon_min > lon_max, par exemple 170 -170.

Sortie : (n_patchs, 128, 128, 2), dernier axe = (lon, lat) du centre de chaque case en degrés, ligne 0 au nord ;
même format que input_data/coord_grids*.npy. Étape suivante : lister_passages_feuilles.py.
"""
import argparse
import sys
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


def centres_reguliers(debut, fin, pas):
    """Centres espacés de `pas` (degrés), symétriques autour du milieu, assez nombreux pour couvrir [debut, fin]."""
    n = int(np.ceil((fin - debut) / pas))
    return (debut + fin) / 2 + pas * (np.arange(n) - (n - 1) / 2)


def centres_pavage(lon_min, lon_max, lat_min, lat_max):
    """Liste des centres (lon0, lat0), rangée par rangée, du sud au nord et d'ouest en est."""
    pas_lat = L / 1e3 / KM_PAR_DEGRE               # 960 km = 8,63° de latitude
    centres = []
    for lat0 in centres_reguliers(lat_min, lat_max, pas_lat):
        # Les méridiens se rapprochent vers les pôles : 960 km valent plus de degrés de longitude.
        pas_lon = pas_lat / np.cos(np.radians(lat0))
        centres += [(lon0, lat0) for lon0 in centres_reguliers(lon_min, lon_max, pas_lon)]
    return centres


def lire_arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for nom in ("lon_min", "lon_max", "lat_min", "lat_max"):
        p.add_argument(nom, type=float, help="bord de la boîte, en degrés")
    p.add_argument("sortie", help="fichier de sortie (.npy)")
    args = p.parse_args()
    if args.lon_max < args.lon_min:                # boîte à cheval sur 180°
        args.lon_max += 360
    if not -80 <= args.lat_min < args.lat_max <= 80:
        p.error("il faut -80 <= lat_min < lat_max <= 80 (le pavage n'est pas prévu pour les pôles)")
    if not 0 < args.lon_max - args.lon_min <= 360:
        p.error("la boîte doit faire entre 0 et 360° de longitude")
    return args


def main():
    args = lire_arguments()
    centres = centres_pavage(args.lon_min, args.lon_max, args.lat_min, args.lat_max)
    for r, (lon0, lat0) in enumerate(centres):
        print(f"patch {r} : centre {(lon0 + 180) % 360 - 180:7.2f}° lon {lat0:6.2f}° lat")
    grilles = np.array([grille_patch(*c) for c in centres], dtype=np.float32)
    Path(args.sortie).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.sortie, grilles)
    print(f"FINI : {len(grilles)} patchs -> {args.sortie}")


if __name__ == "__main__":
    main()
