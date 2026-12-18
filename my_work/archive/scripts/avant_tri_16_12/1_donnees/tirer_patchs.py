"""Tire au hasard les centres des patchs d'entraînement d'une zone, comme NeurOST pour son propre entraînement.

Un centre tiré n'est gardé que si :
  - il est en mer ;
  - tout son patch de 960 km est couvert par les cartes NeurOST de référence de la zone. Sans cela, l'apprentissage des
    anomalies (nadir − référence) n'aurait pas de référence sur une partie du patch.
La zone couverte est la réunion des patchs NeurOST utilisés pour faire les cartes (input_data/coord_grids_<zone>.npy).
Une carte de référence déjà calculée (n'importe quel jour) donne le masque terre / mer.

Les patchs se recouvrent souvent : c'est voulu (un même endroit est vu sous plusieurs cadrages).
Ensuite : lister_passages_feuilles.py, puis construire_dataset.py avec --chevauchement.

Utilisation :
    python tirer_patchs.py <sortie.npy> --couverture <coord_grids_zone.npy> --carte <carte_reference.nc>
                           --boite LON_MIN LON_MAX LAT_MIN LAT_MAX [--n 30] [--graine 0]
Commandes de ce rapport, depuis la racine du dépôt :
    Gulf Stream : ... tirer_patchs.py my_work/donnees/coord_grids_GS_aleatoire.npy --couverture input_data/coord_grids_gulfstream.npy
                  --carte predictions/merged_products/NeurOST_SSH-SST_GS_swon_s6lr_test/<un fichier .nc> --boite -75 -45 28 47
    Açores :      ... tirer_patchs.py my_work/donnees/coord_grids_Azo_aleatoire.npy --couverture input_data/coord_grids_azores.npy
                  --carte predictions/merged_products/NeurOST_SSH-SST_Azo_swon_s6lr_test/<un fichier .nc> --boite -43 -14 22 44

Sorties : <sortie.npy> (n, 128, 128, 2), même format que creer_patchs.py ; <sortie>_centres.txt (lon, lat de chaque centre).
"""
import argparse
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.ndimage import binary_dilation

from creer_patchs import grille_patch


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sortie", help="fichier de sortie (.npy)")
    p.add_argument("--couverture", required=True, help="grilles NeurOST utilisées pour les cartes de référence (.npy)")
    p.add_argument("--carte", required=True, help="une carte de référence fusionnée (.nc), pour le masque terre / mer")
    p.add_argument("--boite", nargs=4, type=float, required=True, metavar=("LON_MIN", "LON_MAX", "LAT_MIN", "LAT_MAX"),
                   help="rectangle où l'on tire les centres (degrés, longitude ouest négative)")
    p.add_argument("--n", type=int, default=30, help="nombre de patchs (défaut 30)")
    p.add_argument("--graine", type=int, default=0)
    a = p.parse_args()

    # Grille de la carte (0,1°, longitudes 0..360) : masque mer, et cases couvertes par au moins un patch NeurOST.
    with xr.open_dataset(a.carte) as m:
        lat, lon = m.latitude.values, m.longitude.values
        mer = np.isfinite(m.sla.isel(time=0).values)
    pas = lat[1] - lat[0]

    def cases(lo, la):
        i = np.clip(np.rint((la - lat[0]) / pas).astype(int), 0, len(lat) - 1)
        j = np.clip(np.rint((lo % 360 - lon[0]) / pas).astype(int), 0, len(lon) - 1)
        return i, j

    couvert = np.zeros_like(mer)
    for g in np.load(a.couverture):
        couvert[cases(g[..., 0].ravel(), g[..., 1].ravel())] = True
    couvert = binary_dilation(couvert, iterations=2)       # les cases de 7,5 km laissent des trous dans la grille à 0,1°

    rng = np.random.default_rng(a.graine)
    lon_min, lon_max, lat_min, lat_max = a.boite
    centres, essais = [], 0
    while len(centres) < a.n:
        essais += 1
        if essais > 1000 * a.n:
            p.error("trop peu de centres possibles : agrandir --boite ou réduire --n")
        lon0, lat0 = rng.uniform(lon_min, lon_max), rng.uniform(lat_min, lat_max)
        if not mer[cases(np.array([lon0]), np.array([lat0]))][0]:
            continue
        g = grille_patch(lon0, lat0)
        if couvert[cases(g[..., 0].ravel(), g[..., 1].ravel())].mean() < 0.999:
            continue
        centres.append((round(lon0, 2), round(lat0, 2)))

    grilles = np.array([grille_patch(*c) for c in centres], dtype=np.float32)
    Path(a.sortie).parent.mkdir(parents=True, exist_ok=True)
    np.save(a.sortie, grilles)
    np.savetxt(Path(a.sortie).with_name(Path(a.sortie).stem + "_centres.txt"), centres, fmt="%.2f", header="lon lat")
    c = np.array(centres)
    print(f"{a.n} centres gardés sur {essais} tirés ; lon {c[:, 0].min():.1f} à {c[:, 0].max():.1f}, "
          f"lat {c[:, 1].min():.1f} à {c[:, 1].max():.1f}")
    print(f"FINI : {len(grilles)} patchs -> {a.sortie}")


if __name__ == "__main__":
    main()
