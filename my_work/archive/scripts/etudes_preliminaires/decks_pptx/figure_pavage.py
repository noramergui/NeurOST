"""Carte du pavage sans chevauchement de la boîte Gulf Stream, à la manière de fig_feuilles.png.

- les 8 feuilles du pavage (contours de couleur, numéro dans le coin) ;
- en gris clair, les 44 feuilles NeurOST qui se chevauchent, pour comparer ;
- la boîte demandée 80°W-40°W, 30°N-45°N (tirets) ;
- un passage d'exemple (cycle 10, passe 451, 10/02/2024) : trace nadir en noir et, au centre de chaque feuille,
  le nombre de cases nadir qu'elle reçoit après partition (chaque mesure n'est donnée qu'à une seule feuille) ;
- côtes et terres (Natural Earth 10 m, déjà en cache cartopy).
Lancer depuis la racine du projet :  python my_work/presentations/figure_pavage.py
"""
import sys

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RACINE = "/home/nora/projects/NeurOST"
PAVAGE = f"{RACINE}/my_work/donnees/coord_grids_GS_pavage.npy"
# construire_dataset_GS lit ses réglages dans sys.argv à l'import : on lui donne le pavage, avec partition.
sys.argv = ["", PAVAGE]
sys.path += [RACINE, *[f"{RACINE}/my_work/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
from archive import construire_dataset_GS_seuil75 as cd                      # exemples_du_passage, CENTRES, N_FEUILLES

SORTIES = [f"{RACINE}/my_work/figures/donnees/carte_pavage_GS.png", f"{RACINE}/my_work/presentations/figures/carte_pavage_GS.png"]
pavage = np.load(PAVAGE)
neurost = np.load(f"{RACINE}/input_data/coord_grids_gulfstream.npy")
COULEURS = ["#087E8B", "#E07A1F", "#0B3954", "#C81D25", "#6A4C93", "#2A9D8F", "#B5838D", "#8D6E00"]


def contour(c):
    # Le tour de la grille : 1re ligne, dernière colonne, dernière ligne à l'envers, 1re colonne à l'envers.
    e = np.concatenate([c[0, :], c[:, -1], c[-1, ::-1], c[::-1, 0]])
    return e[:, 0], e[:, 1]


# Le passage d'exemple : un exemple par feuille traversée, avec la partition.
passages = pd.read_csv(f"{RACINE}/my_work/donnees/passages_GS_pavage.csv")
fichier = passages[(passages.cycle == 10) & (passages.passe == 451)].fichier.iloc[0]
n_nadir = {r: n for r, _, _, n, _ in cd.exemples_du_passage(fichier)}
# La trace nadir elle-même, pour la dessiner.
import xarray as xr
ds = xr.open_dataset(fichier)
lon_n = (ds.longitude.values[ds.i_num_line.values, ds.i_num_pixel.values] + 180) % 360 - 180
lat_n = ds.latitude.values[ds.i_num_line.values, ds.i_num_pixel.values]
ds.close()

# Mercator : conforme (les angles sont conservés, donc les feuilles carrées le restent à peu près) et parallèles droits.
proj = ccrs.Mercator(central_longitude=-60)
fig = plt.figure(figsize=(11, 7.4))
ax = fig.add_subplot(projection=proj)
ax.set_extent([-86, -34, 24.5, 48.5], crs=ccrs.PlateCarree())
ax.add_feature(cfeature.NaturalEarthFeature("physical", "land", "10m"), facecolor="#E8E4DA", edgecolor="none", zorder=0)
ax.add_feature(cfeature.NaturalEarthFeature("physical", "coastline", "10m"), facecolor="none", edgecolor="#5C6B73", lw=0.6)
ax.set_facecolor("#F4F8FB")
gl = ax.gridlines(draw_labels=True, x_inline=False, y_inline=False, color="#C5D3DD", lw=0.4, ls=":")
gl.top_labels = gl.right_labels = False

# Les 44 feuilles NeurOST, en gris clair.
for c in neurost:
    ax.plot(*contour(c), color="#B0BEC5", lw=0.4, transform=ccrs.PlateCarree(), zorder=1)
# La boîte demandée.
t = np.linspace(0, 1, 100)                       # côtés densifiés : ils suivent les méridiens et les parallèles
bx = np.concatenate([-80 + 40 * t, np.full(100, -40), -40 - 40 * t, np.full(100, -80)])
by = np.concatenate([np.full(100, 30), 30 + 15 * t, np.full(100, 45), 45 - 15 * t])
ax.plot(bx, by, "k--", lw=1.2, transform=ccrs.PlateCarree(), zorder=3)
# Les 8 feuilles du pavage.
for r, c in enumerate(pavage):
    lon, lat = contour(c)
    ax.plot(lon, lat, color=COULEURS[r], lw=2.2, transform=ccrs.PlateCarree(), zorder=4)
    ax.fill(lon, lat, color=COULEURS[r], alpha=0.07, transform=ccrs.PlateCarree(), zorder=2)
    ax.text(c[3, 3, 0], c[3, 3, 1], f" {r}", color=COULEURS[r], fontsize=11, fontweight="bold",
            ha="left", va="top", transform=ccrs.PlateCarree(), zorder=5)
    lon0, lat0 = cd.CENTRES[r]
    n = n_nadir.get(r, 0)
    ax.text(lon0, lat0, str(n), ha="center", va="center", fontsize=12, fontweight="bold",
            color="#0B3954" if n else "#B0BEC5", transform=ccrs.PlateCarree(), zorder=6,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))
# La trace nadir du passage d'exemple.
ax.plot(lon_n, lat_n, "k.", ms=1.5, transform=ccrs.PlateCarree(), zorder=5)

ax.set_title("Pavage sans chevauchement : 8 feuilles de 960 km (boîte 80°W–40°W, 30°N–45°N en tirets)\n"
             "chiffre = cases nadir du passage cycle 10 / passe 451 reçues par la feuille ; gris = les 44 feuilles NeurOST",
             fontsize=11, color="#0B3954")
fig.tight_layout()
for s in SORTIES:
    fig.savefig(s, dpi=200)
    print("écrit", s)
