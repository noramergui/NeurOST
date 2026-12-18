"""Carte pour la présentation : les deux jeux de l'expérience 1, côte à côte.

À gauche, single patch (jeu A) : la feuille 23 sert à l'entraînement, à la validation et au test.
À droite, multi patch (jeu B) : les 7 feuilles océaniques du pavage servent à l'entraînement (nombre d'exemples
d'entraînement gardés au centre) ; la validation et le test restent sur la feuille 23 (tirets).
Couleurs : A en teal, B en orange, comme dans les graphiques de l'expérience 1.
Lancer depuis la racine du projet :  python my_work/presentations/figure_single_multi.py
"""
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RACINE = "/home/nora/projects/NeurOST"
D = f"{RACINE}/my_work/donnees"
pavage = np.load(f"{D}/coord_grids_GS_pavage.npy")                     # (8, 128, 128, 2)
f23 = np.load(f"{RACINE}/input_data/coord_grids_gulfstream.npy")[23]    # la feuille 23 des 44 feuilles NeurOST
ex = pd.read_csv(f"{D}/exemples_GS_pavage.csv")
n_train = ex[ex.garde & (ex.jeu == "train")].groupby("feuille").size()  # exemples d'entraînement par feuille
TEAL, ORANGE, NAVY, GREY = "#087E8B", "#E07A1F", "#0B3954", "#5C6B73"
PC = ccrs.PlateCarree()


def contour(c):
    # Le tour de la grille : 1re ligne, dernière colonne, dernière ligne à l'envers, 1re colonne à l'envers.
    e = np.concatenate([c[0, :], c[:, -1], c[-1, ::-1], c[::-1, 0]])
    return e[:, 0], e[:, 1]


def fond(ax, titre):
    ax.set_extent([-86, -34, 26, 48], crs=PC)
    ax.add_feature(cfeature.NaturalEarthFeature("physical", "land", "10m"), facecolor="#E8E4DA", edgecolor="none", zorder=0)
    ax.add_feature(cfeature.NaturalEarthFeature("physical", "coastline", "10m"), facecolor="none", edgecolor=GREY, lw=0.5)
    ax.set_facecolor("#F4F8FB")
    gl = ax.gridlines(draw_labels=True, x_inline=False, y_inline=False, color="#C5D3DD", lw=0.4, ls=":")
    gl.top_labels = gl.right_labels = False
    gl.xlabel_style = gl.ylabel_style = {"size": 9, "color": GREY}
    ax.set_title(titre, loc="left", fontsize=13, fontweight="bold", color=NAVY)


fig, axes = plt.subplots(1, 2, figsize=(14, 4.9), subplot_kw={"projection": ccrs.Mercator(central_longitude=-60)})
# Single patch : la feuille 23 seule.
fond(axes[0], "Single patch")
lon, lat = contour(f23)
axes[0].fill(lon, lat, color=TEAL, alpha=0.18, transform=PC, zorder=2)
axes[0].plot(lon, lat, color=TEAL, lw=2.4, transform=PC, zorder=3)
axes[0].text(f23[64, 64, 0], f23[64, 64, 1], "train 250\nval 52\ntest 96", ha="center", va="center",
             fontsize=11, color=NAVY, transform=PC, zorder=4)
# Multi patch : le pavage pour l'entraînement, la feuille 23 pour l'évaluation.
fond(axes[1], "Multi patch")
for r, c in enumerate(pavage):
    lon, lat = contour(c)
    n = int(n_train.get(r, 0))
    axes[1].fill(lon, lat, color=ORANGE, alpha=0.16 if n else 0.0, transform=PC, zorder=2)
    axes[1].plot(lon, lat, color=ORANGE if n else "#B0BEC5", lw=2.0, transform=PC, zorder=3)
    lon0 = c[64, 64, 0]
    if -68 < lon0 < -52:                     # tuile coupée par la feuille 23 : chiffre décalé vers l'extérieur
        lon0 += -3 if lon0 < -60 else 3
    axes[1].text(lon0, c[64, 64, 1], str(n) if n else "terre", ha="center", va="center", fontsize=11,
                 fontweight="bold" if n else "normal", color=NAVY if n else GREY, transform=PC, zorder=5)
lon, lat = contour(f23)
axes[1].plot(lon, lat, color=TEAL, lw=2.2, ls="--", transform=PC, zorder=4)
axes[1].text(f23[64, 64, 0], f23[64, 64, 1], "val / test", color=TEAL, fontsize=10, fontweight="bold",
             ha="center", va="center", transform=PC, zorder=5,
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9))
fig.tight_layout()
for f in ["figures/carte_single_multi.png", "encadrants/figures/carte_single_multi.png"]:
    fig.savefig(f"{RACINE}/my_work/presentations/{f}", dpi=200)
print("écrit carte_single_multi.png")
