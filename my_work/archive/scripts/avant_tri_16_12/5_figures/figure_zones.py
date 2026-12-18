"""Carte des zones d'étude : Gulf Stream et Açores côte à côte, à la même échelle.

Pour chaque région : les patchs d'entraînement, aux centres tirés au hasard (tirer_patchs.py), avec leur nombre total
d'exemples d'entraînement, et en tirets le patch d'évaluation (validation et test). Pour ajouter une région : compléter REGIONS.

Utilisation : python my_work/scripts/5_figures/figure_zones.py
Sortie : my_work/figures/1_construction_dataset/carte_zones.png
"""
import argparse
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RACINE = next(p for p in Path(__file__).resolve().parents if (p / "src" / "interp_utils.py").exists())
DONNEES = RACINE / "my_work/donnees"

TEAL, ORANGE, BLEU_NUIT, GRIS = "#087E8B", "#E07A1F", "#0B3954", "#5C6B73"
# grille : fichier et numéro du patch d'étude ; etendue : lon_min, lon_max, lat_min, lat_max de la carte (même échelle partout)
REGIONS = {
    "gulf_stream": dict(grille=(RACINE / "input_data/coord_grids_gulfstream.npy", 23), etendue=[-86, -34, 26, 48], titre="Gulf Stream",
                        single="GS_feuille23", entrainement="GS_aleatoire"),
    "acores": dict(grille=(DONNEES / "coord_grids_Azo_single.npy", 0), etendue=[-54.5, -2.5, 19.5, 43], titre="Açores",
                   single="Azo_single", entrainement="Azo_aleatoire"),
}

plt.rcParams.update({"font.size": 13, "axes.edgecolor": GRIS, "axes.titlecolor": BLEU_NUIT, "axes.titlesize": 14, "axes.titleweight": "bold"})
LONLAT = ccrs.PlateCarree()


def contour(g):
    """Tour d'une grille (128, 128, 2) : lon, lat le long des 4 bords."""
    b = np.concatenate([g[0, :], g[:, -1], g[-1, ::-1], g[::-1, 0]])
    return b[:, 0], b[:, 1]


def fond_de_carte(ax, etendue, titre):
    ax.set_extent(etendue, crs=LONLAT)
    ax.add_feature(cfeature.NaturalEarthFeature("physical", "land", "10m"), facecolor="#E8E4DA", edgecolor="none")
    ax.add_feature(cfeature.NaturalEarthFeature("physical", "coastline", "10m"), facecolor="none", edgecolor=GRIS, lw=0.5)
    ax.set_facecolor("#F4F8FB")
    g = ax.gridlines(draw_labels=True, x_inline=False, y_inline=False, color="#C5D3DD", lw=0.4, ls=":")
    g.top_labels = g.right_labels = False
    ax.set_title(titre, loc="left")


def effectifs(nom):
    e = pd.read_csv(DONNEES / f"exemples_{nom}.csv")
    return e[e.garde] if "garde" in e else e


def panneau(ax, region):
    """Une région : les patchs d'entraînement tirés au hasard (contours fins ; plus la couleur est foncée, plus l'endroit est
    couvert par de nombreux patchs), et en tirets le patch de validation et de test."""
    r = REGIONS[region]
    evaluation = np.load(r["grille"][0])[r["grille"][1]]
    lon0, lat0 = evaluation[64, 64]
    fond_de_carte(ax, r["etendue"], r["titre"])
    grilles = np.load(DONNEES / f"coord_grids_{r['entrainement']}.npy")
    for g in grilles:
        ax.fill(*contour(g), color=ORANGE, alpha=0.06, lw=0, transform=LONLAT)
        ax.plot(*contour(g), color=ORANGE, lw=0.8, alpha=0.7, transform=LONLAT)
    ax.plot(*zip(*[g[64, 64] for g in grilles]), "o", color=ORANGE, ms=3, transform=LONLAT)
    e = effectifs(r["entrainement"])
    n = int((e.jeu == "train").sum())
    ax.text(0.02, 0.03, f"{len(grilles)} patchs d'entraînement · {n:,} exemples".replace(",", " "), transform=ax.transAxes,
            fontsize=11, color=BLEU_NUIT, fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.9))
    ax.plot(*contour(evaluation), color=TEAL, lw=2.2, ls="--", transform=LONLAT)
    ax.text(lon0, lat0, "val / test", color=TEAL, fontsize=10, fontweight="bold", ha="center", va="center",
            transform=LONLAT, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9))


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    fig = plt.figure(figsize=(14, 4.9))
    for k, region in enumerate(REGIONS):
        ax = fig.add_subplot(1, 2, k + 1, projection=ccrs.Mercator(central_longitude=np.mean(REGIONS[region]["etendue"][:2])))
        panneau(ax, region)
    fig.tight_layout()
    sortie = RACINE / "my_work/figures/1_construction_dataset/carte_zones.png"
    fig.savefig(sortie, dpi=200)
    print("écrit", sortie)


if __name__ == "__main__":
    main()
