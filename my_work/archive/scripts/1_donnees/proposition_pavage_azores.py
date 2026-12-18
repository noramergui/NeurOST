"""Cartes pour choisir le pavage multi patch des Açores (zone sud, génération d'ondes internes).

Fond : intensité de la marée interne (RMS de la variable `internal_tide` des fichiers SWOT L3, modèle HRET22,
sur un cycle complet de 21 jours, moyennée par case de 0,25°) ; isobathes GEBCO (1 000, 2 000, 3 000 m).
Par-dessus : le single patch (zone de validation et de test, tirets) et chaque pavage proposé.
Sorties : my_work/donnees/analyses/maree_interne_rms_azores.npz (le fond, calculé une fois)
          my_work/figures/6_acores/propositions_pavage_azores.png
Lancer depuis la racine du projet :  python my_work/scripts/1_donnees/proposition_pavage_azores.py
"""
import glob
import os
import subprocess
from multiprocessing import Pool

import numpy as np
import xarray as xr

R = "/home/nora/projects/NeurOST"
SWOT = "/data1/data/obs/level3/SWOT/V-3"
FOND = f"{R}/my_work/donnees/analyses/maree_interne_rms_azores.npz"
FIG = f"{R}/my_work/figures/6_acores/propositions_pavage_azores.png"
ZONE = (-50, -10, 18, 42)                    # emprise de la carte
PAS_GRILLE = 0.25
PROPOSITIONS = {   # nom : boîte du pavage (lon_min, lon_max, lat_min, lat_max)
    "A · 2 × 2 patchs\n38°W–19°W, 25°N–37°N": (-38, -19, 25, 37),
    "B · 1 rangée de 3 patchs\n40°W–17°W, 29°N–37°N": (-40, -17, 29, 37),
    "C · 2 patchs (nord-sud)\n33°W–24°W, 25°N–41°N": (-33, -24, 25, 41),
    "D · B + une rangée au sud (3 × 2)\n40°W–17°W, 20°N–37,3°N": (-40, -17, 20.06, 37.32),
}


def rms_fichier(f):
    """Somme des carrés et nombre de points de internal_tide par case de 0,25°, pour un fichier SWOT."""
    lo0, lo1, la0, la1 = ZONE
    nx, ny = int((lo1 - lo0) / PAS_GRILLE), int((la1 - la0) / PAS_GRILLE)
    with xr.open_dataset(f) as ds:
        lon = ((ds.longitude.values[::2, ::2] + 180) % 360) - 180
        lat = ds.latitude.values[::2, ::2]
        it = ds.internal_tide.values[::2, ::2]
    ok = np.isfinite(it) & (lon > lo0) & (lon < lo1) & (lat > la0) & (lat < la1)
    if not ok.any():
        return None
    i = ((lon[ok] - lo0) / PAS_GRILLE).astype(int)
    j = ((lat[ok] - la0) / PAS_GRILLE).astype(int)
    somme = np.zeros((ny, nx)); n = np.zeros((ny, nx))
    np.add.at(somme, (j, i), it[ok] ** 2)
    np.add.at(n, (j, i), 1)
    return somme, n


def calculer_fond():
    fichiers = []
    for jour in np.arange(np.datetime64("2024-02-01"), np.datetime64("2024-02-22")):   # un cycle de 21 jours
        fichiers += glob.glob(f"{SWOT}/*_{str(jour).replace('-', '')}T*.nc")
    with Pool(16) as pool:
        res = [r for r in pool.map(rms_fichier, fichiers) if r is not None]
    somme = np.sum([r[0] for r in res], axis=0); n = np.sum([r[1] for r in res], axis=0)
    rms = np.where(n > 0, np.sqrt(somme / np.maximum(n, 1)), np.nan)
    np.savez(FOND, rms=rms, lon0=ZONE[0], lat0=ZONE[2], pas=PAS_GRILLE)
    print("fond calculé :", len(fichiers), "fichiers SWOT")


def grilles(boite):
    """Patchs du pavage d'une boîte, avec exactement la méthode de creer_pavage_GS.py."""
    sortie = f"/tmp/pavage_{abs(hash(boite))}.npy"
    subprocess.run(["python3", f"{R}/my_work/scripts/1_donnees/creer_pavage_GS.py", *[str(v) for v in boite], sortie],
                   check=True, capture_output=True)
    return np.load(sortie)


def contour(c):
    e = np.concatenate([c[0, :], c[:, -1], c[-1, ::-1], c[::-1, 0]])
    return e[:, 0], e[:, 1]


if __name__ == "__main__":
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not os.path.exists(FOND):
        calculer_fond()
    f = np.load(FOND)
    rms = f["rms"]
    lons = f["lon0"] + f["pas"] * (np.arange(rms.shape[1]) + 0.5)
    lats = f["lat0"] + f["pas"] * (np.arange(rms.shape[0]) + 0.5)
    bathy = xr.open_dataset("/data1/data/bathymetry/GEBCO_Atlantic_smooth_degraded.nc").elevation
    bathy = bathy.assign_coords(lon=(bathy.lon + 180) % 360 - 180).sortby("lon").sel(
        lon=slice(ZONE[0], ZONE[1]), lat=slice(ZONE[2], ZONE[3]))
    single = np.load(f"{R}/my_work/donnees/coord_grids_Azo_single.npy")[0]

    pc = ccrs.PlateCarree()
    fig, axs = plt.subplots(2, 2, figsize=(15, 10.5), subplot_kw={"projection": ccrs.Mercator(central_longitude=-30)},
                            constrained_layout=True)
    axs = axs.ravel()
    for ax, (titre, boite) in zip(axs, PROPOSITIONS.items()):
        ax.set_extent(ZONE, crs=pc)
        fond = ax.pcolormesh(lons, lats, 100 * rms, cmap="magma_r", vmin=0, vmax=3, transform=pc, shading="auto")
        isobathes = ax.contour(bathy.lon, bathy.lat, -bathy, levels=[1000, 2000, 3000], colors=["#2A9D8F", "#5C6B73", "#B0BEC5"],
                               linewidths=0.6, transform=pc)
        ax.add_feature(cfeature.NaturalEarthFeature("physical", "land", "10m"), facecolor="#E8E4DA", edgecolor="#5C6B73", lw=0.4)
        g = ax.gridlines(draw_labels=True, lw=0.3, alpha=0.5, x_inline=False, y_inline=False)
        g.top_labels = g.right_labels = False
        patchs = grilles(boite)
        for k, c in enumerate(patchs):
            ax.plot(*contour(c), color="#087E8B", lw=2.2, transform=pc)
            ax.text(c[64, 64, 0], c[64, 64, 1], str(k), color="#087E8B", fontsize=13, fontweight="bold",
                    ha="center", va="center", transform=pc)
        ax.plot(*contour(single), color="#E07A1F", lw=2.2, ls="--", transform=pc)
        lo0, lo1, la0, la1 = boite
        ax.plot([lo0, lo1, lo1, lo0, lo0], [la0, la0, la1, la1, la0], "k:", lw=1, transform=pc)
        ax.set_title(f"{titre}  ({len(patchs)} patchs)", loc="left", fontsize=13)
    cb = fig.colorbar(fond, ax=list(axs), shrink=0.6, pad=0.01, label="marée interne HRET (RMS, cm)")
    fig.text(0.01, -0.01, "Turquoise : patchs proposés (entraînement) · tirets orange : single patch (validation et test) · "
             "pointillés : boîte demandée · isobathes 1 000 / 2 000 / 3 000 m (GEBCO)", fontsize=11)
    fig.savefig(FIG, dpi=150, bbox_inches="tight")
    print("écrit", FIG)
