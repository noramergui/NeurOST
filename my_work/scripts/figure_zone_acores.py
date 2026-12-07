"""Zone utilisée aux Açores : 4 patchs d'entraînement (pavage A) et patch de validation / test -> my_work/figures/6_acores/zone_acores.png
Gauche : situation dans l'Atlantique Nord. Droite : zoom, fond = SSH (sla) de la carte de référence NeurOST du 01/09/2024."""
import glob
import matplotlib
matplotlib.use("Agg")
import cartopy.crs as ccrs, cartopy.feature as cf
import matplotlib.pyplot as plt, matplotlib.patheffects as pe
import numpy as np, xarray as xr
from matplotlib.lines import Line2D
R = "/home/nora/projects/NeurOST"; D = f"{R}/my_work/donnees"; P = ccrs.PlateCarree()
A, S, GS = np.load(f"{D}/coord_grids_Azo_pavA.npy"), np.load(f"{D}/coord_grids_Azo_single.npy")[0], np.load(f"{R}/input_data/coord_grids_gulfstream.npy")[23]
ORANGE, TEAL, GRIS = "#E07A1F", "#087E8B", "#5C6B73"
plt.rcParams.update({"font.size": 13, "axes.titleweight": "bold", "axes.titlecolor": "#0B3954"})
def bord(g): b = np.concatenate([g[0], g[:, -1], g[-1, ::-1], g[::-1, 0]]); return b[:, 0], b[:, 1]
with xr.open_dataset(glob.glob(f"{R}/predictions/merged_products/NeurOST_SSH-SST_Azo_swon_s6lr_test/*_20240901_*.nc")[0]) as d:
    z = d.sla.isel(time=0).sel(longitude=slice(310, 350), latitude=slice(15, 48)).load()
fig = plt.figure(figsize=(15, 6.4), layout="constrained"); gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.25])
ax = fig.add_subplot(gs[0], projection=P); ax.set_extent([-82, 2, 12, 56], P)
bx = fig.add_subplot(gs[1], projection=P); bx.set_extent([-41.5, -15.5, 21, 41], P)
im = bx.pcolormesh(z.longitude - 360, z.latitude, z, cmap="RdBu_r", vmin=-.3, vmax=.3, transform=P, shading="auto", alpha=.75)
for a in (ax, bx):
    a.add_feature(cf.NaturalEarthFeature("physical", "land", "10m"), facecolor="#E8E4DA", edgecolor=GRIS, lw=.5, zorder=3)
    g = a.gridlines(draw_labels=True, color="#B8C4CC", lw=.4, ls=":"); g.top_labels = g.right_labels = False
    for k in A: a.plot(*bord(k), color=ORANGE, lw=1.5 if a is ax else 3, transform=P, zorder=5)
    a.plot(*bord(S), color=TEAL, lw=1.8 if a is ax else 3.5, ls="--", transform=P, zorder=6)
ax.plot(*bord(GS), color="#14232E", lw=1.8, transform=P); ax.text(GS[..., 0].mean(), GS[..., 1].max() + 1, "Gulf Stream", ha="center", transform=P)
ax.text(S[..., 0].mean(), A[..., 1].max() + 1, "Açores", ha="center", transform=P)
for k, g in enumerate(A): bx.text(g[..., 0].mean(), g[..., 1].mean(), str(k + 1), ha="center", va="center", fontsize=24, color=ORANGE, weight="bold", transform=P, zorder=7, path_effects=[pe.withStroke(linewidth=4, foreground="white")])
fig.colorbar(im, ax=bx, label="Anomalie de SSH le 01/09/2024 (m)", shrink=.8, extend="both")
ax.set_title("Situation", loc="left"); bx.set_title("Zone des Açores", loc="left")
fig.legend([Line2D([], [], color=ORANGE, lw=3), Line2D([], [], color=TEAL, lw=3, ls="--"), Line2D([], [], color="#14232E", lw=2)],
           ["Entraînement : 4 patchs (921 exemples)", "Validation (44) et test (92) : 1 patch", "Patch de test du Gulf Stream"], loc="outside lower center", ncols=3, frameon=False)
fig.savefig(f"{R}/my_work/figures/6_acores/zone_acores.png", dpi=200)
for n, g in [(f"entraînement {i+1}", k) for i, k in enumerate(A)] + [("val/test", S)]: print(n, "lon", g[..., 0].min().round(1), g[..., 0].max().round(1), "lat", g[..., 1].min().round(1), g[..., 1].max().round(1))
