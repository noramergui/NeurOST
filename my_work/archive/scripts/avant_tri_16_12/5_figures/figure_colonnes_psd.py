"""Figure de méthode : où sont prises les colonnes de la PSD sur une fauchée SWOT (Gulf Stream, un passage de test).
Gauche : la fauchée en lon/lat (ssh_corr), boîte du Gulf Stream, 12 colonnes à ±10…60 km colorées par groupe de distance.
Droite : la même fauchée en coordonnées satellite (distance au nadir × distance le long de la trace) dans la boîte,
avec la zone sans mesure et un exemple de segment de 200 points (400 km).
Sortie : my_work/figures/5_analyses_neurost_swot/colonnes_psd_fauchee.png      Lancer depuis la racine du projet."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from matplotlib.patches import Rectangle
R = "/home/nora/projects/NeurOST"; sys.path += [R, *[f"{R}/my_work/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
from analyses_neurost_swot import ouvrir_swot, COLONNES, NPT, PAS

F = "/data1/data/obs/level3/SWOT/V-3/SWOT_L3_LR_SSH_Expert_021_186_20240917T031305_20240917T040432_v3.0.nc"   # test n° 49, 17/09/2024
BOITE = (-65, -55, 34, 42)
COUL = {(10, 20): "#d1495b", (30, 40): "#edae49", (50, 60): "#00798c"}
def groupe(c): return next(k for k in COUL if k[0] <= abs(c) <= k[1])

ds = ouvrir_swot(F)
lon = (ds.longitude.values + 180) % 360 - 180; lat = ds.latitude.values; ssh = ds.ssh_corr.values; ctd = ds.cross_track_distance.values
a, b, c, d = BOITE
dans = ((lon >= a) & (lon <= b) & (lat >= c) & (lat <= d)).any(1)
L0, L1 = np.where(dans)[0][[0, -1]]; L0, L1 = max(L0 - 60, 0), min(L1 + 60, len(lat) - 1)
sl = slice(L0, L1 + 1)
v = np.nanpercentile(np.abs(ssh[sl]), 98)

plt.rcParams.update({"font.size": 13, "axes.titleweight": "bold", "axes.titlecolor": "#0B3954"})
fig, ax = plt.subplots(1, 2, figsize=(17, 8.5), layout="constrained", gridspec_kw=dict(width_ratios=[1.15, 1]))

# --- gauche : lon/lat ---
g = ax[0]
pm = g.pcolormesh(lon[sl], lat[sl], ssh[sl], cmap="RdBu_r", vmin=-v, vmax=v, shading="nearest", rasterized=True)
g.plot(lon[sl, 34], lat[sl, 34], "k--", lw=1.3, label="trace nadir (0 km)")
for col in COLONNES:
    j = int(np.nanargmin(np.abs(ctd - col)))
    ok = (lon[sl, j] >= a) & (lon[sl, j] <= b) & (lat[sl, j] >= c) & (lat[sl, j] <= d)
    g.plot(np.where(ok, lon[sl, j], np.nan), lat[sl, j], color=COUL[groupe(col)], lw=1.1)
g.add_patch(Rectangle((a, c), b - a, d - c, fill=False, ec="k", lw=2))
g.text(a + .15, d - .35, "boîte Gulf Stream", fontsize=12, weight="bold")
g.set_xlim(a - 1.5, b + 1.5); g.set_ylim(c - 1, d + 1); g.set_aspect(1 / np.cos(np.deg2rad(38)))
g.set_xlabel("Longitude (°)"); g.set_ylabel("Latitude (°)")
g.set_title("Une fauchée SWOT (17/09/2024) et les 12 colonnes", loc="left")
fig.colorbar(pm, ax=g, shrink=.7, label="ssh_corr (m)")

# --- droite : coordonnées satellite, dans la boîte ---
h = ax[1]
dl = 2.0   # 1 ligne ≈ 2 km
ib = np.where(((lon >= a) & (lon <= b) & (lat >= c) & (lat <= d))[:, 34])[0]
i0, i1 = ib[0], ib[-1]
y = (np.arange(i0, i1 + 1) - i0) * dl
masque = np.where(((lon >= a) & (lon <= b) & (lat >= c) & (lat <= d))[i0:i1 + 1] & (np.abs(ctd) >= 8), ssh[i0:i1 + 1], np.nan)
h.pcolormesh(ctd, y, masque, cmap="RdBu_r", vmin=-v, vmax=v, shading="nearest", rasterized=True)
for x0, x1 in ((-7, 7), (63, 69), (-69, -63)):
    h.axvspan(x0, x1, color="0.85", zorder=0)
h.axvline(0, color="k", ls="--", lw=1.3)
for col in COLONNES:
    h.axvline(col, color=COUL[groupe(col)], lw=2.4)
    h.text(col, -8, f"{col:+d}", ha="center", va="bottom", fontsize=10.5, color=COUL[groupe(col)], weight="bold")
# un exemple de segment de 200 points et le pas de 50
xs = 34; ya = y[-1] * .12
#h.annotate("", xy=(xs + 4, ya + NPT * dl), xytext=(xs + 4, ya), arrowprops=dict(arrowstyle="<->", lw=2, color="k"))
#h.text(xs + 6, ya + NPT * dl / 2, f"un segment :\n{NPT} points\n= {NPT * dl:.0f} km", va="center", fontsize=11, bbox=dict(fc="white", ec="0.6", alpha=.92, boxstyle="round,pad=.3"))
#h.annotate("", xy=(xs - 4, ya + PAS * dl), xytext=(xs - 4, ya), arrowprops=dict(arrowstyle="<->", lw=2, color="0.35"))
#h.text(xs - 6, ya + PAS * dl / 2, f"décalage\n{PAS} pts\n= {PAS * dl:.0f} km", va="center", ha="right", fontsize=10.5, color="0.2", bbox=dict(fc="white", ec="0.6", alpha=.92, boxstyle="round,pad=.3"))
# Passage descendant (nord -> sud) : la 1re ligne de la boîte est au nord, et le côté + (droite du satellite) est à l'ouest.
# On inverse les deux axes pour que ce panneau soit orienté comme la carte (nord en haut, ouest à gauche).
h.set_xlim(70, -70); h.set_ylim(y[-1] + 5, -35)
h.set_xlabel("Distance au nadir - 1 pixel = 2 km")
h.set_ylabel("Distance le long de la trace depuis le bord nord de la boîte (km)  -  1 ligne ≈ 2 km")
h.set_title("Zoom : une colonne = un pixel", loc="left", pad=28)
for k, col in COUL.items():
    h.plot([], [], color=col, lw=3, label=f"groupe {k[0]}–{k[1]} km")
h.plot([], [], "k--", label="nadir"); h.legend(loc="lower left", fontsize=11, framealpha=.95)
fig.savefig(f"{R}/my_work/figures/5_analyses_neurost_swot/colonnes_psd_fauchee.png", dpi=160, bbox_inches="tight", pad_inches=.2)
print("ok", i1 - i0 + 1, "lignes dans la boîte")
