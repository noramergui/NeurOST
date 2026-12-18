"""Construction des exemples : un passage gardé (au moins 75 cases nadir dans le patch) et un passage écarté, le même jour (12/02/2024).
Plan tangent du patch d'évaluation Gulf Stream ; hors du patch, la fauchée est en gris (non utilisée).
-> my_work/figures/1_construction_dataset/passage_garde_ecarte.png. Lancer depuis la racine du projet."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd, xarray as xr
R = "/home/nora/projects/NeurOST"; sys.path += [R, f"{R}/src"]
from src.interp_utils import ll2xyz, transformer_ll2xyz
CAS = [(507, "Passage gardé", "#00798C"), (520, "Passage écarté", "#C8553D")]; JOUR, SEUIL, L, N = "2024-02-12", 75, 960, 128
G = np.load(f"{R}/input_data/coord_grids_gulfstream.npy")[23]; LON0, LAT0 = G[63:65, 63:65, 0].mean(), G[63:65, 63:65, 1].mean()
meta = pd.read_csv(f"{R}/my_work/donnees/exemples_GS_feuille23.csv"); entrees = np.load(f"{R}/my_work/donnees/exemples_GS_feuille23.npz")["entrees"]
plt.rcParams.update({"font.size": 14, "axes.titleweight": "bold"})
fig, ax = plt.subplots(1, 2, figsize=(15, 7.6), layout="constrained", sharey=True)
for a, (passe, titre, coul) in zip(ax, CAS):
    i = meta.index[(meta.passe == passe) & meta.t_debut.str.startswith(JOUR)][0]; m = meta.loc[i]
    ds = xr.open_dataset(m.fichier)
    ssh = (ds.ssha_unfiltered - ds.LongWavelenghtError_cnst_swot_karin - ds.LongWavelenghtError_lin_swot_karin).values
    nad = np.zeros(ssh.shape, bool); nad[ds.i_num_line.values, ds.i_num_pixel.values] = True
    lon, lat = (ds.longitude.values + 180) % 360 - 180, ds.latitude.values; ds.close()
    ok = np.isfinite(ssh) & (np.abs(lat - LAT0) < 7) & (np.abs(lon - LON0) < 12); ssh, nad = ssh[ok], nad[ok]
    x, y, z = ll2xyz(lat[ok], lon[ok] - LON0, 0, LAT0, 0, 0, transformer_ll2xyz); x, y = x / 1e3, y / 1e3
    dans = (np.abs(x) < L / 2) & (np.abs(y) < L / 2)
    a.scatter(x[~dans & ~nad], y[~dans & ~nad], s=1, color="#D5DBDF", rasterized=True)
    im = a.scatter(x[dans & ~nad], y[dans & ~nad], c=ssh[dans & ~nad], s=1, cmap="RdBu_r", vmin=-.5, vmax=.5, rasterized=True)
    a.plot(x[~dans & nad], y[~dans & nad], ".", color="#9AA7AF", ms=2.5); a.plot(x[dans & nad], y[dans & nad], "k.", ms=3.5)
    a.add_patch(plt.Rectangle((-L / 2, -L / 2), L, L, fill=False, ec=coul, lw=3))
    n = int((entrees[i] != 0).sum()); assert n == m.n_nadir and (n >= SEUIL) == m.garde
    a.set_title(f"{titre} (passe {passe})\n{n} cases nadir {'≥' if n >= SEUIL else '<'} {SEUIL}", loc="left", color=coul)
    a.set_xlim(-600, 600); a.set_ylim(-600, 600); a.set_aspect("equal"); a.set_xlabel("x (km)"); a.grid(alpha=.25)
    print(passe, m.t_debut, m.jeu, "nadir", n, "cible", m.n_cible, "garde", m.garde)
ax[0].set_ylabel("y (km)"); fig.colorbar(im, ax=ax, shrink=.8, label="SSH KaRIn (m)")
fig.savefig(f"{R}/my_work/figures/1_construction_dataset/passage_garde_ecarte.png", dpi=150)
