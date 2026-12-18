"""Cartes pour comprendre le nadir étendu (nadir recopié en travers), un passage de test du Gulf Stream, en longitude / latitude (fauchée dans sa vraie orientation).
Ligne du haut : SSH (KaRIn, référence, nadir étendu, réseau). Ligne du bas : erreurs face à KaRIn + un profil en travers de la trace.
Mêmes cases que nadir_etendu.py (cases 7,5 km de nos exemples). Usage (racine) : python my_work/scripts/5_figures/figure_nadir_etendu_cartes.py [exemple]
Sortie : my_work/figures/13_apprentissage_anomalies/nadir_etendu_cartes.png"""
import sys
I = int(sys.argv[1]) if len(sys.argv) > 1 else 49
sys.argv = sys.argv[:1]
sys.path += [*["/home/nora/projects/NeurOST/my_work/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
SRC = open("/home/nora/projects/NeurOST/my_work/scripts/3_entrainement/experience_anomalies.py").read().split("E.STD_SSH = S")[0]
ns = {"__name__": "fig"}; exec(compile(SRC, "experience_anomalies.py", "exec"), ns)
te = ns["te"]; R = "/home/nora/projects/NeurOST/my_work"; L, N = 960e3, 128
P = pd.read_parquet(f"{R}/runs/experience_anomalies/points_test.parquet"); P = P[P.exemple == I]

rn, c, rk = te.brut(I); e = te.ds.entrees[I].astype(np.float64)
r_, c_ = np.nonzero(e); xn = -L / 2 + (c_ + .5) * L / N; yn = -L / 2 + (N - 1 - r_ + .5) * L / N
vn, rnn = e[r_, c_], rn[r_, c_]
m0 = np.array([xn.mean(), yn.mean()]); u = np.linalg.svd(np.c_[xn, yn] - m0, full_matrices=False)[2][0]
if u[1] < 0: u = -u                                                       # s croissant vers le nord
v = np.array([u[1], -u[0]])                                               # direction en travers (à droite de u)
sn, dn = (np.c_[xn, yn] - m0) @ u / 1e3, (np.c_[xn, yn] - m0) @ v / 1e3
o = np.argsort(sn); sn, dn, vn, rnn = sn[o], dn[o], vn[o], rnn[o]
sk, dk = (c[:, :2] - m0) @ u / 1e3, (c[:, :2] - m0) @ v / 1e3
karin = c[:, 2]; ref = karin - rk
A = np.interp(sk, sn, vn)                                                 # (a) nadir recopié en travers
B = ref + np.interp(sk, sn, rnn)                                          # (b) carte + écart recopié en travers
NET = ref + P.g0.values                                                   # réseau : carte + anomalie apprise (graine 0)
date = pd.to_datetime(te.ds.meta.t_debut.iat[I], format="mixed").strftime("%d/%m/%Y")

plt.rcParams.update({"font.size": 12, "axes.titleweight": "bold", "axes.titlecolor": "#0B3954"})
fig = plt.figure(figsize=(17.5, 12.5), layout="constrained")
gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, .08])
vmin, vmax = np.nanpercentile(karin, 1), np.nanpercentile(karin, 99)
rms = lambda x: 100 * np.sqrt(np.nanmean((x - karin) ** 2))
haut = [("KaRIn (la vérité)", karin, None), ("Référence\n(carte 2 sats + SST)", ref, rms(ref)),
        ("Nadir étendu\nnadir recopié en travers", A, rms(A)), ("Réseau\ncarte + anomalie apprise", NET, rms(NET))]
ms = 7.5 * 1.0
smin, smax = sk.min() - 10, sk.max() + 10
from scipy.interpolate import griddata
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates
# positions en longitude / latitude (grille du patch d'évaluation, comme extraire_reference.py)
G = np.load("/home/nora/projects/NeurOST/input_data/coord_grids_gulfstream.npy")[23]
def ll(x, y):
    px, py = (x + L / 2) * (N - 1) / L, (L / 2 - y) * (N - 1) / L
    return [map_coordinates(G[..., k], [py, px], order=1, mode="nearest") for k in (0, 1)]
lok, lak = ll(c[:, 0], c[:, 1]); lon_n, lat_n = ll(xn[o], yn[o])
CO = np.cos(np.deg2rad(lak.mean()))
# grille régulière lon/lat (affichage seulement) ; vide à plus de 6 km d'une case KaRIn
GLO, GLA = np.meshgrid(np.arange(lok.min() - .1, lok.max() + .1, .02), np.arange(lak.min() - .1, lak.max() + .1, .02))
loin = cKDTree(np.c_[lok * CO, lak] * 111.2).query(np.c_[GLO.ravel() * CO, GLA.ravel()] * 111.2)[0].reshape(GLO.shape) > 6
def panneau(ax, val, cmap, vmin, vmax, titre):
    g = griddata(np.c_[lok, lak], val, (GLO, GLA), method="linear"); g[loin] = np.nan
    sc = ax.pcolormesh(GLO, GLA, g, cmap=cmap, vmin=vmin, vmax=vmax, shading="nearest", rasterized=True)
    ax.plot(lon_n, lat_n, "k.", ms=2.5)
    ax.set_aspect(1 / CO); ax.set_title(titre, loc="left", fontsize=12.5); ax.set_xlabel("longitude (°)")
    return sc
for k, (t, val, r) in enumerate(haut):
    ax = fig.add_subplot(gs[0, k]); sc = panneau(ax, val, "RdBu_r", vmin, vmax, t + (f"\nRMSE {r:.2f} cm" if r is not None else "\n "))
    if k == 0: ax.set_ylabel("latitude (°)")
fig.colorbar(sc, cax=fig.add_subplot(gs[0, 4]), label="SSH (m)")
ee = 0.12
for k, (t, val) in enumerate([("Erreur référence", ref), ("Erreur nadir étendu", A), ("Erreur réseau", NET)]):
    ax = fig.add_subplot(gs[1, k + 1]); sc2 = panneau(ax, val - karin, "PuOr_r", -ee, ee, t + "  (− KaRIn)")
fig.colorbar(sc2, cax=fig.add_subplot(gs[1, 4]), label="erreur (m)")

# profil en travers de la trace, à l'endroit où KaRIn varie le plus en travers
pas = np.arange(smin + 20, smax - 20, 7.5)
var = [np.nanstd(karin[np.abs(sk - s0) < 3.75]) if (np.abs(sk - s0) < 3.75).sum() > 10 else 0 for s0 in pas]
s0 = pas[int(np.argmax(var))]; m = np.abs(sk - s0) < 3.75; o2 = np.argsort(dk[m])
ax = fig.add_subplot(gs[1, 0])
for val, lab, col, ls, lw in [(karin, "KaRIn", "k", "-", 3), (ref, "référence", "#14232E", ":", 2.2), (A, "nadir étendu", "#9a9a9a", "--", 2.2), (NET, "réseau", "#257de0", "-", 2.2)]:
    ax.plot(dk[m][o2], val[m][o2], ls, color=col, lw=lw, label=lab, marker="o" if lab == "KaRIn" else None, ms=3)
j = np.argmin(np.abs(sn - s0)); ax.plot(0, vn[j], "k*", ms=16, label="nadir")
ax.axvline(0, color="k", lw=.6, ls=":"); ax.set_xlabel("en travers (km)"); ax.set_ylabel("SSH (m)"); ax.grid(alpha=.3)
ax.set_title(f"Profil en travers à s = {s0:.0f} km", loc="left", fontsize=12.5); ax.legend(fontsize=10.5)
p1, p2 = m0 + s0 * 1e3 * u - 66e3 * v, m0 + s0 * 1e3 * u + 66e3 * v      # segment du profil, en m dans le patch
lo_p, la_p = ll(np.array([p1[0], p2[0]]), np.array([p1[1], p2[1]]))
for a in [fig.axes[i] for i in (0, 1, 2, 3, 5, 6, 7)]: a.plot(lo_p, la_p, "m-", lw=2)
fig.suptitle(f"Gulf Stream, passage de test du {date} · points noirs : cases nadir · ligne magenta : profil (ouest à gauche, est à droite)\n"
             "Cases de 7,5 km interpolées pour l'affichage ; RMSE calculées sur les cases", x=.01, ha="left", fontsize=13, color="#4F5F6A")
fig.savefig(f"{R}/figures/13_apprentissage_anomalies/nadir_etendu_cartes.png", dpi=140)
print(date, "s0", s0)
