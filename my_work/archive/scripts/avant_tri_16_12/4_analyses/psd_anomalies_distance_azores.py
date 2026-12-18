"""AÇORES (copie de psd_anomalies_distance.py) : PSD selon la distance au nadir, SWOT, référence, référence + anomalie apprise (experience_2_nadirs.py acores --cible anomalies, graine 0), 92 passages de test.
Méthode de psd_neurost_swot.ipynb / psd_single_multi.py : colonnes SWOT à ±10…60 km (ssh_corr, boîte des Açores), référence lue dans la
carte du jour (extraire_colonne), anomalie lue en bilinéaire dans la sortie 128 x 128 du réseau ; trous communs ; segments de 200 points à 2 km,
pas de 50 ; Welch. Groupes : 10–20, 30–40, 50–60 km (les deux côtés).
Sorties : my_work/donnees/analyses/anomalies/psd_distance_acores.npz, my_work/figures/13_apprentissage_anomalies/acores_psd_selon_distance.png
Lancer depuis la racine du projet."""
import glob, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd, scipy.signal, torch, xarray as xr
from scipy.ndimage import map_coordinates
R = "/home/nora/projects/NeurOST"; sys.path += [R, f"{R}/src", *[f"{R}/my_work/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
from src.interp_utils import ll2xyz, transformer_ll2xyz
from analyses_neurost_swot import ouvrir_swot, extraire_colonne, decouper_segments, COLONNES, NPT, PAS
import outils_entrainement as E
_, _, te, S = E.jeux_anomalies("acores")      # exemples de test et échelle de normalisation
OUT = f"{R}/my_work/donnees/analyses/anomalies"; os.makedirs(OUT, exist_ok=True); FIG = f"{R}/my_work/figures/13_apprentissage_anomalies"
BOITE = (-33, -24, 29, 37); L, N = 960e3, 128; G = np.load(f"{R}/my_work/donnees/coord_grids_Azo_single.npy")[0]; LON0, LAT0 = G[63:65, 63:65, 0].mean(), G[63:65, 63:65, 1].mean()
REFD = f"{R}/predictions/merged_products/NeurOST_SSH-SST_Azo_swon_s6lr_test"
GROUPES = {"10–20 km": (10, 20), "30–40 km": (30, 40), "50–60 km": (50, 60)}


def aux_points(carte, lon, lat):          # comme psd_single_multi.py
    x, y, z = ll2xyz(lat, (lon - LON0 + 180) % 360 - 180, 0, LAT0, 0, 0, transformer_ll2xyz)
    d = (z > -1e6) & (np.abs(x) < L / 2) & (np.abs(y) < L / 2) & np.isfinite(lon) & np.isfinite(lat); v = np.full(lon.shape, np.nan)
    v[d] = map_coordinates(carte, [(L / 2 - y[d]) * (N - 1) / L, (x[d] + L / 2) * (N - 1) / L], order=1, mode="nearest"); return v


m = E.modele("ssh"); m.load_state_dict(torch.load(f"{R}/my_work/runs/experience_anomalies_azores/poids_anomalies_azo_g0.pt")); m.eval()
seg = {g: {"swot": [], "reference": [], "anomalie": []} for g in GROUPES}
dates = pd.to_datetime(te.ds.meta.t_debut, format="mixed")
for i in range(len(te)):
    x, _ = te[i]
    with torch.no_grad(): anomalie = m(x[None].cuda())[0, E.J, 0].cpu().numpy() * S
    ref = xr.open_dataset(sorted(glob.glob(f"{REFD}/*_{dates.iat[i]:%Y%m%d}_*.nc"))[-1]).isel(time=0).load()
    ds = ouvrir_swot(te.ds.meta.fichier.iat[i]); ctd = ds.cross_track_distance.values
    for cible in COLONNES:
        j = np.nanargmin(np.abs(ctd - cible))
        if np.abs(ctd[j] - cible) > 1.0: continue
        g = [k for k, (a, b) in GROUPES.items() if a <= abs(cible) <= b]
        if not g: continue
        s, r = extraire_colonne(ds, ref, j, BOITE)
        lon = (ds.longitude.values[:, j] + 180) % 360 - 180
        f = r + np.where(np.isfinite(s), aux_points(anomalie, lon, ds.latitude.values[:, j]), np.nan)
        com = np.isfinite(s) & np.isfinite(r) & np.isfinite(f); s, r, f = [np.where(com, a, np.nan) for a in (s, r, f)]
        for nom, col in (("reference", r), ("anomalie", f)):
            a, b = decouper_segments(s, col, NPT, PAS)
            if nom == "reference": seg[g[0]]["swot"].extend(a)
            seg[g[0]][nom].extend(b)
    ds.close()
np.savez(f"{OUT}/psd_distance_acores.npz", **{f"{g}|{k}": np.array(v) for g, d in seg.items() for k, v in d.items()})


def psd(s):
    k, p = scipy.signal.welch(np.asarray(s).flatten(), fs=1 / 2.0, nperseg=NPT, scaling="density", noverlap=0); return k[1:], p[1:]
def lam(k, sc):
    w = np.where(sc < .5)[0]
    if len(w) == 0 or w[0] == 0: return np.nan
    i = w[0]; f = (sc[i - 1] - .5) / (sc[i - 1] - sc[i]); return 1 / (k[i - 1] + f * (k[i] - k[i - 1]))


plt.rcParams.update({"font.size": 14, "axes.titleweight": "bold", "axes.titlecolor": "#0B3954"})
fig, ax = plt.subplots(2, 3, figsize=(19, 10), layout="constrained", sharex=True)
for c, (g, d) in enumerate(seg.items()):
    k, pw = psd(d["swot"]); ax[0, c].loglog(k, pw, "k:", lw=2.5, label="SWOT KaRIn")
    for nom, col, lab in (("reference", "#14232E", "Référence"), ("anomalie", "#257de0", "Fine-tuning anomalies")):
        _, pm = psd(d[nom]); _, pe = psd(np.array(d[nom]) - np.array(d["swot"])); sc = 1 - pe / pw; l = lam(k, sc)
        ax[0, c].loglog(k, pm, color=col, lw=2.3, label=lab); ax[1, c].semilogx(k, sc, color=col, lw=2.3, label=f"{lab} : λx {l:.0f} km")
        print(g, nom, f"λx {l:.0f} km | score à 300/200/150/100/70/50 km", [round(float(np.interp(1 / z, k, sc)), 2) for z in (300, 200, 150, 100, 70, 50)], "|", len(d["swot"]), "segments")
    ax[1, c].axhline(.5, color="k", ls=":"); ax[1, c].set_ylim(0, 1); ax[0, c].set_title(f"Colonnes à {g} du nadir", loc="left"); ax[1, c].legend(fontsize=12, loc="upper right")
    for r in (0, 1): ax[r, c].axvspan(1 / 20, k.max(), color="gray", alpha=.12); ax[r, c].grid(alpha=.3, which="both")
    ax[1, c].set_xlabel("Nombre d'onde (cycles/km)"); ax[0, c].secondary_xaxis("top", functions=(lambda z: 1 / np.maximum(z, 1e-9), lambda z: 1 / np.maximum(z, 1e-9))).set_xlabel("Longueur d'onde (km)")
ax[0, 0].set_ylabel("PSD (m² / (cycles/km))"); ax[1, 0].set_ylabel("Score : 1 − PSD(erreur) / PSD(SWOT)"); ax[0, 0].legend(fontsize=12, loc="lower left")
fig.suptitle("Açores, 92 passages de test", x=.01, ha="left", fontsize=13, color="#4F5F6A")
fig.savefig(f"{FIG}/acores_psd_selon_distance.png", dpi=160)
