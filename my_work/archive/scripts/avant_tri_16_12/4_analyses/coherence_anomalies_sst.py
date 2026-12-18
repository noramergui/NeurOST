"""Cohérence spectrale entre la SST et la SSH, le long des colonnes de la fauchée SWOT (Gulf Stream, 96 passages de test).
Question : la SST contient-elle de l'information sur ce que la référence rate (anomalie = KaRIn − référence), et à quelles échelles ?
Méthode des colonnes de psd_anomalies_distance.py : colonnes SWOT à ±10…60 km (ssh_corr, boîte du Gulf Stream), référence lue dans la carte
du jour (extraire_colonne), SST MUR du jour (0,05°, input_data/mur_coarse_zarrs) en bilinéaire aux points de la colonne ;
trous communs ; segments de 200 points à 2 km, pas de 50. Pour chaque segment : densités spectrales (fenêtre de Hann, tendance linéaire
retirée), puis cohérence = |Σ Pxy|² / (Σ Pxx · Σ Pyy) sur tous les segments d'un groupe de distances.
Trois paires : SST / SSH KaRIn, SST / référence, SST / anomalie (KaRIn − référence).
Seuil de cohérence nulle (95 %) : 1 − 0,05^(1/(n−1)), n = nombre de segments / 4 (segments chevauchants : prudence).
Sorties : my_work/donnees/analyses/anomalies/coherence_sst.npz, my_work/figures/13_apprentissage_anomalies/coherence_anomalies_sst.png
Argument facultatif : "l3s" = SST L3S ODYSSEA (CMEMS 010_010) au lieu de MUR -> sorties suffixées _l3s.
Lancer depuis la racine du projet."""
import glob, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd, scipy.signal, xarray as xr
R = "/home/nora/projects/NeurOST"; sys.path += [R, f"{R}/src", *[f"{R}/my_work/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
SOURCE = sys.argv[1] if len(sys.argv) > 1 else "mur"            # "mur" (L4 0,05°, défaut) ou "l3s" (ODYSSEA L3S infrarouge 0,1°, sans interpolation)
NSEG = int(sys.argv[2]) if len(sys.argv) > 2 else None          # longueur des segments en points de 2 km (défaut : NPT = 200)
sys.argv = sys.argv[:1]
from analyses_neurost_swot import ouvrir_swot, extraire_colonne, decouper_segments, COLONNES, NPT, PAS
import outils_entrainement as E
te = E.jeux_anomalies("gulf_stream")[2]      # exemples de test
NPT, PAS = (NSEG, NSEG // 4) if NSEG else (NPT, PAS)
OUT = f"{R}/my_work/donnees/analyses/anomalies"; os.makedirs(OUT, exist_ok=True); FIG = f"{R}/my_work/figures/13_apprentissage_anomalies"
BOITE = (-65, -55, 34, 42); MUR = f"{R}/input_data/mur_coarse_zarrs"
L3S = "/data1/data/obs/level3/SST_GLO_SST_L3S_NRT_OBSERVATIONS_010_010/cmems_obs-sst_glo_phy_l3s_pir_P1D-m_202311"
SUF, NOM_SST = ("", "SST MUR") if SOURCE == "mur" else ("_l3s", "SST L3S ODYSSEA (0,1°, qualité ≥ 4)")
SUF += f"_seg{2 * NPT}km" if NSEG else ""


def lire_sst(jour, source=SOURCE):
    if source == "mur":
        return xr.open_zarr(f"{MUR}/{jour:%Y%m%d}.zarr").analysed_sst.isel(time=0).sel(lat=slice(32, 44), lon=slice(-67, -53)).load()
    d = xr.open_dataset(glob.glob(f"{L3S}/{jour:%Y/%m}/{jour:%Y%m%d}*.nc")[0]).isel(time=0).sel(lat=slice(32, 44), lon=slice(-67, -53))
    return d.sea_surface_temperature.where(d.quality_level >= 4).load()   # pas d'interpolation : les nuages restent des trous
REFD = f"{R}/predictions/merged_products/NeurOST_SSH-SST_GS_swon_s6lr_test"
GROUPES = {"10–20 km": (10, 20), "30–40 km": (30, 40), "50–60 km": (50, 60)}
PAIRES = {"ssh": "SSH KaRIn", "reference": "Référence", "anomalie": "Anomalie : KaRIn − référence"}

seg = {g: {k: [] for k in ("sst", "sst_mur", *PAIRES)} for g in GROUPES}
dates = pd.to_datetime(te.ds.meta.t_debut, format="mixed")
for i in range(len(te)):
    ref = xr.open_dataset(sorted(glob.glob(f"{REFD}/*_{dates.iat[i]:%Y%m%d}_*.nc"))[-1]).isel(time=0).load()
    sst = lire_sst(dates.iat[i]); mur = lire_sst(dates.iat[i], "mur") if SOURCE != "mur" else sst   # en L3S : MUR aussi, sur les mêmes points
    ds = ouvrir_swot(te.ds.meta.fichier.iat[i]); ctd = ds.cross_track_distance.values
    for cible in COLONNES:
        j = np.nanargmin(np.abs(ctd - cible))
        if np.abs(ctd[j] - cible) > 1.0: continue
        g = [k for k, (a, b) in GROUPES.items() if a <= abs(cible) <= b]
        if not g: continue
        s, r = extraire_colonne(ds, ref, j, BOITE)
        lon, lat = (ds.longitude.values[:, j] + 180) % 360 - 180, ds.latitude.values[:, j]
        t, tm = [x.interp(lon=xr.DataArray(lon, dims="p"), lat=xr.DataArray(lat, dims="p")).values for x in (sst, mur)]
        com = np.isfinite(s) & np.isfinite(r) & np.isfinite(t) & np.isfinite(tm)
        s, r, t, tm = [np.where(com, a, np.nan) for a in (s, r, t, tm)]
        a, b = decouper_segments(s, r, NPT, PAS); _, c = decouper_segments(s, t, NPT, PAS); _, cm = decouper_segments(s, tm, NPT, PAS)   # mêmes trous -> mêmes segments
        seg[g[0]]["ssh"] += a; seg[g[0]]["reference"] += b; seg[g[0]]["sst"] += c; seg[g[0]]["sst_mur"] += cm
        seg[g[0]]["anomalie"] += [x - y for x, y in zip(a, b)]
    ds.close()
seg = {g: {k: np.array(v) for k, v in d.items()} for g, d in seg.items()}
np.savez(f"{OUT}/coherence_sst{SUF}.npz", **{f"{g}|{k}": v for g, d in seg.items() for k, v in d.items()})


def spectres(X, Y):
    """Densités croisées sommées sur les segments (Hann, tendance linéaire retirée), pas 2 km."""
    k, pxy = scipy.signal.csd(X, Y, fs=1 / 2.0, nperseg=NPT, noverlap=0, detrend="linear", axis=-1)
    _, pxx = scipy.signal.welch(X, fs=1 / 2.0, nperseg=NPT, noverlap=0, detrend="linear", axis=-1)
    _, pyy = scipy.signal.welch(Y, fs=1 / 2.0, nperseg=NPT, noverlap=0, detrend="linear", axis=-1)
    return k[1:], pxy.sum(0)[1:], pxx.sum(0)[1:], pyy.sum(0)[1:]


plt.rcParams.update({"font.size": 14, "axes.titleweight": "bold", "axes.titlecolor": "#0B3954"})
fig, ax = plt.subplots(1, 3, figsize=(19, 6.5), layout="constrained", sharey=True)
COUL = {"ssh": "#14232E", "reference": "#8A9BA8", "anomalie": "#257de0"}
for c, (g, d) in enumerate(seg.items()):
    n = len(d["sst"]); seuil = 1 - .05 ** (1 / (n / 4 - 1))
    COMB = [("sst", p, lab, "-") for p, lab in PAIRES.items()] if SOURCE == "mur" else \
           [(t, p, f"{'L3S' if t == 'sst' else 'MUR'} / {PAIRES[p]}", "-" if t == "sst" else "--") for p in ("ssh", "anomalie") for t in ("sst", "sst_mur")]
    for t, p, lab, ls in COMB:
        k, pxy, pxx, pyy = spectres(d[t], d[p]); coh = np.abs(pxy) ** 2 / (pxx * pyy)
        ax[c].semilogx(k, coh, color=COUL[p], ls=ls, lw=2.6 if p == "anomalie" else 2, label=lab if SOURCE != "mur" else f"SST / {lab}")
        print(g, t, p, "cohérence à 300/200/150/100/70/50/30 km", [round(float(np.interp(1 / z, k, coh)), 2) for z in (300, 200, 150, 100, 70, 50, 30)], "|", n, "segments")
    ax[c].axhline(seuil, color="k", ls=":", label=f"seuil 95 % de cohérence nulle ({seuil:.2f})")
    ax[c].axvspan(1 / 20, k.max(), color="gray", alpha=.12); ax[c].grid(alpha=.3, which="both"); ax[c].set_ylim(0, 1)
    ax[c].set_title(f"Colonnes à {g} du nadir\n({n} segments)", loc="left"); ax[c].set_xlabel("Nombre d'onde (cycles/km)")
    ax[c].secondary_xaxis("top", functions=(lambda z: 1 / np.maximum(z, 1e-9), lambda z: 1 / np.maximum(z, 1e-9))).set_xlabel("Longueur d'onde (km)")
ax[0].set_ylabel("Cohérence au carré"); ax[0].legend(fontsize=12, loc="upper right")
fig.suptitle(f"Cohérence spectrale {NOM_SST} / SSH le long des colonnes de la fauchée · Gulf Stream, 96 passages de test · segments de {2 * NPT} km · gris : < 20 km"
             + ("\nMUR (tirets) sur exactement les mêmes segments que L3S (sans nuages)" if SOURCE != "mur" else ""),
             x=.01, ha="left", fontsize=13, color="#4F5F6A")
fig.savefig(f"{FIG}/coherence_anomalies_sst{SUF}.png", dpi=160)
