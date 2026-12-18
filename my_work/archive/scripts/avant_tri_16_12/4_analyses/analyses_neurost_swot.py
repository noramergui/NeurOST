"""Analyses préliminaires refaites : NeurOST (cartes fusionnées) comparé à SWOT KaRIn sous la fauchée, 2024.

Reconstructions utilisées (my_work/archive/scripts/2_reference/lancer_neurost_swon_1jour.sh) : SEULEMENT le nadir SWOT (swon) du jour
de la carte, et pour les runs SST la SST du jour seulement. Les autres altimètres sont tous retirés.

Zones : Gulf Stream 65°W-55°W, 34°N-42°N ; Açores 33°W-24°W, 29°N-37°N.
Sorties :
  my_work/donnees/analyses/rmse/RMSE_swon1j_<zone>_2024.csv     RMSE journalière (m), SSH seule et SSH + SST
  my_work/donnees/analyses/psd_swon1j_<zone>_2024.npz             segments le long de la fauchée (pour les PSD)
  my_work/figures/archive/deux_fauchees_par_jour/                           toutes les figures
Lancer depuis la racine du projet :
  python my_work/scripts/4_analyses/analyses_neurost_swot.py calcul     (long : lit tous les fichiers SWOT de 2024)
  python my_work/scripts/4_analyses/analyses_neurost_swot.py figures
"""
import glob
import os
import re
import sys
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
import pandas as pd
import xarray as xr

R = "/home/nora/projects/NeurOST"
SWOT = "/data1/data/obs/level3/SWOT/V-3"
NST = f"{R}/predictions/merged_products"
FIG = f"{R}/my_work/figures/archive/deux_fauchees_par_jour"
OUT = f"{R}/my_work/donnees/analyses"
os.makedirs(FIG, exist_ok=True); os.makedirs(f"{OUT}/rmse", exist_ok=True)
ZONES = {"GS": (-65, -55, 34, 42), "Azo": (-33, -24, 29, 37)}
NOMS = {"GS": "Gulf Stream", "Azo": "Açores"}
MODELES = {"SSH seule": "NeurOST_SSH_{z}_swon1j_2024", "SSH + SST": "NeurOST_SSH-SST_{z}_swon1j_2024"}
JOURS = pd.date_range("2024-01-01", "2024-12-31")
# PSD : colonnes de la fauchée tous les 10 km de chaque côté du nadir, segments de 400 km (200 points à 2 km)
COLONNES = [-60, -50, -40, -30, -20, -10, 10, 20, 30, 40, 50, 60]
NPT, PAS, DX = 200, 50, 2.0


def indexer(dossier, motif):
    idx = defaultdict(list)
    for f in glob.glob(os.path.join(dossier, "*.nc")):
        m = re.search(motif, os.path.basename(f))
        if m:
            idx[m.group(1)].append(f)
    return idx


SWOT_IDX = indexer(SWOT, r"_(\d{8})T")


def ssh_swot(ds):
    # SSH SWOT corrigée des erreurs de grande longueur d'onde (comme pour le fine-tuning)
    return (ds.ssha_unfiltered - ds.LongWavelenghtError_cnst_swot_karin - ds.LongWavelenghtError_lin_swot_karin).values


def segments(a, b):
    # Morceaux continus valides des deux séries, découpés en segments de NPT points (fenêtre glissante de PAS).
    ok = np.isfinite(a) & np.isfinite(b)
    sa, sb, i, n = [], [], 0, len(ok)
    while i < n:
        if not ok[i]:
            i += 1; continue
        j = i
        while j < n and ok[j]:
            j += 1
        for i0 in range(i, j - NPT + 1, PAS):
            sa.append(a[i0:i0 + NPT]); sb.append(b[i0:i0 + NPT])
        i = j
    return sa, sb


# ---------------------------------------------------------------------------------------------------------------
# Fonctions reprises TELLES QUELLES de my_work/notebooks/analyses/psd_neurost_swot.ipynb (PSD) et
# comparaison_swot.ipynb (RMSE) ; seule différence : la boîte est passée en argument au lieu d'être globale.
# ---------------------------------------------------------------------------------------------------------------
def ouvrir_swot(f):
    # ouvre un fichier SWOT et ajoute la variable ssh_corr
    ds = xr.open_dataset(f)
    ds['ssh_corr'] = (ds['ssha_unfiltered']
                      - ds['LongWavelenghtError_cnst_swot_karin']
                      - ds['LongWavelenghtError_lin_swot_karin'])
    return ds


def extraire_colonne(ds, nst, j, boite):
    # Important : on ne supprime pas les points, on met NaN.
    # Sinon on colle des points éloignés et la PSD est faussée.
    lon_min, lon_max, lat_min, lat_max = boite
    lat_col = ds.latitude.values[:, j]
    lon_col = ds.longitude.values[:, j]
    lon_col = (lon_col + 180) % 360 - 180       # passage en [-180, 180]
    ssh_col = ds['ssh_corr'].values[:, j]

    in_box = (lon_col >= lon_min) & (lon_col <= lon_max) & (lat_col >= lat_min) & (lat_col <= lat_max)
    ssh_col = np.where(in_box, ssh_col, np.nan)

    # interpolation point par point (NeurOST est en [0, 360])
    lon_interp = xr.DataArray(lon_col % 360, dims="points")
    lat_interp = xr.DataArray(lat_col, dims="points")
    nst_col = nst.sla.interp(longitude=lon_interp, latitude=lat_interp).values
    nst_col = np.where(np.isfinite(ssh_col), nst_col, np.nan)

    return ssh_col, nst_col


def decouper_segments(ssh, nst, npt, pas):
    """
    Découpe deux séries 1D (mêmes points) en segments de npt points sans NaN.
    Renvoie deux listes de tableaux de taille npt.
    """
    valide = np.isfinite(ssh) & np.isfinite(nst)

    # a) repérer les morceaux continus de points valides
    morceaux = []          # liste de (debut, fin), fin exclue
    debut = None
    for i in range(len(valide)):
        if valide[i] and debut is None:
            debut = i                          # début d'un morceau
        if not valide[i] and debut is not None:
            morceaux.append((debut, i))        # fin d'un morceau
            debut = None
    if debut is not None:                      # morceau qui va jusqu'au bout
        morceaux.append((debut, len(valide)))

    # b) fenêtre glissante dans chaque morceau
    segments_ssh = []
    segments_nst = []
    for debut, fin in morceaux:
        if fin - debut < npt:                  # morceau trop court
            continue
        for i0 in range(debut, fin - npt + 1, pas):
            segments_ssh.append(ssh[i0:i0+npt])
            segments_nst.append(nst[i0:i0+npt])

    return segments_ssh, segments_nst


def segments_du_jour(fichiers_swot, nst_sst, nst_ssh, npt, pas, boite):
    """
    Renvoie les segments SWOT, NeurOST SSH+SST et NeurOST SSH seul
    pour tous les fichiers SWOT d'un jour.
    """
    lon_min, lon_max, lat_min, lat_max = boite
    seg_swot = []
    seg_sst = []
    seg_ssh = []

    for f in fichiers_swot:
        ds = ouvrir_swot(f)

        # on saute les passes qui ne traversent pas la boîte
        lon = (ds.longitude.values + 180) % 360 - 180
        lat = ds.latitude.values
        if not ((lon >= lon_min) & (lon <= lon_max) & (lat >= lat_min) & (lat <= lat_max)).any():
            ds.close()
            continue

        ctd = ds.cross_track_distance.values

        for cible in COLONNES:
            j = np.nanargmin(np.abs(ctd - cible))     # nanargmin : ctd contient des NaN
            if np.abs(ctd[j] - cible) > 1.0:          # la colonne n'existe pas
                continue

            # extraire_colonne renvoie le même ssh_col les deux fois
            ssh_col, nst_col_sst = extraire_colonne(ds, nst_sst, j, boite)
            ssh_col, nst_col_ssh = extraire_colonne(ds, nst_ssh, j, boite)

            # trous communs : mêmes segments SWOT pour les deux configurations
            commun = np.isfinite(nst_col_sst) & np.isfinite(nst_col_ssh)
            ssh_col = np.where(commun, ssh_col, np.nan)

            # les segments SWOT des deux appels sont identiques, on n'en garde qu'un
            s_swot, s_sst = decouper_segments(ssh_col, nst_col_sst, npt, pas)
            _,      s_ssh = decouper_segments(ssh_col, nst_col_ssh, npt, pas)

            seg_swot.extend(s_swot)
            seg_sst.extend(s_sst)
            seg_ssh.extend(s_ssh)

        ds.close()

    return seg_swot, seg_sst, seg_ssh


def rmse_du_jour(fichiers_swot, cartes, boite):
    """Comme calcul_rmse de comparaison_swot.ipynb : pour chaque carte, somme des carrés et nombre de points
    sur tous les fichiers SWOT du jour (boîte stricte, points SWOT valides, chaque carte avec ses propres points valides)."""
    lon_min, lon_max, lat_min, lat_max = boite
    somme = {nom: 0.0 for nom in cartes}
    compte = {nom: 0 for nom in cartes}
    for f in fichiers_swot:
        with xr.open_dataset(f) as ds:
            ds['ssh_corr'] = (ds['ssha_unfiltered']
                              - ds['LongWavelenghtError_cnst_swot_karin']
                              - ds['LongWavelenghtError_lin_swot_karin'])
            lon = ds.longitude.values
            lat = ds.latitude.values
            swot = ds['ssh_corr'].values
            lon_norm = (lon + 180) % 360 - 180
            mask = (lon_norm > lon_min) & (lon_norm < lon_max) & (lat > lat_min) & (lat < lat_max) & np.isfinite(swot)
            if not mask.any():
                continue
            lon_interp = xr.DataArray(lon[mask] % 360, dims="points")
            lat_interp = xr.DataArray(lat[mask], dims="points")
            for nom, nst in cartes.items():
                nn = nst.sla.interp(longitude=lon_interp, latitude=lat_interp).values
                diff = nn - swot[mask]
                valid = np.isfinite(diff)
                somme[nom] += np.sum(diff[valid] ** 2)
                compte[nom] += valid.sum()
    return somme, compte


def un_jour(args):
    """RMSE du jour et segments PSD, pour une zone (méthodes des notebooks d'origine). None si pas de carte."""
    zone, jour = args
    boite = ZONES[zone]
    d = jour.strftime("%Y%m%d")
    cartes = {}
    for nom, motif in MODELES.items():
        f = sorted(glob.glob(f"{NST}/{motif.format(z=zone)}/*_{d}_*.nc"))
        if not f:
            return None
        cartes[nom] = xr.open_dataset(f[-1]).isel(time=0).load()      # carte complète, comme dans les notebooks
    fichiers = sorted(SWOT_IDX.get(d, []))
    somme, compte = rmse_du_jour(fichiers, cartes, boite)
    s_swot, s_sst, s_ssh = segments_du_jour(fichiers, cartes["SSH + SST"], cartes["SSH seule"], NPT, PAS, boite)
    seg = {"SWOT": s_swot, "SSH seule": s_ssh, "SSH + SST": s_sst}
    ligne = {"date": jour, "n": int(compte["SSH seule"])}
    for nom in cartes:
        ligne[nom] = np.sqrt(somme[nom] / compte[nom]) if compte[nom] > 0 else np.nan
    return ligne, seg


def calcul():
    for zone in ZONES:
        with Pool(16) as pool:
            res = pool.map(un_jour, [(zone, j) for j in JOURS])
        lignes = [r[0] for r in res if r is not None]
        df = pd.DataFrame(lignes)
        df.to_csv(f"{OUT}/rmse/RMSE_swon1j_{zone}_2024.csv", index=False)
        seg = {k: [] for k in ["SWOT", "SSH seule", "SSH + SST"]}
        for r in res:
            if r is not None:
                for k in seg:
                    seg[k] += r[1][k]
        np.savez(f"{OUT}/psd_swon1j_{zone}_2024.npz", swot=np.array(seg["SWOT"]), ssh=np.array(seg["SSH seule"]),
                 sst=np.array(seg["SSH + SST"]))
        print(zone, len(df), "jours avec cartes,", int((df.n > 0).sum()), "avec fauchée,", len(seg["SWOT"]), "segments", flush=True)


# ---------------------------------------------------------------- figures
def figures():
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import scipy.signal
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    COUL = {"SSH seule": "#0B3954", "SSH + SST": "#E07A1F"}
    fr = lambda v: f"{v:.2f}".replace(".", ",")

    # 1) séries temporelles de RMSE
    fig, axs = plt.subplots(2, 1, figsize=(14, 8), constrained_layout=True)
    for ax, zone in zip(axs, ZONES):
        df = pd.read_csv(f"{OUT}/rmse/RMSE_swon1j_{zone}_2024.csv", parse_dates=["date"])
        df = df[df.n > 0]
        for nom, col in COUL.items():
            m = 100 * df[nom].mean()
            ax.plot(df.date, 100 * df[nom], "o-", ms=2.5, lw=0.8, color=col, alpha=0.8, label=f"{nom} (moyenne {fr(m)} cm)")
            ax.axhline(m, color=col, ls="--", lw=1.2)
        ax.set_title(f"{NOMS[zone]} 2024 : RMSE NeurOST − SWOT KaRIn sous la fauchée (entrée : nadir SWOT du jour)", loc="left")
        ax.set_ylabel("RMSE (cm)"); ax.grid(alpha=0.3); ax.legend(loc="upper right")
    fig.savefig(f"{FIG}/rmse_timeseries_2024.png", dpi=150); plt.close(fig)

    # 2) PSD et score spectral, une figure par zone
    def psd(segments):
        # comme psd_neurost_swot.ipynb : segments de NPT points mis bout à bout, une fenêtre de Welch = un segment
        # (fenêtre de Hann, moyenne retirée par segment, densité spectrale), on retire k = 0
        signal = np.asarray(segments).flatten()
        k, p = scipy.signal.welch(signal, fs=1.0 / DX, nperseg=NPT, scaling="density", noverlap=0)
        return k[1:], p[1:]

    def resolution(k, score):
        # comme psd_neurost_swot.ipynb : longueur d'onde du premier passage du score sous 0,5 (interpolé en k)
        sous = np.where(score < 0.5)[0]
        if len(sous) == 0 or sous[0] == 0:
            return np.nan
        i = sous[0]
        fraction = (score[i - 1] - 0.5) / (score[i - 1] - score[i])
        return 1 / (k[i - 1] + fraction * (k[i] - k[i - 1]))

    for zone in ZONES:
        z = np.load(f"{OUT}/psd_swon1j_{zone}_2024.npz")
        k, p_ref = psd(z["swot"])
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)
        a1.loglog(1 / k, p_ref, color="k", lw=2, label="SWOT KaRIn")
        for nom, cle in [("SSH seule", "ssh"), ("SSH + SST", "sst")]:
            _, p = psd(z[cle])
            _, pe = psd(z[cle] - z["swot"])
            sc = 1 - pe / p_ref
            r = resolution(k, sc)
            a1.loglog(1 / k, p, color=COUL[nom], lw=2, label=f"NeurOST {nom}")
            a1.loglog(1 / k, pe, color=COUL[nom], lw=1.2, ls="--", label=f"erreur {nom}")
            txt = f"{r:.0f} km" if np.isfinite(r) else "> 400 km (score < 0,5 partout)"
            a2.semilogx(1 / k, sc, color=COUL[nom], lw=2, label=f"{nom} : résolution effective {txt}")
            if np.isfinite(r):
                a2.axvline(r, color=COUL[nom], ls=":")
        a2.axhline(0.5, color="k", ls=":")
        for a in (a1, a2):
            a.invert_xaxis(); a.set_xlabel("longueur d'onde (km)"); a.grid(alpha=0.3, which="both")
        a1.set_ylabel("PSD (m² / (cycle/km))"); a1.set_title(f"{NOMS[zone]} : spectres le long de la fauchée", loc="left")
        a2.set_ylim(-0.2, 1); a2.set_ylabel("score = 1 − PSD(erreur) / PSD(SWOT)")
        a2.set_title(f"Score spectral ({len(z['swot'])} segments de 400 km, 2024)", loc="left")
        a1.legend(fontsize=10); a2.legend(fontsize=10, loc="lower left")
        fig.savefig(f"{FIG}/psd_{zone}_2024.png", dpi=150); plt.close(fig)

    # 3) visualisations sur le Gulf Stream : les 4 jours (un par trimestre) avec le plus de points sous la fauchée
    lo0, lo1, la0, la1 = ZONES["GS"]
    df = pd.read_csv(f"{OUT}/rmse/RMSE_swon1j_GS_2024.csv", parse_dates=["date"])
    df = df[df.n > 0]
    dates = [g.sort_values("n").date.iloc[-1] for _, g in df.groupby(df.date.dt.quarter)]
    for jour in dates:
        d = jour.strftime("%Y%m%d")
        cartes = {nom: xr.open_dataset(sorted(glob.glob(f"{NST}/{m.format(z='GS')}/*_{d}_*.nc"))[-1]).isel(time=0).sla
                  for nom, m in MODELES.items()}
        fig, axs = plt.subplots(2, 3, figsize=(16, 10), subplot_kw={"projection": ccrs.PlateCarree()}, constrained_layout=True)
        for a in axs.flat:
            a.set_extent([lo0 - 0.5, lo1 + 0.5, la0 - 0.5, la1 + 0.5], crs=ccrs.PlateCarree())
            a.add_feature(cfeature.LAND, facecolor="#E8E4DA"); a.coastlines(lw=0.5)
            gl = a.gridlines(draw_labels=True, lw=0.3, alpha=0.5, xlocs=[-65, -62.5, -60, -57.5, -55], ylocs=[34, 36, 38, 40, 42])
            gl.top_labels = gl.right_labels = False
            a.plot([lo0, lo1, lo1, lo0, lo0], [la0, la0, la1, la1, la0], "k--", lw=0.8)
        V, E = 0.6, 0.3
        # fond : les cartes NeurOST complètes (en transparence), pour voir ce qu'il fait hors fauchée
        for a, nom in [(axs[0, 1], "SSH seule"), (axs[0, 2], "SSH + SST")]:
            c = cartes[nom].sel(longitude=slice((lo0 - 1) % 360, (lo1 + 1) % 360), latitude=slice(la0 - 1, la1 + 1))
            a.pcolormesh(c.longitude - 360, c.latitude, c, cmap="RdBu_r", vmin=-V, vmax=V, alpha=0.35, shading="auto")
        rms = {}
        for f in SWOT_IDX.get(d, []):
            with xr.open_dataset(f) as ds:
                lon = (ds.longitude.values + 180) % 360 - 180; lat = ds.latitude.values
                dans = (lon > lo0 - 0.5) & (lon < lo1 + 0.5) & (lat > la0 - 0.5) & (lat < la1 + 0.5)
                if not dans.any():
                    continue
                s = np.where(dans, ssh_swot(ds), np.nan)
            ok = np.isfinite(s)
            if not ok.any():
                continue
            im = axs[0, 0].scatter(lon[ok], lat[ok], c=s[ok], s=0.3, cmap="RdBu_r", vmin=-V, vmax=V, rasterized=True)
            x = xr.DataArray(lon[ok] % 360, dims="p"); y = xr.DataArray(lat[ok], dims="p")
            for k, nom in enumerate(MODELES):
                v = cartes[nom].interp(longitude=x, latitude=y).values
                axs[0, k + 1].scatter(lon[ok], lat[ok], c=v, s=0.3, cmap="RdBu_r", vmin=-V, vmax=V, rasterized=True)
                ie = axs[1, k + 1].scatter(lon[ok], lat[ok], c=v - s[ok], s=0.3, cmap="PuOr_r", vmin=-E, vmax=E, rasterized=True)
                dans_b = (lon[ok] > lo0) & (lon[ok] < lo1) & (lat[ok] > la0) & (lat[ok] < la1) & np.isfinite(v)
                rms.setdefault(nom, []).append((v - s[ok])[dans_b])
        axs[0, 0].set_title(f"SWOT KaRIn, {jour:%d/%m/%Y}", loc="left", fontsize=12)
        for k, nom in enumerate(MODELES):
            e = np.concatenate(rms.get(nom, [np.array([np.nan])]))
            axs[0, k + 1].set_title(f"NeurOST {nom}\nsur la fauchée", loc="left", fontsize=12)
            axs[1, k + 1].set_title(f"NeurOST {nom} − SWOT\nRMSE {fr(100 * np.sqrt(np.nanmean(e ** 2)))} cm", loc="left", fontsize=12)
        pos = axs[1, 0].get_position(); axs[1, 0].remove()
        fig.text(0.04, 0.38, "Entrée de NeurOST :\nnadir SWOT du jour seulement\n(+ SST du jour pour SSH + SST).\n\n"
                       "Fond transparent :\ncarte NeurOST complète.\n\nTirets : 65°W–55°W, 34°N–42°N.",
                       fontsize=12, va="top")
        fig.colorbar(im, ax=axs[0, :], shrink=0.7, label="SSH (m)")
        fig.colorbar(ie, ax=axs[1, 1:], shrink=0.7, label="NeurOST − SWOT (m)")
        fig.savefig(f"{FIG}/fauchee_GS_{d}.png", dpi=150); plt.close(fig)
        print("écrit fauchee_GS_" + d, flush=True)


if __name__ == "__main__":
    {"calcul": calcul, "figures": figures}[sys.argv[1]]()
