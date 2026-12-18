"""Analyses NeurOST / SWOT sur UNE SEULE fauchée à la fois (2024).

Pour chaque passage SWOT de 2024 qui traverse la boîte de la zone :
  - un seul patch NeurOST de 960 km, centré sur la boîte (il la couvre entièrement) ;
  - entrée = nadir swon (CMEMS, sla_unfiltered, comme NeurOST) DE CE PASSAGE SEULEMENT (sélection par l'heure),
    au jour 15 ; zéros les 29 autres jours. Pour le modèle SSH + SST : SST MUR du jour du passage seulement ;
  - les deux modèles sont appelés explicitement : poids SSH seule (epoch45) et SSH + SST (epoch46) ;
  - comparaison à SWOT KaRIn ssh_corr = ssha_unfiltered − LongWavelenghtError_cnst − LongWavelenghtError_lin,
    sur la fauchée de CE passage, dans la boîte.
Sorties :
  my_work/donnees/analyses/une_fauchee/<zone>_passages.csv   RMSE par passage
  my_work/donnees/analyses/une_fauchee/<zone>_psd.npz          segments pour les PSD
  my_work/donnees/analyses/une_fauchee/<zone>_cartes.npz       entrées et cartes prédites (pour les figures)
Figures : my_work/notebooks/figures_analyses.ipynb (lit ces sorties).
Lancer depuis la racine du projet :
  python my_work/scripts/4_analyses/analyses_une_fauchee.py calcul
"""
import datetime
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import xarray as xr

R = "/home/nora/projects/NeurOST"
sys.path += [R, f"{R}/src"]
from src.interp_utils import ll2xyz, xyz2ll, transformer_ll2xyz, transformer_xyz2ll, grid_sst_hr

SWOT = "/data1/data/obs/level3/SWOT/V-3"
SWON = f"{R}/input_data/cmems_sla/swon"
ZARR = f"{R}/input_data/mur_coarse_zarrs"
OUT = f"{R}/my_work/donnees/analyses/une_fauchee"
FIG = f"{R}/my_work/figures/5_analyses_neurost_swot"
os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)
ZONES = {"GS": (-65, -55, 34, 42), "Azo": (-33, -24, 29, 37)}
NOMS = {"GS": "Gulf Stream", "Azo": "Açores"}
L, N, J = 960e3, 128, 15
MEAN_SSH, STD_SSH, MEAN_SST, STD_SST = 0.074, 0.0986, 293.307, 8.726
MIN_POINTS = 5000            # points KaRIn valides dans la boîte pour garder un passage
COLONNES = [-60, -50, -40, -30, -20, -10, 10, 20, 30, 40, 50, 60]
NPT, PAS, DX = 200, 50, 2.0  # segments de 400 km (200 points à 2 km), fenêtre glissante de 100 km


def grille(lon0, lat0):
    # (128, 128, 2) lon/lat des cases d'une feuille centrée en (lon0, lat0) ; ligne 0 au nord (comme NeurOST).
    x = -L / 2 + L / N / 2 + L / N * np.arange(N)
    y = L / 2 - L / N / 2 - L / N * np.arange(N)
    X, Y = np.meshgrid(x, y)
    lat, lon = xyz2ll(X.ravel(), Y.ravel(), 0, lat0, 0, 0, transformer_ll2xyz, transformer_xyz2ll)
    lon = (lon + lon0 + 180) % 360 - 180
    return np.stack([lon.reshape(N, N), lat.reshape(N, N)], axis=-1)


def projeter(lon, lat, lon0, lat0):
    # lon/lat -> pixels (colonne, ligne) de la feuille, mêmes conventions que le Dataset du fine-tuning.
    x, y, z = ll2xyz(lat, (lon - lon0 + 180) % 360 - 180, 0, lat0, 0, 0, transformer_ll2xyz)
    dedans = (z > -1e6) & (np.abs(x) < L / 2) & (np.abs(y) < L / 2)
    return (x + L / 2) * (N - 1) / L, (L / 2 - y) * (N - 1) / L, x, y, dedans


def ssh_corr(ds):
    return (ds.ssha_unfiltered - ds.LongWavelenghtError_cnst_swot_karin - ds.LongWavelenghtError_lin_swot_karin).values


def temps_passe(f):
    # début et fin du passage, lus dans le nom du fichier SWOT (..._20240412T120000_20240412T125100_v3.0.nc)
    t = re.findall(r"_(\d{8}T\d{6})", os.path.basename(f))
    return pd.Timestamp(t[0]), pd.Timestamp(t[1])


def decouper_segments(ssh, nst, npt, pas):
    """Reprise telle quelle de psd_neurost_swot.ipynb : segments de npt points sans NaN (fenêtre glissante de pas)."""
    valide = np.isfinite(ssh) & np.isfinite(nst)
    morceaux = []          # liste de (debut, fin), fin exclue
    debut = None
    for i in range(len(valide)):
        if valide[i] and debut is None:
            debut = i
        if not valide[i] and debut is not None:
            morceaux.append((debut, i))
            debut = None
    if debut is not None:
        morceaux.append((debut, len(valide)))
    segments_ssh = []
    segments_nst = []
    for debut, fin in morceaux:
        if fin - debut < npt:
            continue
        for i0 in range(debut, fin - npt + 1, pas):
            segments_ssh.append(ssh[i0:i0+npt])
            segments_nst.append(nst[i0:i0+npt])
    return segments_ssh, segments_nst


def calcul():
    import torch
    from scipy import stats
    from scipy.ndimage import map_coordinates
    from src.dataloaders import open_zarr_range
    from src.simvp_model import SimVP_Model_no_skip, SimVP_Model_no_skip_sst
    dev = "cuda"
    W = f"{R}/input_data/model_weights"
    modeles = {}
    for nom, cls, c, p in [("SSH seule", SimVP_Model_no_skip, 1, "simvp_ssh_ns1000000_global_weights_epoch45"),
                           ("SSH + SST", SimVP_Model_no_skip_sst, 2, "simvp_ssh_sst_ns1000000global_weights_epoch46")]:
        m = cls(in_shape=(30, c, N, N), model_type="gsta", hid_S=8, hid_T=128, drop=0.2, drop_path=0.15).to(dev)
        sd = torch.load(f"{W}/{p}", map_location=dev, weights_only=False)["model_state_dict"]
        m.load_state_dict({k.removeprefix("module."): v for k, v in sd.items()}); m.eval()
        modeles[nom] = m
    swot_files = sorted(glob.glob(f"{SWOT}/*_2024*T*.nc"))
    swon_idx = {re.search(r"_(\d{8})_\d{8}\.nc", os.path.basename(f)).group(1): f for f in glob.glob(f"{SWON}/*.nc")}
    for zone, (lo0, lo1, la0, la1) in ZONES.items():
        lon0, lat0 = (lo0 + lo1) / 2, (la0 + la1) / 2
        g = grille(lon0, lat0)
        # SST de tous les jours de 2024 sur ce patch (une carte par jour)
        sst_ds = open_zarr_range(ZARR, datetime.date(2024, 1, 1), datetime.date(2024, 12, 31))
        jours_sst = sst_ds.time.values.astype("datetime64[D]")
        sst = np.concatenate([grid_sst_hr(sst_ds.isel(time=slice(t, t + 30)), len(jours_sst[t:t + 30]), N, L, L, lon0, lat0, g)
                              for t in range(0, len(jours_sst), 30)])
        lignes, seg, cartes = [], {"SWOT": [], "SSH seule": [], "SSH + SST": []}, []
        for f in swot_files:
            with xr.open_dataset(f) as ds:
                lon = (ds.longitude.values + 180) % 360 - 180; lat = ds.latitude.values
                dans = (lon > lo0) & (lon < lo1) & (lat > la0) & (lat < la1)
                if dans.sum() < MIN_POINTS:
                    continue
                brut = ssh_corr(ds)
                s = np.where(dans, brut, np.nan)                        # RMSE : boîte stricte (comme comparaison_swot.ipynb)
                dans_psd = (lon >= lo0) & (lon <= lo1) & (lat >= la0) & (lat <= la1)
                s_psd = np.where(dans_psd, brut, np.nan)                # PSD : bornes incluses (comme psd_neurost_swot.ipynb)
                ctd = ds.cross_track_distance.values
            if np.isfinite(s).sum() < MIN_POINTS:
                continue
            t0, t1 = temps_passe(f)
            # nadir swon de CE passage : fichiers du jour et de la veille (un passage peut chevaucher minuit)
            pts = []
            for d in {t0.strftime("%Y%m%d"), (t0 - pd.Timedelta(days=1)).strftime("%Y%m%d"), t1.strftime("%Y%m%d")}:
                if d in swon_idx:
                    with xr.open_dataset(swon_idx[d]) as sw:
                        tt = pd.to_datetime(sw.time.values)
                        k = (tt >= t0 - pd.Timedelta(minutes=5)) & (tt <= t1 + pd.Timedelta(minutes=5))
                        pts.append(np.column_stack([sw.longitude.values[k], sw.latitude.values[k], sw.sla_unfiltered.values[k]]))
            if not pts:
                continue
            pts = np.concatenate(pts); pts = pts[np.isfinite(pts[:, 2])]
            _, _, xn, yn, dn = projeter(pts[:, 0], pts[:, 1], lon0, lat0)
            if dn.sum() < 20:
                continue
            img, _, _, _ = stats.binned_statistic_2d(xn[dn], yn[dn], pts[dn, 2], "mean", bins=N, range=[[-L / 2, L / 2], [-L / 2, L / 2]])
            img = np.rot90(img); img[np.isnan(img)] = 0
            jour = np.datetime64(t0.normalize().date(), "D")
            if jour not in jours_sst:
                continue
            sst_j = sst[int(np.where(jours_sst == jour)[0][0])]
            x = np.zeros((1, 30, 2, N, N), np.float32)
            x[0, J, 0] = np.where(img != 0, (img - MEAN_SSH) / STD_SSH, 0)
            x[0, J, 1] = np.where(sst_j != 0, (sst_j - MEAN_SST) / STD_SST, 0)
            pred = {}
            with torch.no_grad():
                pred["SSH seule"] = modeles["SSH seule"](torch.from_numpy(x[:, :, :1]).to(dev))[0, J, 0].cpu().numpy() * STD_SSH + MEAN_SSH
                pred["SSH + SST"] = modeles["SSH + SST"](torch.from_numpy(x).to(dev))[0, J, 0].cpu().numpy() * STD_SSH + MEAN_SSH
            # valeurs prédites sur la fauchée (interpolation bilinéaire, comme la loss du fine-tuning)
            ok = np.isfinite(s_psd)                                     # tous les points utiles (RMSE et PSD)
            col, row, _, _, dd = projeter(lon[ok], lat[ok], lon0, lat0)
            sur = {nom: np.full(s.shape, np.nan) for nom in pred}
            for nom, p in pred.items():
                v = map_coordinates(p, [row, col], order=1, mode="nearest"); v[~dd] = np.nan
                sur[nom][ok] = v
            ok_rmse = np.isfinite(s)
            ligne = {"fichier": os.path.basename(f), "date": t0, "n_karin": int(ok_rmse.sum()), "n_nadir": int((img != 0).sum())}
            for nom in pred:
                e = sur[nom][ok_rmse] - s[ok_rmse]
                ligne[nom] = float(np.sqrt(np.nanmean(e ** 2)))
            lignes.append(ligne)
            cartes.append({"fichier": os.path.basename(f), "entree": img.astype(np.float32),
                           **{nom: p.astype(np.float32) for nom, p in pred.items()}})
            for cible in COLONNES:
                jj = int(np.nanargmin(np.abs(ctd - cible)))
                if abs(ctd[jj] - cible) > 1.0:
                    continue
                # comme segments_du_jour de psd_neurost_swot.ipynb : trous communs aux deux modèles, puis découpage
                col_sst, col_ssh = sur["SSH + SST"][:, jj], sur["SSH seule"][:, jj]
                commun = np.isfinite(col_sst) & np.isfinite(col_ssh)
                col_swot = np.where(commun, s_psd[:, jj], np.nan)
                a, b2 = decouper_segments(col_swot, col_sst, NPT, PAS)
                _, b1 = decouper_segments(col_swot, col_ssh, NPT, PAS)
                seg["SWOT"] += a; seg["SSH seule"] += b1; seg["SSH + SST"] += b2
            print(zone, ligne["date"], f"nadir {ligne['n_nadir']} cases | SSH {100 * ligne['SSH seule']:.2f} "
                  f"SST {100 * ligne['SSH + SST']:.2f} cm", flush=True)
        pd.DataFrame(lignes).to_csv(f"{OUT}/{zone}_passages.csv", index=False)
        np.savez(f"{OUT}/{zone}_psd.npz", swot=np.array(seg["SWOT"]), ssh=np.array(seg["SSH seule"]), sst=np.array(seg["SSH + SST"]))
        np.savez(f"{OUT}/{zone}_cartes.npz", fichiers=np.array([c["fichier"] for c in cartes]),
                 entree=np.array([c["entree"] for c in cartes]), ssh=np.array([c["SSH seule"] for c in cartes]),
                 sst=np.array([c["SSH + SST"] for c in cartes]), grille=g)
        print(zone, len(lignes), "passages,", len(seg["SWOT"]), "segments", flush=True)


def figures():
    # Les figures se font maintenant dans le notebook my_work/notebooks/figures_analyses.ipynb (une cellule par figure).
    print("Les figures sont dans my_work/notebooks/figures_analyses.ipynb")


if __name__ == "__main__":
    {"calcul": calcul, "figures": figures}[sys.argv[1]]()
