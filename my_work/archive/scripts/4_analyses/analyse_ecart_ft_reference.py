"""Qu'est-ce qui fait que le fine-tuning se rapproche (ou bat) la référence NeurOST ? Analyse exemple par exemple.

Pour chaque exemple de test (Gulf Stream et Kuroshio) : écart = RMSE(fine-tuning SST 30 j multi patch) − RMSE(référence),
et des caractéristiques candidates :
  signal      : std_ssh (écart type de la SSH KaRIn sous la fauchée), grad (gradient moyen, cm/km)
  référence   : pts_ref_5j, pts_ref_1j (points swon + Sentinel-6 LR à moins de 50 km de la fauchée, ±5 j et ±1 j, hors jour J),
                age_autre (jours entre J et la mesure swon/S6 la plus proche dans le temps, hors jour J)
  fine-tuning : n_nadir (cases nadir de l'entrée), std_sst (écart type de la SST du jour sous la fauchée, K),
                grad_sst (gradient moyen de la SST du jour sous la fauchée, K/km)
  géométrie   : dist_centre (distance de la fauchée au centre du patch, km)
  dynamique   : evolution (RMSE entre les cartes de référence de J−5 et J+5 sous la fauchée, cm : vitesse d'évolution)
Sortie : my_work/runs/evaluation_reference/ecart_ft_reference.csv
Lancer depuis la racine du projet :  python my_work/scripts/4_analyses/analyse_ecart_ft_reference.py
"""
import glob
import sys

import h5py
import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

R = "/home/nora/projects/NeurOST"
sys.path += [R, f"{R}/src", *[f"{R}/my_work/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
from dataset_swot import SwotNadirKarinDataset

D, NST, RUNS = f"{R}/my_work/donnees", f"{R}/predictions/merged_products", f"{R}/my_work/runs"
STD, MOY, J, CASE_KM = 0.0986, 0.074, 15, 7.5
ZONES = {
    "Gulf Stream": dict(npz=f"{D}/exemples_GS_feuille23.npz", csv=f"{D}/exemples_GS_feuille23.csv", sst=f"{D}/sst_GS_pavage_f23", sst_feuille=8,
                        grille=np.load(f"{R}/input_data/coord_grids_gulfstream.npy")[23], ref=f"{NST}/NeurOST_SSH-SST_GS_swon_s6lr_test",
                        rmse=f"{RUNS}/evaluation_reference/rmse_par_exemple.csv",
                        col_ref="NeurOST référence (swon + Sentinel-6, SSH + SST 30 j)", col_ft="SSH + SST 30 j, fine-tuning multi patch"),
    "Kuroshio": dict(npz=f"{D}/exemples_Kuro_single.npz", csv=f"{D}/exemples_Kuro_single.csv", sst=f"{D}/sst_Kuro_single", sst_feuille=None,
                     grille=np.load(f"{D}/coord_grids_Kuro_single.npy")[0], ref=f"{NST}/NeurOST_SSH-SST_Kuro_swon_s6lr_test",
                     rmse=f"{RUNS}/evaluation_autre_patch/Kuro/rmse_par_exemple.csv",
                     col_ref="NeurOST référence (swon + Sentinel-6, SSH + SST 30 j)", col_ft="SST 30 j, multi patch"),
}
CACHES = [("2024-01-10_2024-02-20", "2024-01-10"), ("2024-08-28_2024-10-08", "2024-08-28"), ("2025-04-16_2025-05-27", "2025-04-16")]


def points_reference():
    """Points swon + s6a-lr des caches SSH des 3 périodes : lon, lat, jour (date)."""
    morceaux = []
    for nom, debut in CACHES:
        t0 = pd.Timestamp(debut) - pd.Timedelta(days=15)
        with h5py.File(f"{R}/input_data/sla_cache/sla_cache_{nom}.h5", "r") as h:
            for k in h:
                if "sats" not in h[k]:
                    continue
                d = h[k]["data"][:]
                s = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in h[k]["sats"][:]])
                m = np.isin(s, ["swon", "s6a-lr"])
                if m.any():
                    morceaux.append(pd.DataFrame({"lat": d[m, 0], "lon": d[m, 1], "jour": t0 + pd.to_timedelta(d[m, 2].astype(int), unit="D")}))
    return pd.concat(morceaux).drop_duplicates()


def carte_sous_fauchee(dossier, jour, lon, lat):
    f = sorted(glob.glob(f"{dossier}/*_{jour:%Y%m%d}_*.nc"))
    if not f:
        return None
    return xr.open_dataset(f[-1]).isel(time=0).sla.interp(longitude=xr.DataArray(lon % 360, dims="p"), latitude=xr.DataArray(lat, dims="p")).values


P = points_reference()
lignes = []
for zone, Z in ZONES.items():
    kw = dict(npz_path=Z["npz"], csv_path=Z["csv"])
    ssh = SwotNadirKarinDataset(jeu="test", **kw)
    opt = dict(sst_prefix=Z["sst"], use_sst=True, sst_jours="j15")
    if Z["sst_feuille"] is not None:
        opt["sst_feuille"] = Z["sst_feuille"]
    sst = SwotNadirKarinDataset(jeu="test", **kw, **opt)
    rm = pd.read_csv(Z["rmse"])
    assert len(rm) == len(ssh)
    G = Z["grille"]
    lon0, lat0 = G[63:65, 63:65, 0].mean(), G[63:65, 63:65, 1].mean()
    for i in range(len(ssh)):
        x, y = ssh[i]
        xs, _ = sst[i]
        c = y[J][y[J, :, 2] != 0].numpy()
        v = c[:, 2] * STD + MOY
        col, lig = c[:, 0], c[:, 1]
        date = pd.Timestamp(ssh.meta.t_debut.iat[i])
        # signal : écart type et gradient moyen (image 128 x 128 des cases KaRIn)
        img = np.full((128, 128), np.nan); img[np.rint(lig).astype(int), np.rint(col).astype(int)] = v
        gy, gx = np.gradient(img)
        # SST du jour sous la fauchée (canal 1 de l'entrée, jour 15 ; normalisée -> K : × 8,726)
        sst_j = xs[J, 1].numpy() * 8.726
        sous = np.zeros((128, 128), bool); sous[np.rint(lig).astype(int), np.rint(col).astype(int)] = True
        sy, sx = np.gradient(np.where(sous, sst_j, np.nan))
        # données de la référence à moins de 50 km de la fauchée
        lon = map_coordinates(G[..., 0], [lig, col], order=1); lat = map_coordinates(G[..., 1], [lig, col], order=1)
        boite = P[(P.lon > lon.min() - 1) & (P.lon < lon.max() + 1) & (P.lat > lat.min() - 1) & (P.lat < lat.max() + 1)]
        cosl = np.cos(np.radians(lat.mean()))
        dist, _ = cKDTree(np.c_[lon * cosl, lat] * 111).query(np.c_[boite.lon * cosl, boite.lat] * 111)
        proche = boite[dist < 50]
        dj = (proche.jour - date.normalize()).dt.days
        autres = dj[dj != 0].abs()
        # dynamique : évolution de la carte de référence entre J−5 et J+5 sous la fauchée
        a = carte_sous_fauchee(Z["ref"], date - pd.Timedelta(days=5), lon, lat)
        b = carte_sous_fauchee(Z["ref"], date + pd.Timedelta(days=5), lon, lat)
        lignes.append(dict(
            zone=zone, n=i + 1, date=date, fichier=rm.fichier.iat[i],
            rmse_ref=rm[Z["col_ref"]].iat[i], rmse_ft=rm[Z["col_ft"]].iat[i],
            std_ssh=100 * np.std(v), grad=100 * np.nanmean(np.hypot(gx, gy)) / CASE_KM,
            pts_ref_5j=int(((autres <= 5)).sum()), pts_ref_1j=int((autres <= 1).sum()),
            age_autre=int(autres.min()) if len(autres) else 99,
            n_nadir=int((x[J, 0] != 0).sum()),
            std_sst=float(np.std(sst_j[sous])), grad_sst=float(np.nanmean(np.hypot(sx, sy)) / CASE_KM),
            dist_centre=float(np.hypot(col.mean() - 63.5, lig.mean() - 63.5) * CASE_KM),
            evolution=100 * float(np.sqrt(np.nanmean((a - b) ** 2))) if a is not None and b is not None else np.nan))
df = pd.DataFrame(lignes)
df["ecart"] = df.rmse_ft - df.rmse_ref                  # > 0 : la référence est meilleure
df["rapport"] = df.rmse_ft / df.rmse_ref
df.to_csv(f"{RUNS}/evaluation_reference/ecart_ft_reference.csv", index=False)
print(df.groupby("zone")[["rmse_ref", "rmse_ft", "ecart", "rapport"]].mean().round(2).to_string())
