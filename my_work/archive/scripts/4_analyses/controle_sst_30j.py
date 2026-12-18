"""Contrôle : même analyse « une fauchée » (analyses_une_fauchee.py), mais le modèle SSH + SST reçoit la SST
des 30 jours de la fenêtre (comme à l'entraînement de NeurOST) au lieu du seul jour du passage.
L'entrée SSH reste le nadir swon du seul passage. Sert à savoir si la SST d'un seul jour dégrade le résultat
parce qu'elle sort le modèle de ce qu'il connaît.
Sortie : my_work/donnees/analyses/une_fauchee/<zone>_sst30j.csv (RMSE par passage, mêmes passages)
Lancer depuis la racine du projet :  python my_work/scripts/4_analyses/controle_sst_30j.py
"""
import datetime
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import torch
import xarray as xr
from scipy import stats
from scipy.ndimage import map_coordinates

sys.path += [*["/home/nora/projects/NeurOST/my_work/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
import analyses_une_fauchee as U
from src.dataloaders import open_zarr_range
from src.interp_utils import grid_sst_hr
from src.simvp_model import SimVP_Model_no_skip_sst

dev = "cuda"
m = SimVP_Model_no_skip_sst(in_shape=(30, 2, U.N, U.N), model_type="gsta", hid_S=8, hid_T=128, drop=0.2, drop_path=0.15).to(dev)
sd = torch.load(f"{U.R}/input_data/model_weights/simvp_ssh_sst_ns1000000global_weights_epoch46", map_location=dev, weights_only=False)["model_state_dict"]
m.load_state_dict({k.removeprefix("module."): v for k, v in sd.items()}); m.eval()
swon_idx = {re.search(r"_(\d{8})_\d{8}\.nc", os.path.basename(f)).group(1): f for f in glob.glob(f"{U.SWON}/*.nc")}

for zone, (lo0, lo1, la0, la1) in U.ZONES.items():
    lon0, lat0 = (lo0 + lo1) / 2, (la0 + la1) / 2
    g = U.grille(lon0, lat0)
    ds_sst = open_zarr_range(U.ZARR, datetime.date(2023, 12, 1), datetime.date(2025, 1, 31))
    jours = ds_sst.time.values.astype("datetime64[D]")
    sst = np.concatenate([grid_sst_hr(ds_sst.isel(time=slice(t, t + 30)), len(jours[t:t + 30]), U.N, U.L, U.L, lon0, lat0, g)
                          for t in range(0, len(jours), 30)])
    df = pd.read_csv(f"{U.OUT}/{zone}_passages.csv", parse_dates=["date"])
    res = []
    for _, r in df.iterrows():
        f = f"{U.SWOT}/{r.fichier}"
        with xr.open_dataset(f) as ds:
            lon = (ds.longitude.values + 180) % 360 - 180; lat = ds.latitude.values
            dans = (lon > lo0) & (lon < lo1) & (lat > la0) & (lat < la1)
            s = np.where(dans, U.ssh_corr(ds), np.nan)
        t0, t1 = U.temps_passe(f)
        pts = []
        for d in {t0.strftime("%Y%m%d"), (t0 - pd.Timedelta(days=1)).strftime("%Y%m%d"), t1.strftime("%Y%m%d")}:
            if d in swon_idx:
                with xr.open_dataset(swon_idx[d]) as sw:
                    tt = pd.to_datetime(sw.time.values)
                    k = (tt >= t0 - pd.Timedelta(minutes=5)) & (tt <= t1 + pd.Timedelta(minutes=5))
                    pts.append(np.column_stack([sw.longitude.values[k], sw.latitude.values[k], sw.sla_unfiltered.values[k]]))
        pts = np.concatenate(pts); pts = pts[np.isfinite(pts[:, 2])]
        _, _, xn, yn, dn = U.projeter(pts[:, 0], pts[:, 1], lon0, lat0)
        img, _, _, _ = stats.binned_statistic_2d(xn[dn], yn[dn], pts[dn, 2], "mean", bins=U.N, range=[[-U.L / 2, U.L / 2], [-U.L / 2, U.L / 2]])
        img = np.rot90(img); img[np.isnan(img)] = 0
        j = int(np.where(jours == np.datetime64(t0.normalize().date(), "D"))[0][0])
        fen = sst[j - U.J:j - U.J + 30]                           # 30 jours, le passage au jour 15
        x = np.zeros((1, 30, 2, U.N, U.N), np.float32)
        x[0, U.J, 0] = np.where(img != 0, (img - U.MEAN_SSH) / U.STD_SSH, 0)
        x[0, :, 1] = np.where(fen != 0, (fen - U.MEAN_SST) / U.STD_SST, 0)
        with torch.no_grad():
            p = m(torch.from_numpy(x).to(dev))[0, U.J, 0].cpu().numpy() * U.STD_SSH + U.MEAN_SSH
        ok = np.isfinite(s)
        col, row, _, _, dd = U.projeter(lon[ok], lat[ok], lon0, lat0)
        v = map_coordinates(p, [row, col], order=1, mode="nearest"); v[~dd] = np.nan
        res.append({"fichier": r.fichier, "date": r.date, "SSH + SST 30 j": float(np.sqrt(np.nanmean((v - s[ok]) ** 2)))})
    out = df.merge(pd.DataFrame(res), on=["fichier", "date"])
    out.to_csv(f"{U.OUT}/{zone}_sst30j.csv", index=False)
    print(zone, len(out), "passages |", (100 * out[["SSH seule", "SSH + SST", "SSH + SST 30 j"]].mean()).round(2).to_dict(), flush=True)
