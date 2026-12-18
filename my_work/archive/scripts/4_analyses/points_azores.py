"""Points KaRIn des 92 passages de test aux Açores : référence, A1 (graine 0), distance au nadir -> donnees/analyses/combinaison/points_regimes_Azo.parquet
(même format que points_regimes_GS.parquet ; colonne sst30_multi = prédiction de A1). Lancer depuis la racine, avant controles_gain_nadir_azores.py"""
import glob, sys
sys.path += ["/home/nora/projects/NeurOST", "/home/nora/projects/NeurOST/src", *["/home/nora/projects/NeurOST/my_work/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
import numpy as np, pandas as pd, xarray as xr
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from dataset_swot import SwotNadirKarinDataset
R = "/home/nora/projects/NeurOST"; D = f"{R}/my_work/donnees"; J = 15
ds = SwotNadirKarinDataset(jeu="test", npz_path=f"{D}/exemples_Azo_single.npz", csv_path=f"{D}/exemples_Azo_single.csv", sst_prefix=f"{D}/sst_Azo_single", use_sst=True, sst_jours="tous")
G = np.load(f"{D}/coord_grids_Azo_single.npy")[0]; T = pd.read_parquet(f"{R}/my_work/runs/experience_azores_sst30/test_A1_g0.parquet"); out = []
for i in range(len(ds)):
    _, y = ds[i]; c = y[J][y[J, :, 2] != 0].numpy(); t = T[T.exemple == i + 1]; date = pd.Timestamp(ds.meta.t_debut.iat[i])
    lon, lat = [map_coordinates(G[..., k], [c[:, 1], c[:, 0]], order=1) for k in (0, 1)]
    with xr.open_dataset(sorted(glob.glob(f"{R}/predictions/merged_products/NeurOST_SSH-SST_Azo_swon_s6lr_test/*_{date:%Y%m%d}_*.nc"))[-1]) as m:
        ref = m.sla.isel(time=0).interp(longitude=xr.DataArray(lon % 360, dims="p"), latitude=xr.DataArray(lat, dims="p")).values
    with xr.open_dataset(ds.meta.fichier.iat[i]) as s: la, lo, ct = s.latitude.values, s.longitude.values % 360, s.cross_track_distance.values
    ct = np.broadcast_to(ct, la.shape); k = np.cos(np.radians(lat.mean()))
    ok = np.isfinite(la) & (la > lat.min() - .5) & (la < lat.max() + .5) & (np.abs(lo - lon.mean() % 360) < 15)
    d, j = cKDTree(np.c_[lo[ok] * k, la[ok]] * 111).query(np.c_[lon % 360 * k, lat] * 111); assert d.max() < 5
    p = "Jan–fév 2024" if date < pd.Timestamp("2024-03-01") else "Août–oct 2024" if date.year == 2024 else "Avr–mai 2025"
    out.append(pd.DataFrame(dict(exemple=i + 1, date=date, periode=p, lon=lon, lat=lat, dist=np.abs(ct[ok][j]), swot=t.swot.values, reference=ref, sst30_multi=t.pred.values)))
    assert np.abs(t.swot.values - (c[:, 2] * .0986 + .074)).max() < 1e-5
P = pd.concat(out, ignore_index=True); n = len(P); P = P[np.isfinite(P.reference)]; print(len(P), "/", n, "points | RMSE réf", 100 * np.sqrt(((P.reference - P.swot) ** 2).mean()))
P.to_parquet(f"{D}/analyses/combinaison/points_regimes_Azo.parquet")
