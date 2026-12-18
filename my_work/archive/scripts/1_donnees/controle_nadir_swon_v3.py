"""Contrôle : le nadir des fichiers SWOT L3 V3 est-il le même que le nadir swon de CMEMS, sur TOUS les fichiers ?

Pour chaque fichier SWOT L3 V3 (/data1/data/obs/level3/SWOT/V-3) :
  - nadir L3 : les cases (i_num_line, i_num_pixel) ; valeur ssha_unfiltered (et ssh_corr = ssha_unfiltered − LWE,
    ce que l'entrée du fine-tuning utilise) ; temps = time de la ligne ;
  - swon CMEMS (input_data/cmems_sla/swon : dt jusqu'au 30/06/2024, nrt ensuite) : points entre le début et la fin
    du passage (± 2 s), dans les fichiers du jour, de la veille et du lendemain ;
  - appariement : pour chaque point nadir L3, le point swon le plus proche en temps, gardé si |Δt| < 0,5 s
    (les points nadir sont espacés de ~1,25 s) ;
  - on compare : cycle et trace, position (km), ssha_unfiltered − sla_unfiltered, ssh_corr − sla_unfiltered ;
    et on compte les points d'un produit sans équivalent dans l'autre.
Sorties : my_work/donnees/analyses/controle_nadir/nadir_v3_vs_swon.csv (une ligne par fichier SWOT)
Lancer depuis la racine du projet :  python -u my_work/scripts/1_donnees/controle_nadir_swon_v3.py
"""
import glob
import os
import re
from functools import lru_cache
from multiprocessing import Pool

import numpy as np
import pandas as pd
import xarray as xr

R = "/home/nora/projects/NeurOST"
SWOT = "/data1/data/obs/level3/SWOT/V-3"
SWON = f"{R}/input_data/cmems_sla/swon"
OUT = f"{R}/my_work/donnees/analyses/controle_nadir"
os.makedirs(OUT, exist_ok=True)
SWON_IDX = {re.search(r"_(\d{8})_\d{8}\.nc", os.path.basename(f)).group(1): f for f in glob.glob(f"{SWON}/*.nc")}
TOL_S, MARGE = 0.5, np.timedelta64(2, "s")
EXACT = 5e-4                     # |écart| < 0,5 mm = identique (valeurs stockées au mm)


@lru_cache(maxsize=4)
def swon_jour(jour):
    """Points swon d'un jour : temps, lon, lat, sla_unfiltered, cycle, track (None si pas de fichier)."""
    if jour not in SWON_IDX:
        return None
    with xr.open_dataset(SWON_IDX[jour]) as sw:
        return (sw.time.values, sw.longitude.values, sw.latitude.values, sw.sla_unfiltered.values,
                sw.cycle.values, sw.track.values, os.path.basename(SWON_IDX[jour]).split("_")[0])


def un_fichier(f):
    m = re.search(r"_(\d{3})_(\d{3})_(\d{8})T", os.path.basename(f))
    ligne = {"fichier": os.path.basename(f), "cycle": int(m.group(1)), "trace": int(m.group(2)), "jour": m.group(3)}
    try:
        with xr.open_dataset(f) as ds:
            l, p = ds.i_num_line.values, ds.i_num_pixel.values
            tps = ds.time.values
            a = ds.ssha_unfiltered.values[l, p]
            lwe = (ds.LongWavelenghtError_cnst_swot_karin + ds.LongWavelenghtError_lin_swot_karin).values[l, p]
            lon, lat = ds.longitude.values[l, p], ds.latitude.values[l, p]
    except Exception as e:                                   # fichier illisible
        ligne["erreur"] = str(e)[:100]
        return ligne
    t = tps[l]
    valides = tps[~np.isnat(tps)]
    if len(valides) == 0:
        ligne["erreur"] = "pas de temps"
        return ligne
    t0, t1 = valides[0], valides[-1]
    ligne["n_l3"] = int(np.isfinite(a).sum())
    # swon du passage : veille, jour, lendemain
    j = pd.Timestamp(m.group(3))
    morceaux = [swon_jour((j + pd.Timedelta(days=k)).strftime("%Y%m%d")) for k in (-1, 0, 1)]
    morceaux = [s for s in morceaux if s is not None]
    if not morceaux:
        ligne["source_swon"] = "absent"
        return ligne
    ligne["source_swon"] = "/".join(sorted({s[6] for s in morceaux}))
    ts, los, las, b, cyc, trk = (np.concatenate([s[k] for s in morceaux]) for k in range(6))
    k = (ts >= t0 - MARGE) & (ts <= t1 + MARGE)
    ts, los, las, b, cyc, trk = ts[k], los[k], las[k], b[k], cyc[k], trk[k]
    o = np.argsort(ts); ts, los, las, b, cyc, trk = ts[o], los[o], las[o], b[o], cyc[o], trk[o]
    ligne["n_swon"] = int(np.isfinite(b).sum())
    if len(ts) == 0 or len(t) == 0:
        ligne["n_apparies"] = 0
        return ligne
    # appariement en temps
    i = np.clip(np.searchsorted(ts, t), 1, max(len(ts) - 1, 1))
    i = np.where(np.abs(t - ts[i - 1]) <= np.abs(t - ts[np.minimum(i, len(ts) - 1)]), i - 1, np.minimum(i, len(ts) - 1))
    dt = np.abs((t - ts[i]).astype("timedelta64[ns]").astype(float)) / 1e9
    ok = dt < TOL_S
    ligne["n_apparies"] = int(ok.sum())
    ligne["n_l3_sans_swon"] = int((np.isfinite(a) & ~ok).sum())
    ligne["n_swon_sans_l3"] = int(len(ts) - len(np.unique(i[ok])))
    ligne["cycle_trace_identiques"] = bool(np.all((cyc[i[ok]] == ligne["cycle"]) & (trk[i[ok]] == ligne["trace"])))
    lo1, lo2 = (lon[ok] + 180) % 360 - 180, (los[i[ok]] + 180) % 360 - 180
    dist = np.hypot(((lo1 - lo2 + 180) % 360 - 180) * np.cos(np.radians(lat[ok])) * 111.2, (lat[ok] - las[i[ok]]) * 111.2)
    ligne["dt_max_s"] = float(dt[ok].max()) if ok.any() else np.nan
    ligne["dist_max_km"] = float(dist.max()) if ok.any() else np.nan
    aa, bb, ll = a[ok], b[i[ok]], lwe[ok]
    ligne["n_valeur_l3_seule"] = int((np.isfinite(aa) & ~np.isfinite(bb)).sum())
    ligne["n_valeur_swon_seule"] = int((~np.isfinite(aa) & np.isfinite(bb)).sum())
    v = np.isfinite(aa) & np.isfinite(bb)
    ligne["n_compares"] = int(v.sum())
    if v.any():
        d = aa[v] - bb[v]
        ligne.update(ecart_moyen_m=float(d.mean()), ecart_std_m=float(d.std()), ecart_max_m=float(np.abs(d).max()),
                     frac_identiques=float(np.mean(np.abs(d) < EXACT)))
        dc = d - ll[v]                                       # ssh_corr − swon
        ligne.update(ecart_corr_moyen_m=float(np.nanmean(dc)), ecart_corr_std_m=float(np.nanstd(dc)),
                     ecart_corr_max_m=float(np.nanmax(np.abs(dc))))
    return ligne


if __name__ == "__main__":
    fichiers = sorted(glob.glob(f"{SWOT}/*.nc"))
    # noms triés = ordre chronologique dans un cycle : chaque processus réutilise ses fichiers swon en cache
    with Pool(16) as pool:
        lignes = pool.map(un_fichier, fichiers, chunksize=40)
    df = pd.DataFrame(lignes)
    df.to_csv(f"{OUT}/nadir_v3_vs_swon.csv", index=False)
    print(len(df), "fichiers SWOT")
    print(df.source_swon.value_counts(dropna=False).to_string())
    c = df[df.n_compares.fillna(0) > 0]
    print(f"{len(c)} fichiers comparés, {int(c.n_compares.sum())} points")
    print(f"fichiers 100 % identiques : {(c.frac_identiques == 1).sum()} ; écart max sur tout : {c.ecart_max_m.max() * 1000:.2f} mm")
    print(f"points nadir L3 sans swon : {int(df.n_l3_sans_swon.fillna(0).sum())} ; points swon sans L3 : "
          f"{int(df.n_swon_sans_l3.fillna(0).sum())} ; valeur L3 seule : {int(df.n_valeur_l3_seule.fillna(0).sum())} ; "
          f"valeur swon seule : {int(df.n_valeur_swon_seule.fillna(0).sum())}")
    print(f"cycle/trace différents : {(c.cycle_trace_identiques == False).sum()} fichiers ; "
          f"Δt max {c.dt_max_s.max():.3f} s ; distance max {c.dist_max_km.max():.2f} km")
    print(f"ssh_corr − swon : écart moyen {c.ecart_corr_moyen_m.mean() * 1000:.2f} mm, écart type moyen "
          f"{c.ecart_corr_std_m.mean() * 1000:.2f} mm, max {c.ecart_corr_max_m.max() * 1000:.1f} mm")
