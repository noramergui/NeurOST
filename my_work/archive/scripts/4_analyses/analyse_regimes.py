"""Le gain de la combinaison référence + pseudo-fauchée (diagnostic_combinaison.py) dépend-il du régime local ?

Classes définies SANS KaRIn ni les erreurs, à partir de la carte de référence du jour et de la géométrie :
  vitesse   : vitesse géostrophique absolue (ugos, vgos), terciles par patch
  ow        : Okubo-Weiss W = sn² + ss² − zeta² ; cœur W < −0,2 σ_W, cisaillement W > 0,2 σ_W, fond entre les deux
  distance  : |distance à la trace nadir| (cross_track_distance du fichier L3 V3), terciles par patch
Dans chaque classe : RMSE, ρ, poids optimal ajusté sur deux périodes et appliqué à la troisième, gain.
IC à 95 % : 1000 tirages de passages entiers, tirés DANS chaque période, poids réajusté à chaque tirage.
Classe retenue si : IC du gain > 0, gain > 2 % de RMSE, gain > 0 aux trois périodes, et tout cela sur les deux patchs.
Modèle : SST 30 j multi patch. Lancer depuis la racine :  python my_work/scripts/4_analyses/analyse_regimes.py
Sorties : my_work/donnees/analyses/combinaison/regimes.csv, points_regimes_<zone>.parquet
          my_work/figures/10_pseudo_fauchee_regimes/gain_par_regime.png et carte_gain.png
"""
import glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import cKDTree

R = "/home/nora/projects/NeurOST"
D = f"{R}/my_work/donnees"
OUT, FIG = f"{D}/analyses/combinaison", f"{R}/my_work/figures/10_pseudo_fauchee_regimes"
MODELE, SEUIL, NB = "sst30_multi", 2.0, 1000
META = {"GS": "exemples_GS_feuille23.csv", "Kuro": "exemples_Kuro_single.csv"}
NOMS = {"GS": "Gulf Stream", "Kuro": "Kuroshio"}
COUL = {"GS": "#257de0", "Kuro": "#f2a600"}
CLASSES = {"vitesse": ["lent", "moyen", "rapide"], "ow": ["cœur", "fond", "cisaillement"], "distance": ["proche", "moyenne", "loin"]}
TITRES = {"vitesse": "Vitesse du courant", "ow": "Okubo-Weiss", "distance": "Distance à la trace nadir"}


def decrire(zone):
    df = pd.read_parquet(f"{OUT}/points_{zone}.parquet").reset_index(drop=True)
    meta = pd.read_csv(f"{D}/{META[zone]}")
    meta["t"] = pd.to_datetime(meta.t_debut, format="mixed")
    blocs = []
    for _, g in df.groupby("exemple", sort=False):
        g = g.copy()
        date = g.date.iat[0]
        f = meta.fichier[meta.t == date]
        assert f.nunique() == 1
        nc = sorted(glob.glob(f"{R}/predictions/merged_products/NeurOST_SSH-SST_{zone}_swon_s6lr_test/*_{date:%Y%m%d}_*.nc"))[-1]
        lon = g.lon.values % 360
        with xr.open_dataset(nc) as c:
            c = c[["ugos", "vgos", "sn", "ss", "zeta"]].isel(time=0).sel(longitude=slice(lon.min() - 1, lon.max() + 1),
                                                                         latitude=slice(g.lat.min() - 1, g.lat.max() + 1)).load()
        c["w"] = c.sn ** 2 + c.ss ** 2 - c.zeta ** 2
        c["v"] = np.hypot(c.ugos, c.vgos)
        q = c[["w", "v"]].interp(longitude=xr.DataArray(lon, dims="p"), latitude=xr.DataArray(g.lat.values, dims="p"))
        g["v"], g["w"] = q.v.values, q.w.values
        with xr.open_dataset(f.iat[0]) as s:
            la, lo, ctd = s.latitude.values, s.longitude.values % 360, s.cross_track_distance.values
        ctd = np.broadcast_to(ctd, la.shape)
        ok = np.isfinite(la) & np.isfinite(ctd) & (la > g.lat.min() - .5) & (la < g.lat.max() + .5) & (np.abs(lo - lon.mean()) < 15)
        k = np.cos(np.radians(g.lat.mean()))
        d, i = cKDTree(np.c_[lo[ok] * k, la[ok]] * 111).query(np.c_[lon * k, g.lat.values] * 111)
        assert d.max() < 5, (f.iat[0], d.max())
        dist = np.abs(ctd[ok][i]); g["dist"] = dist / 1000 if dist.max() > 1000 else dist
        blocs.append(g)
    n = len(df)
    df = pd.concat(blocs, ignore_index=True)
    df = df[np.isfinite(df.v) & np.isfinite(df.w)].reset_index(drop=True)
    print(zone, "points gardés", len(df), "/", n, "| dist", round(df.dist.min(), 1), round(df.dist.max(), 1))
    df["vitesse"] = pd.qcut(df.v, 3, labels=CLASSES["vitesse"]).astype(str)
    df["distance"] = pd.qcut(df.dist, 3, labels=CLASSES["distance"]).astype(str)
    s = df.w.std()
    df["ow"] = np.select([df.w < -.2 * s, df.w > .2 * s], ["cœur", "cisaillement"], "fond")
    print("  bornes vitesse", df.v.quantile([1/3, 2/3]).round(3).tolist(), "m/s | distance", df.dist.quantile([1/3, 2/3]).round(1).tolist(), "km")
    df.to_parquet(f"{OUT}/points_regimes_{zone}.parquet")
    return df


def moments(x):
    """Par passage : n, Σer², Σef², Σer·ef, Σer, Σef (suffisant pour tout recalculer)."""
    er, ef = x.reference - x.swot, x[MODELE] - x.swot
    t = pd.DataFrame(dict(exemple=x.exemple, periode=x.periode, n=1., rr=er**2, ff=ef**2, rf=er*ef, r=er, f=ef))
    return t.groupby(["periode", "exemple"]).sum()


def evaluer(T):
    """T : (..., periode, 6). Poids ajusté sur les autres périodes. Renvoie gain global, gains par période, w, RMSE de la référence et combinée."""
    n, rr, ff, rf = [T[..., i] for i in range(4)]
    RR, FF, RF = [a.sum(-1, keepdims=True) - a for a in (rr, ff, rf)]
    w = (FF - RF) / (RR + FF - 2 * RF)
    c = w**2 * rr + (1 - w)**2 * ff + 2 * w * (1 - w) * rf
    return 100 * (1 - np.sqrt(c.sum(-1) / rr.sum(-1))), 100 * (1 - np.sqrt(c / rr)), w, c.sum(-1)


rng = np.random.default_rng(0)
lignes, donnees, tirages = [], {}, {}
for zone in META:
    df = donnees[zone] = decrire(zone)
    pers = sorted(df.periode.unique())
    ids = {p: np.sort(df.exemple[df.periode == p].unique()) for p in pers}
    # mêmes tirages de passages pour toutes les classes d'une zone
    tir = {p: rng.integers(0, len(ids[p]), (NB, len(ids[p]))) for p in pers}
    for var, cl in [("tout", ["tout"])] + list(CLASSES.items()):
        sommes = 0; sommesb = 0
        for nom in cl:
            x = df if var == "tout" else df[df[var] == nom]
            m = moments(x)
            A = [m.loc[p].reindex(ids[p]).fillna(0).values for p in pers]
            T = np.stack([a.sum(0) for a in A])
            B = np.stack([A[i][tir[p]].sum(1) for i, p in enumerate(pers)], 1)
            g, gp, w, c = evaluer(T); gb, _, _, cb = evaluer(B)
            t = T.sum(0); n, rr, ff, rf, r, f = t
            rho = (rf - r*f/n) / np.sqrt((rr - r*r/n) * (ff - f*f/n))
            sommes = sommes + np.array([c, rr]); sommesb = sommesb + np.array([cb, B[..., 1].sum(-1)])
            lo, hi = np.percentile(gb, [2.5, 97.5])
            lignes.append(dict(zone=zone, variable=var, classe=nom, n_points=int(n), n_passages=x.exemple.nunique(), rmse_ref=100*np.sqrt(rr/n),
                rmse_ft=100*np.sqrt(ff/n), rho=rho, seuil=np.sqrt(rr/ff), marge=np.sqrt(rr/ff) - rho, w_ref=w.mean(), gain=g, ic_bas=lo, ic_haut=hi,
                gain_variance=100*(1-(1-g/100)**2), **{f"gain {p}": v for p, v in zip(pers, gp)}))
        if var != "tout":       # un poids par classe : gain total sur le patch
            gt = 100*(1-np.sqrt(sommes[0]/sommes[1])); gtb = 100*(1-np.sqrt(sommesb[0]/sommesb[1]))
            lo, hi = np.percentile(gtb, [2.5, 97.5])
            print(f"  {zone} un poids par classe de {var}: gain total {gt:.2f} % [{lo:.2f} ; {hi:.2f}]")
res = pd.DataFrame(lignes)
gc = [c for c in res if c.startswith("gain ")]
res["critere_patch"] = (res.ic_bas > 0) & (res.gain > SEUIL) & (res[gc] > 0).all(axis=1)
res["retenue"] = res.groupby(["variable", "classe"]).critere_patch.transform("all")
res.to_csv(f"{OUT}/regimes.csv", index=False)
pd.set_option("display.width", 250)
print(res.round(2).to_string(index=False))

fig, ax = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
for a, var in zip(ax, CLASSES):
    for k, z in enumerate(META):
        r = res[(res.zone == z) & (res.variable == var)]
        a.errorbar(np.arange(3) + .16*(k-.5), r.gain, [r.gain-r.ic_bas, r.ic_haut-r.gain], fmt="o", color=COUL[z], capsize=3, label=NOMS[z])
    a.axhline(0, color="k", lw=.8); a.axhline(SEUIL, color="grey", ls="--", lw=1)
    a.text(2.45, SEUIL, "seuil 2 %", ha="right", va="bottom", color="grey", fontsize=9)
    a.set_xticks(range(3), CLASSES[var]); a.set_xlim(-.5, 2.5); a.set_title(TITRES[var]); a.spines[["top", "right"]].set_visible(False)
ax[0].set_ylabel("Gain de RMSE sur la référence (%)"); ax[0].legend(frameon=False)
fig.tight_layout(); fig.savefig(f"{FIG}/gain_par_regime.png", dpi=180); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
for a, z in zip(ax, META):
    df = donnees[z]; m = moments(df); pers = list(m.index.unique(0))
    _, _, w, _ = evaluer(np.stack([m.loc[p].values.sum(0) for p in pers]))
    er, ef = (df.reference - df.swot).values, (df[MODELE] - df.swot).values
    wp = df.periode.map(dict(zip(pers, w))).values
    t = pd.DataFrame(dict(x=np.floor(df.lon*2)/2, y=np.floor(df.lat*2)/2, r=er**2, c=(wp*er+(1-wp)*ef)**2, e=df.exemple))
    t = t.groupby(["y", "x"]).agg(r=("r", "sum"), c=("c", "sum"), e=("e", "nunique"))
    t = t[t.e >= 5]; q = (100*(1-np.sqrt(t.c/t.r))).unstack()
    q = q.reindex(index=np.arange(q.index.min(), q.index.max()+.1, .5), columns=np.arange(q.columns.min(), q.columns.max()+.1, .5))
    im = a.pcolormesh(q.columns+.25, q.index+.25, q.values, cmap="RdBu", vmin=-10, vmax=10)
    a.set_title(f"{NOMS[z]} (mailles vues par 5 passages ou plus)"); a.set_aspect(1/np.cos(np.radians(37))); a.set_xlabel("Longitude (°)"); a.set_ylabel("Latitude (°)")
fig.colorbar(im, ax=ax, label="Gain de RMSE (%) : bleu = la combinaison est meilleure", extend="both")
fig.savefig(f"{FIG}/carte_gain.png", dpi=180)
