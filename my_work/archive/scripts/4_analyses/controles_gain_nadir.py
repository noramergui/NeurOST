"""Deux contrôles sur le gain de la combinaison près du nadir (suite de analyse_regimes.py).

Contrôle 1 : le fine-tuning (SST 30 j multi patch, poids inchangés) reçoit le nadir swon (ssha_unfiltered, sans correction LWE)
             au lieu de ssh_corr. ATTENTION : il a été entraîné avec ssh_corr.
Contrôle 2 : correction simple, sans réseau ni KaRIn en entrée : référence + beta(distance) x r, où r est l'écart (nadir − référence)
             lissé le long de la trace (noyau gaussien d'échelle s, 5/10/20/40 km). beta et s sont ajustés sur les deux autres périodes.
Toutes les combinaisons : régression linéaire par tranche de distance, ajustée sur les deux autres périodes, évaluée sur la 3e.
IC à 95 % : 1000 tirages de passages dans chaque période, coefficients réajustés (s fixé à sa valeur choisie).
Vérification : l'image d'entrée reconstruite avec ssh_corr doit redonner celle du jeu de données.
Lancer depuis la racine :  CUDA_VISIBLE_DEVICES=1 python my_work/scripts/4_analyses/controles_gain_nadir.py
Sorties : my_work/donnees/analyses/combinaison/controles_nadir.csv, controles_nadir_points_<zone>.parquet
          my_work/figures/10_pseudo_fauchee_regimes/controles_nadir.png
"""
import glob, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, torch, xarray as xr
from scipy import stats
R = "/home/nora/projects/NeurOST"
sys.path += [R, f"{R}/src", *[f"{R}/my_work/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
from dataset_swot import SwotNadirKarinDataset
from src.interp_utils import ll2xyz, transformer_ll2xyz
from src.simvp_model import SimVP_Model_no_skip_sst
from src.pytorch_losses import interpolate_values

D = f"{R}/my_work/donnees"; OUT = f"{D}/analyses/combinaison"
L, N, J, STD, MOY = 960e3, 128, 15, 0.0986, 0.074
ECH = [5, 10, 20, 40]
BORNES = np.array([0, 8, 12, 16, 20, 24, 28, 32, 40, 50, 70])
ZONES = {
    "GS": dict(npz=f"{D}/exemples_GS_feuille23.npz", csv=f"{D}/exemples_GS_feuille23.csv", sst=f"{D}/sst_GS_pavage_f23", feuille=8,
               G=np.load(f"{R}/input_data/coord_grids_gulfstream.npy")[23]),
    "Kuro": dict(npz=f"{D}/exemples_Kuro_single.npz", csv=f"{D}/exemples_Kuro_single.csv", sst=f"{D}/sst_Kuro_single", feuille=None,
                 G=np.load(f"{D}/coord_grids_Kuro_single.npy")[0])}
NOMS = {"GS": "Gulf Stream", "Kuro": "Kuroshio"}


def image(lon, lat, v, lon0, lat0):
    x, y, z = ll2xyz(lat, (lon - lon0 + 180) % 360 - 180, 0, lat0, 0, 0, transformer_ll2xyz)
    d = (z > -1e6) & (np.abs(x) < L / 2) & (np.abs(y) < L / 2)
    m = np.rot90(stats.binned_statistic_2d(x[d], y[d], v[d], statistic="mean", bins=N, range=[[-L/2, L/2]]*2)[0]).copy()
    m[np.isnan(m)] = 0
    return m.astype(np.float32)


def preparer(zone):
    Z = ZONES[zone]; G = Z["G"]; lon0, lat0 = G[63:65, 63:65, 0].mean(), G[63:65, 63:65, 1].mean()
    boite = (G[..., 0].min() - .1, G[..., 0].max() + .1, G[..., 1].min() - .1, G[..., 1].max() + .1)
    opt = dict(sst_feuille=Z["feuille"]) if Z["feuille"] is not None else {}
    jeu = SwotNadirKarinDataset(jeu="test", npz_path=Z["npz"], csv_path=Z["csv"], sst_prefix=Z["sst"], use_sst=True, sst_jours="tous", **opt)
    m = SimVP_Model_no_skip_sst(in_shape=(30, 2, N, N), model_type="gsta", hid_S=8, hid_T=128, drop=0.2, drop_path=0.15).cuda()
    sd = torch.load(f"{R}/my_work/runs/experience_sst/poids_ssh_sst_B.pt", map_location="cuda", weights_only=False)
    sd = sd.get("model_state_dict", sd)
    m.load_state_dict({k.removeprefix("module."): v for k, v in sd.items()}); m.eval()
    P = pd.read_parquet(f"{OUT}/points_regimes_{zone}.parquet")
    blocs, emax, nd, ecarts, dif = [], 0, 0, [], 0
    for i in range(len(jeu)):
        with xr.open_dataset(jeu.meta.fichier.iat[i]) as ds:
            l, p = ds.i_num_line.values, ds.i_num_pixel.values
            lo, la = (ds.longitude.values[l, p] + 180) % 360 - 180, ds.latitude.values[l, p]
            sw = ds.ssha_unfiltered.values[l, p]
            co = sw - (ds.LongWavelenghtError_cnst_swot_karin + ds.LongWavelenghtError_lin_swot_karin).values[l, p]
        ok = np.isfinite(co) & np.isfinite(sw) & (la > boite[2]) & (la < boite[3]) & (((lo - boite[0]) % 360) < boite[1] - boite[0])
        lo, la, sw, co = lo[ok], la[ok], sw[ok], co[ok]
        ic, isw = image(lo, la, co, lon0, lat0), image(lo, la, sw, lon0, lat0)
        o = jeu.entrees[i]; nd += int(((ic != 0) != (o != 0)).sum()); b = (ic != 0) & (o != 0); emax = max(emax, np.abs(ic - o)[b].max())
        ecarts.append(sw - co)
        x, y = jeu[i]; xs = x.clone(); t = isw.copy(); r = t != 0; t[r] = (t[r] - MOY) / STD; xs[J, 0] = torch.from_numpy(t)
        c = y[J][y[J, :, 2] != 0]
        with torch.no_grad():
            f = [interpolate_values(m(v[None].cuda())[:, J], c[None, :, :2].cuda())[0].cpu().numpy() * STD + MOY for v in (x, xs)]
        g = P[P.exemple == i + 1]
        tous = pd.DataFrame(dict(c0=c[:, 2].numpy() * STD + MOY, ftc=f[0], fts=f[1]))
        # points_regimes peut avoir perdu quelques points (carte absente) : appariement par lon/lat recalculées
        from scipy.ndimage import map_coordinates
        cn = c.numpy(); lon = map_coordinates(G[..., 0], [cn[:, 1], cn[:, 0]], order=1); lat = map_coordinates(G[..., 1], [cn[:, 1], cn[:, 0]], order=1)
        cle = pd.DataFrame(dict(lon=lon, lat=lat)).round(6); k = pd.Series(range(len(lon)), index=pd.MultiIndex.from_frame(cle))
        idx = k.loc[pd.MultiIndex.from_frame(g[["lon", "lat"]].round(6))].values
        dif = max(dif, np.abs(tous.ftc.values[idx] - g.sst30_multi.values).max(), np.abs(tous.c0.values[idx] - g.swot.values).max())
        out = g[["exemple", "periode", "lon", "lat", "dist", "swot", "reference"]].copy()
        out["ftc"], out["fts"] = tous.ftc.values[idx], tous.fts.values[idx]
        nc = sorted(glob.glob(f"{R}/predictions/merged_products/NeurOST_SSH-SST_{zone}_swon_s6lr_test/*_{pd.Timestamp(jeu.meta.t_debut.iat[i]):%Y%m%d}_*.nc"))[-1]
        with xr.open_dataset(nc) as ct:
            rn = ct.sla.isel(time=0).sel(longitude=slice(lo.min() % 360 - 1, lo.max() % 360 + 1), latitude=slice(la.min() - 1, la.max() + 1)).load().interp(
                longitude=xr.DataArray(lo % 360, dims="p"), latitude=xr.DataArray(la, dims="p")).values
        v = np.isfinite(rn); k0 = np.cos(np.radians(la.mean()))
        d2 = ((((out.lon.values[:, None] - lo[None, v] + 180) % 360 - 180) * k0 * 111.2)**2 + ((out.lat.values[:, None] - la[None, v]) * 111.2)**2)
        d2 = d2 - d2.min(1, keepdims=True)                    # évite les sous-débordements ; noyau normalisé
        for s in ECH:
            w = np.exp(-d2 / (2*s*s)); w /= w.sum(1, keepdims=True)
            out[f"rs{s}"], out[f"rc{s}"] = w @ (sw[v] - rn[v]), w @ (co[v] - rn[v])
        blocs.append(out)
    e = np.concatenate(ecarts)
    print(f"{zone}: image reconstruite vs jeu de données : écart max {emax:.1e} m, {nd} cases différentes ; FT/cible vs fichier de points : {dif:.1e} m ; "
          f"swon − ssh_corr au nadir : moyenne {100*e.mean():.2f} cm, écart type {100*e.std():.2f} cm")
    df = pd.concat(blocs, ignore_index=True); df.to_parquet(f"{OUT}/controles_nadir_points_{zone}.parquet")
    return df


COL = ["ftc", "fts"] + [f"rs{s}" for s in ECH] + [f"rc{s}" for s in ECH]
K = len(COL) + 1
def grams(df, pers, ids):
    """Par période : (passage, tranche, K, K), somme des produits de [y, ftc−ref, fts−ref, r...]."""
    X = np.c_[df.swot - df.reference, df.ftc - df.reference, df.fts - df.reference, df[COL[2:]].values]
    b = np.digitize(df.dist, BORNES) - 1
    A = {p: np.zeros((len(ids[p]), len(BORNES)-1, K, K)) for p in pers}
    for (p, e, q), ix in df.groupby(["periode", "exemple", b]).indices.items():
        A[p][np.searchsorted(ids[p], e), q] = X[ix].T @ X[ix]
    return A


def sse(T, f):
    """T : (..., période, tranche, K, K). SSE hors échantillon par (période, tranche) avec les régresseurs f."""
    Tr = T.sum(-4, keepdims=True) - T
    if not f: return T[..., 0, 0]
    g = Tr[..., f, :][..., :, f]; g = g + 1e-9 * np.eye(len(f)) * np.trace(g, axis1=-2, axis2=-1)[..., None, None]
    b = np.linalg.solve(g, Tr[..., f, 0][..., None])[..., 0]
    q = T[..., f, :][..., :, f]
    return T[..., 0, 0] - 2 * (b * T[..., f, 0]).sum(-1) + np.einsum("...i,...ij,...j", b, q, b)


def sse_train(T, f):
    Tr = T.sum(-4, keepdims=True) - T
    g = Tr[..., f, :][..., :, f]; b = np.linalg.solve(g, Tr[..., f, 0][..., None])[..., 0]
    return (Tr[..., 0, 0] - (b * Tr[..., f, 0]).sum(-1)).sum(-1)          # par période tenue de côté


rng = np.random.default_rng(0); lignes, profils = [], {}
for zone in ZONES:
    df = preparer(zone); pers = sorted(df.periode.unique()); ids = {p: np.sort(df.exemple[df.periode == p].unique()) for p in pers}
    A = grams(df, pers, ids); T = np.stack([A[p].sum(0) for p in pers])
    tir = {p: rng.integers(0, len(ids[p]), (1000, len(ids[p]))) for p in pers}
    B = np.stack([A[p][tir[p]].sum(1) for p in pers], 1)
    i = {c: k + 1 for k, c in enumerate(COL)}
    # échelle de lissage : choisie par période tenue de côté, sur l'erreur d'ajustement des deux autres
    ech = {}
    for n in ("rs", "rc"):
        best = np.argmin([sse_train(T, [i[f"{n}{s}"]]) for s in ECH], 0); ech[n] = [f"{n}{ECH[k]}" for k in best]
    print(zone, "échelles choisies (par période tenue de côté)", ech)
    MOD = {"FT (ssh_corr)": ["ftc"], "FT (swon)": ["fts"], "simple (swon)": ["rs"], "simple (ssh_corr)": ["rc"],
           "simple (swon) + FT (swon)": ["rs", "fts"], "simple (ssh_corr) + FT (ssh_corr)": ["rc", "ftc"]}
    def calc(M, f):
        return np.stack([sse(M, [i[ech[c][k] if c in ech else c] for c in f])[..., k, :] for k in range(len(pers))], -2)
    S = {n: (calc(T, f), calc(B, f)) for n, f in MOD.items()}
    r0, r0b = T[..., 0, 0], B[..., 0, 0]
    profils[zone] = {n: 100*(1 - np.sqrt(a.sum(0) / r0.sum(0))) for n, (a, _) in S.items()}
    reg = {"≤ 24 km": BORNES[1:] <= 24, "toute la fauchée": BORNES[1:] <= 70, "12–24 km": (BORNES[:-1] >= 12) & (BORNES[1:] <= 24)}
    for z, sel in reg.items():
        def G(a, r): return 100 * (1 - np.sqrt(a[..., sel].sum((-1, -2)) / r[..., sel].sum((-1, -2))))
        gb = {}
        for n, (a, ab) in S.items():
            gb[n] = G(ab, r0b); pp = 100*(1-np.sqrt(a[:, sel].sum(-1)/r0[:, sel].sum(-1)))
            lignes.append(dict(zone=zone, region=z, methode=n, gain=G(a, r0), bas=np.percentile(gb[n], 2.5), haut=np.percentile(gb[n], 97.5), min_periode=pp.min()))
        for n, m in [("FT (swon)", "FT (ssh_corr)"), ("FT (swon)", "simple (swon)"), ("FT (ssh_corr)", "simple (ssh_corr)"),
                     ("simple (swon) + FT (swon)", "simple (swon)"), ("simple (ssh_corr) + FT (ssh_corr)", "simple (ssh_corr)")]:
            d = gb[n] - gb[m]; da = S[n][0][:, sel].sum(-1); db = S[m][0][:, sel].sum(-1); q = r0[:, sel].sum(-1)
            lignes.append(dict(zone=zone, region=z, methode=f"Δ {n} − {m}", gain=G(S[n][0], r0)-G(S[m][0], r0), bas=np.percentile(d, 2.5), haut=np.percentile(d, 97.5),
                               min_periode=(100*(np.sqrt(db/q)-np.sqrt(da/q))).min()))
    n_nadir = df
    for c in ("ftc", "fts"):
        print("  RMSE", c, round(100*np.sqrt(((df[c]-df.swot)**2).mean()), 2), "| ≤24 km", round(100*np.sqrt(((df[c]-df.swot)**2)[df.dist <= 24].mean()), 2))
res = pd.DataFrame(lignes); res.to_csv(f"{OUT}/controles_nadir.csv", index=False)
pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 80)
print(res.round(2).to_string(index=False))
for z in profils: print(z); print(pd.DataFrame(profils[z], index=[f"{a}-{b}" for a, b in zip(BORNES[:-1], BORNES[1:])]).round(1).to_string())
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
ST = {"FT (ssh_corr)": ("#00b894", "-"), "FT (swon)": ("#00b894", "--"), "simple (ssh_corr)": ("#257de0", "-"), "simple (swon)": ("#257de0", "--"),
      "simple (ssh_corr) + FT (ssh_corr)": ("#222222", "-"), "simple (swon) + FT (swon)": ("#222222", "--")}
for a, z in zip(ax, profils):
    x = (BORNES[:-1] + BORNES[1:]) / 2
    for n, v in profils[z].items(): a.plot(x, v, color=ST[n][0], ls=ST[n][1], marker="o", ms=4, label=n)
    a.axhline(0, color="k", lw=.8); a.set_title(NOMS[z]); a.set_xlabel("Distance à la trace nadir (km)"); a.spines[["top", "right"]].set_visible(False)
ax[0].set_ylabel("Gain de RMSE sur la référence (%)"); ax[1].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(f"{R}/my_work/figures/10_pseudo_fauchee_regimes/controles_nadir.png", dpi=180)
