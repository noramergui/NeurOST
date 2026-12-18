"""Figures Açores pour le deck -> my_work/figures/6_acores/ : patchs_acores.png, courbes_gs_acores.png, sorties_acores.png. Lancer depuis la racine."""
import glob, json, os, sys
import matplotlib
matplotlib.use("Agg")
import cartopy.crs as ccrs, cartopy.feature as cf
import matplotlib.pyplot as plt, matplotlib.patheffects as pe
import numpy as np, pandas as pd, torch, xarray as xr
from matplotlib.lines import Line2D
from scipy.ndimage import map_coordinates
R = "/home/nora/projects/NeurOST"; D = f"{R}/my_work/donnees"; RU = f"{R}/my_work/runs"; F = f"{R}/my_work/figures/6_acores"
sys.path += [R, f"{R}/src", *[f"{R}/my_work/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
from dataset_swot import SwotNadirKarinDataset
from src.simvp_model import SimVP_Model_no_skip_sst
from src.pytorch_losses import interpolate_values
TEAL, ORANGE, BLEU, GRIS, NOIR = "#087E8B", "#E07A1F", "#257de0", "#5C6B73", "#14232E"; v = lambda x: f"{x:.2f}".replace(".", ",")
plt.rcParams.update({"font.size": 14, "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlecolor": "#0B3954", "axes.edgecolor": GRIS})
A, S = np.load(f"{D}/coord_grids_Azo_pavA.npy"), np.load(f"{D}/coord_grids_Azo_single.npy")[0]

# 1. patchs, sans fond
def bord(g): b = np.concatenate([g[0], g[:, -1], g[-1, ::-1], g[::-1, 0]]); return b[:, 0], b[:, 1]
P = ccrs.PlateCarree(); fig = plt.figure(figsize=(11, 8), layout="constrained"); ax = fig.add_subplot(projection=P); ax.set_extent([-41, -16, 21, 41], P)
ax.add_feature(cf.NaturalEarthFeature("physical", "land", "10m"), facecolor="#D9D4C6", edgecolor=GRIS, lw=.6)
g = ax.gridlines(draw_labels=True, color="#C9D3DA", lw=.5, ls=":"); g.top_labels = g.right_labels = False
for k, q in enumerate(A):
    ax.plot(*bord(q), color=ORANGE, lw=3.5, transform=P); ax.text(q[..., 0].mean() + (-3 if k % 2 == 0 else 3), q[..., 1].mean() + (-2 if k < 2 else 2), str(k + 1), fontsize=30, weight="bold", color=ORANGE, ha="center", va="center", transform=P)
ax.plot(*bord(S), color=TEAL, lw=4, ls="--", transform=P)
fig.legend([Line2D([], [], color=ORANGE, lw=4), Line2D([], [], color=TEAL, lw=4, ls="--")], ["Multi patch : 4 patchs d'entraînement (921 exemples)", "Single patch (225 exemples), et validation / test de tous les modèles"], loc="outside lower center", frameon=False)
fig.savefig(f"{F}/patchs_acores.png", dpi=200); plt.close(fig)

# 2. loss et validation : Gulf Stream, Açores
fig, ax = plt.subplots(2, 2, figsize=(14, 9), layout="constrained", sharex=True); x = np.arange(1, 31) * 100; xv = np.arange(31) * 100
def tracer(l, runs, c, nom, ls="-"):
    for a, X, Y in ((ax[l, 0], x, [r["loss_train"] for r in runs]), (ax[l, 1], xv, [r["rmse_val"] for r in runs])):
        Y = np.array(Y); a.fill_between(X, Y.min(0), Y.max(0), color=c, alpha=.15, lw=0); a.plot(X, Y.mean(0), color=c, lw=2.4, ls=ls, label=nom)
gs = json.load(open(f"{RU}/experience_sst/final.json"))["runs"]
for j, c, n in (("A", TEAL, "single patch"), ("B", ORANGE, "multi patch")): tracer(0, [r for r in gs if r["modele"] == "ssh_sst" and r["jeu"] == j], c, f"{n} (3 graines)")
lit = lambda n: json.load(open(f"{RU}/experience_azores_sst30/{n}_g0.json"))
for n, c, t, ls in (("S1", TEAL, "single patch", "-"), ("A1", ORANGE, "multi patch", "-"), ("A2", BLEU, "multi patch, départ : modèle Gulf Stream", "--")): tracer(1, [lit(n)], c, t, ls)
for l, zone, f in ((0, "Gulf Stream", "evaluation_reference"), (1, "Açores", "evaluation_autre_patch/Azo")):
    q = json.load(open(f"{RU}/{f}/resume.json"))["rmse_globale_cm"]; ref = [w for k, w in q.items() if k.startswith("NeurOST référence")][0]
    ax[l, 1].axhline(ref, color=NOIR, ls=":"); ax[l, 1].text(2980, ref, f"référence (périodes de test) : {v(ref)} cm", ha="right", va="bottom", fontsize=12)
    ax[l, 0].set_title(f"{zone} : loss d'entraînement", loc="left"); ax[l, 1].set_title(f"{zone} : RMSE de validation (cm)", loc="left"); ax[l, 0].set_ylabel("MSE normalisée"); ax[l, 0].legend(frameon=False, fontsize=12); ax[l, 0].set_ylim(0)
for a in ax.flat: a.grid(color="#E4E9EC"); a.set_axisbelow(True); a.set_xlim(0, 3000)
for a in ax[1]: a.set_xlabel("pas d'apprentissage")
fig.savefig(f"{F}/courbes_gs_acores.png", dpi=200); plt.close(fig)

# 3. cartes de sortie : passage de test choisi = plus grand écart type de la SSH KaRIn
ds = SwotNadirKarinDataset(jeu="test", npz_path=f"{D}/exemples_Azo_single.npz", csv_path=f"{D}/exemples_Azo_single.csv", sst_prefix=f"{D}/sst_Azo_single", use_sst=True, sst_jours="tous")
std = pd.read_parquet(f"{RU}/experience_azores_sst30/test_A1_g0.parquet").groupby("exemple").swot.std().mul(100); print(std.describe().round(1).to_dict(), std.nlargest(5).round(1).to_dict())
n = int(sys.argv[1]) if len(sys.argv) > 1 else int(std.idxmax()); X, y = ds[n - 1]; c = y[15][y[15, :, 2] != 0]; date = pd.Timestamp(ds.meta.t_debut.iat[n - 1]); swot = c[:, 2].numpy() * .0986 + .074
def modele(p):
    m = SimVP_Model_no_skip_sst(in_shape=(30, 2, 128, 128), model_type="gsta", hid_S=8, hid_T=128, drop=.2, drop_path=.15).cuda(); sd = torch.load(p, map_location="cuda", weights_only=False); sd = sd.get("model_state_dict", sd)
    m.load_state_dict({k.removeprefix("module."): w for k, w in sd.items()}); m.eval()
    with torch.no_grad(): return interpolate_values(m(X[None].cuda())[:, 15], c[None, :, :2].cuda())[0].cpu().numpy() * .0986 + .074
lon, lat = [map_coordinates(S[..., k], [c[:, 1].numpy(), c[:, 0].numpy()], order=1) for k in (0, 1)]
with xr.open_dataset(sorted(glob.glob(f"{R}/predictions/merged_products/NeurOST_SSH-SST_Azo_swon_s6lr_test/*_{date:%Y%m%d}_*.nc"))[-1]) as m: ref = m.sla.isel(time=0).interp(longitude=xr.DataArray(lon % 360, dims="p"), latitude=xr.DataArray(lat, dims="p")).values
M = [("Référence\n(2 satellites)", ref), ("Modèle Gulf Stream\n(sans réentraînement)", modele(f"{RU}/experience_sst/poids_ssh_sst_B.pt")), ("Réentraîné aux Açores\nsingle patch", modele(f"{RU}/experience_azores_sst30/poids_S1_g0.pt")), ("Réentraîné aux Açores\nmulti patch", modele(f"{RU}/experience_azores_sst30/poids_A1_g0.pt"))]
px, py = np.rint(c[:, 0].numpy()).astype(int), np.rint(c[:, 1].numpy()).astype(int); mid = np.median(swot)
def img(w): I = np.full((128, 128), np.nan); I[py, px] = w; return I
x0, x1, y0, y1 = px.min() - 6, px.max() + 6, py.max() + 4, py.min() - 4
q = np.ceil(np.percentile(abs(swot - mid), 98) * 20) / 20; qe = max(.05, np.ceil(max(np.percentile(abs(w - swot), 99) for _, w in M) * 20) / 20)
plt.rcParams["axes.titlesize"] = 13; fig, ax = plt.subplots(2, 5, figsize=(17, 10), layout="constrained"); nad = ds.entrees[n - 1].astype(float).copy(); nad[nad == 0] = np.nan
ks = dict(cmap="RdBu_r", vmin=-q, vmax=q); ke = dict(cmap="PuOr_r", vmin=-qe, vmax=qe)
i1 = ax[0, 0].imshow(nad - mid, **ks); ax[0, 0].set_title("Entrée : trace nadir", loc="left"); ax[1, 0].imshow(img(swot - mid), **ks); ax[1, 0].set_title("Vérité : KaRIn", loc="left")
for k, (t, w) in enumerate(M, 1):
    ax[0, k].imshow(img(w - mid), **ks); ax[0, k].set_title(t, loc="left"); i2 = ax[1, k].imshow(img(w - swot), **ke); e = 100 * np.sqrt(np.mean((w - swot) ** 2)); ax[1, k].set_title(f"erreur : RMSE {v(e)} cm", loc="left"); print(t.replace("\n", " "), round(e, 2))
for a in ax.flat: a.set_xlim(x0, x1); a.set_ylim(y0, y1); a.set_xticks([]); a.set_yticks([]); a.grid(False)
fig.colorbar(i1, ax=ax[0], label="SSH, médiane KaRIn retirée (m)", shrink=.85, extend="both"); fig.colorbar(i2, ax=ax[1], label="prédiction − KaRIn (m)", shrink=.85, extend="both")
fig.savefig(f"{F}/sorties_acores.png", dpi=170); print("exemple", n, date, "écart type", std[n], "échelles", q, qe, os.path.basename(ds.meta.fichier.iat[n - 1]))
