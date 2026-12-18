"""Figures de la présentation aux encadrants (my_work/presentations/encadrants/figures/).

Aucune mention de « feuille 23 » dans les images : on parle du patch Gulf Stream (single patch) et de la zone
d'évaluation. Couleurs : single patch (A) en teal, multi patch (B) en orange, comme partout ailleurs.
Lancer depuis la racine du projet :  python my_work/presentations/figures_encadrants.py [maillage calendrier courbes sorties hp]
(sans argument : toutes les figures dont les données existent).
"""
import json
import os
import sys

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

R = "/home/nora/projects/NeurOST"
D = f"{R}/my_work/donnees"
OUT = f"{R}/my_work/presentations/encadrants/figures"
X1 = f"{R}/my_work/runs/experience1"
TEAL, ORANGE, NAVY, REF, GREY, INK = "#087E8B", "#E07A1F", "#0B3954", "#8AA3B5", "#5C6B73", "#1B2631"
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY, "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY,
                     "axes.titlecolor": NAVY, "axes.titlesize": 14, "axes.titleweight": "bold",
                     "axes.grid": True, "grid.color": "#DDE4E9", "grid.linewidth": 0.6,
                     "legend.frameon": False, "legend.fontsize": 12, "axes.axisbelow": True})
fr = lambda v: f"{v:.2f}".replace(".", ",")
PC = ccrs.PlateCarree()
QUOI = sys.argv[1:] or ["pavage", "maillage", "calendrier", "courbes", "sorties", "hp"]
G23 = np.load(f"{R}/input_data/coord_grids_gulfstream.npy")[23]
EXEMPLE = "SWOT_L3_LR_SSH_Expert_010_451_20240210T021041_20240210T030208_v3.0.nc"   # passage du 10/02/2024 (test)


def sauver(fig, nom):
    fig.savefig(f"{OUT}/{nom}", dpi=200)
    plt.close(fig)
    print("écrit", nom)


def contour(c):
    e = np.concatenate([c[0, :], c[:, -1], c[-1, ::-1], c[::-1, 0]])
    return e[:, 0], e[:, 1]


# ---------- 1. projection et maillage ----------
if "maillage" in QUOI:
    np.save(f"/tmp/grille_f23_neurost.npy", G23[None])
    sys.argv = ["", "/tmp/grille_f23_neurost.npy"]
    sys.path += [R, *[f"{R}/my_work/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
    from archive import construire_dataset_GS_seuil75 as cd
    from scipy import stats
    ds = xr.open_dataset(f"/data1/data/obs/level3/SWOT/V-3/{EXEMPLE}")
    lon = (ds.longitude.values + 180) % 360 - 180
    lat = ds.latitude.values
    ssh = ds.ssha_unfiltered.values - ds.LongWavelenghtError_cnst_swot_karin.values - ds.LongWavelenghtError_lin_swot_karin.values
    nad = np.zeros(ssh.shape, bool); nad[ds.i_num_line.values, ds.i_num_pixel.values] = True
    ds.close()
    ok = np.isfinite(ssh)
    lon, lat, ssh, nad = lon[ok], lat[ok], ssh[ok], nad[ok]
    x, y, dedans = cd.projeter(lon, lat, *cd.CENTRES[0])
    lon, lat, ssh, nad, x, y = lon[dedans], lat[dedans], ssh[dedans], nad[dedans], x[dedans] / 1e3, y[dedans] / 1e3
    V = 0.5
    fig = plt.figure(figsize=(15, 5.2), constrained_layout=True)
    # (a) le patch sur la carte, avec une ligne de grille toutes les 16 cases (120 km)
    ax = fig.add_subplot(1, 3, 1, projection=ccrs.Mercator(central_longitude=-60))
    ax.set_extent([-67.5, -52, 31.5, 43.5], crs=PC)
    ax.add_feature(cfeature.NaturalEarthFeature("physical", "land", "10m"), facecolor="#E8E4DA", edgecolor="none")
    ax.add_feature(cfeature.NaturalEarthFeature("physical", "coastline", "10m"), facecolor="none", edgecolor=GREY, lw=0.5)
    for k in range(0, 129, 16):
        i = min(k, 127)
        ax.plot(G23[i, :, 0], G23[i, :, 1], color="#B9C6CF", lw=0.6, transform=PC)
        ax.plot(G23[:, i, 0], G23[:, i, 1], color="#B9C6CF", lw=0.6, transform=PC)
    ax.plot(*contour(G23), color=TEAL, lw=2, transform=PC)
    k = ~nad
    ax.scatter(lon[k][::7], lat[k][::7], c=ssh[k][::7], s=1, cmap="RdBu_r", vmin=-V, vmax=V, transform=PC, rasterized=True)
    ax.plot(lon[nad], lat[nad], "k.", ms=1.5, transform=PC)
    ax.set_title("1. Patch de 960 km\n(plan tangent, 128 × 128 cases)", loc="left", fontsize=13)
    # (b) zoom : points bruts et cases de 7,5 km
    i0 = np.argmin(np.hypot(x[nad], y[nad]))
    xc, yc = x[nad][i0], y[nad][i0]
    W = 40
    bord = np.arange(-480, 480.1, 7.5)
    xb, yb = bord[np.argmin(np.abs(bord - (xc - W)))], bord[np.argmin(np.abs(bord - (yc - W)))]
    lims = ((xb, xb + 2 * W + 5), (yb, yb + 2 * W + 5))
    zoom = (x > lims[0][0]) & (x < lims[0][1]) & (y > lims[1][0]) & (y < lims[1][1])
    ax = fig.add_subplot(1, 3, 2)
    ax.scatter(x[zoom & ~nad], y[zoom & ~nad], c=ssh[zoom & ~nad], s=10, cmap="RdBu_r", vmin=-V, vmax=V)
    ax.plot(x[zoom & nad], y[zoom & nad], "ko", ms=4)
    for b in bord:
        ax.axvline(b, color=GREY, lw=0.6); ax.axhline(b, color=GREY, lw=0.6)
    ax.set_xlim(*lims[0]); ax.set_ylim(*lims[1]); ax.set_aspect("equal"); ax.grid(False)
    ax.set_xlabel("x (km)"); ax.set_ylabel("y (km)")
    ax.set_title("2. Mesures SWOT brutes (2 km)\net cases de 7,5 km", loc="left", fontsize=13)
    # (c) moyenne par case
    ax = fig.add_subplot(1, 3, 3)
    mk, _, _, _ = stats.binned_statistic_2d(x[~nad], y[~nad], ssh[~nad], "mean", bins=128, range=[[-480, 480], [-480, 480]])
    mn, _, _, _ = stats.binned_statistic_2d(x[nad], y[nad], ssh[nad], "mean", bins=128, range=[[-480, 480], [-480, 480]])
    pc = ax.pcolormesh(bord, bord, mk.T, cmap="RdBu_r", vmin=-V, vmax=V)
    ax.pcolormesh(bord, bord, np.ma.masked_invalid(mn.T), cmap="RdBu_r", vmin=-V, vmax=V)
    from matplotlib.patches import Rectangle
    for ix, iy in zip(*np.nonzero(np.isfinite(mn))):          # contour noir autour des cases nadir
        ax.add_patch(Rectangle((bord[ix], bord[iy]), 7.5, 7.5, fill=False, ec="k", lw=1.6))
    for b in bord:
        ax.axvline(b, color=GREY, lw=0.4); ax.axhline(b, color=GREY, lw=0.4)
    ax.set_xlim(*lims[0]); ax.set_ylim(*lims[1]); ax.set_aspect("equal"); ax.grid(False)
    ax.set_xlabel("x (km)")
    ax.set_title("3. Moyenne par case\n(entrée nadir : contour noir)", loc="left", fontsize=13)
    fig.colorbar(pc, ax=fig.axes, shrink=0.8, label="SSH (m)", pad=0.02)
    sauver(fig, "maillage.png")

# ---------- 2. calendrier ----------
if "calendrier" in QUOI:
    A = pd.read_csv(f"{D}/exemples_GS_feuille23.csv"); B = pd.read_csv(f"{D}/exemples_GS_pavage.csv")
    COUL = {"train": TEAL, "val": NAVY, "test": ORANGE}
    debut, fin = pd.Timestamp("2023-07-26"), pd.Timestamp("2025-07-13")
    motif = [("train", 105), ("trou", 21), ("val", 21), ("trou", 21), ("test", 42), ("trou", 21)]
    fig, ax = plt.subplots(figsize=(14, 3.6), constrained_layout=True)
    d, i = debut, 0
    while d < fin:
        nom, n = motif[i % 6]
        if nom != "trou":
            ax.axvspan(d, d + pd.Timedelta(days=n), ymin=0.78, ymax=1.0, color=COUL[nom], lw=0)
        d += pd.Timedelta(days=n); i += 1
    rng = np.random.default_rng(0)
    for k, (nom, df, yy) in enumerate([("single patch", A, 2.0), ("multi patch", B, 1.0)]):
        g = df[df.garde & (df.jeu != "trou")]
        t = pd.to_datetime(g.t_debut)
        ax.scatter(t, yy + rng.uniform(-0.3, 0.3, len(g)), c=[COUL[j] for j in g.jeu], s=4, lw=0, alpha=0.8)
        n = g.jeu.value_counts()
        ax.text(fin + pd.Timedelta(days=12), yy, f"{nom}\ntrain {n['train']:,} · val {n['val']} · test {n['test']}".replace(",", " "),
                va="center", fontsize=11, color=INK)
    ax.set_ylim(0.4, 3.05); ax.set_yticks([]); ax.set_xlim(debut, fin)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=COUL[k], label=k) for k in COUL] + [Patch(facecolor="white", edgecolor=GREY, label="trou (21 j)")],
              loc="upper left", bbox_to_anchor=(0, -0.12), ncol=4)
    sauver(fig, "calendrier.png")

# ---------- 3. single contre multi : loss (gauche) et validation (droite) ----------
if "courbes" in QUOI and os.path.exists(f"{X1}/courbes.json"):
    K = json.load(open(f"{X1}/courbes.json"))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    for jeu, col, nom in [("A", TEAL, "single patch"), ("B", ORANGE, "multi patch")]:
        rs = [r for r in K["runs"] if r["jeu"] == jeu]
        lt, vv = np.array([r["loss_train"] for r in rs]), np.array([r["rmse_val"] for r in rs])
        p = np.arange(1, lt.shape[1] + 1) * 100
        a1.fill_between(p, lt.min(0), lt.max(0), color=col, alpha=0.18, lw=0); a1.plot(p, lt.mean(0), color=col, lw=2, label=nom)
        p = np.arange(vv.shape[1]) * 100
        a2.fill_between(p, vv.min(0), vv.max(0), color=col, alpha=0.18, lw=0); a2.plot(p, vv.mean(0), color=col, lw=2, label=nom)
    a2.axhline(K["avant_val"], color=REF, ls="--", lw=1.2)
    a2.text(900, K["avant_val"], f"NeurOST d'origine : {fr(K['avant_val'])} cm", va="bottom", fontsize=11, color=GREY)
    a1.set_title("Loss d'entraînement", loc="left"); a1.set_ylabel("MSE normalisée (moyenne sur 100 pas)")
    a2.set_title("RMSE de validation (cm)", loc="left"); a2.set_ylim(11.8, 13.8)
    for a in (a1, a2):
        a.set_xlabel("pas d'apprentissage"); a.set_xlim(0, 3000)
    a1.legend(loc="upper right")
    sauver(fig, "courbes_single_multi.png")

# ---------- 4. le pavage : 8 patchs, et un passage réparti entre eux ----------
if "pavage" in QUOI:
    pav = np.load(f"{D}/coord_grids_GS_pavage.npy")
    ex = pd.read_csv(f"{D}/exemples_GS_pavage.csv")
    p = ex[(ex.cycle == 10) & (ex.passe == 451)].set_index("feuille").n_nadir
    ds = xr.open_dataset(f"/data1/data/obs/level3/SWOT/V-3/{EXEMPLE}")
    lon_n = (ds.longitude.values[ds.i_num_line.values, ds.i_num_pixel.values] + 180) % 360 - 180
    lat_n = ds.latitude.values[ds.i_num_line.values, ds.i_num_pixel.values]
    ds.close()
    COUL8 = ["#087E8B", "#E07A1F", "#0B3954", "#C81D25", "#6A4C93", "#2A9D8F", "#B5838D", "#8D6E00"]
    fig = plt.figure(figsize=(11, 6.6))
    ax = fig.add_subplot(projection=ccrs.Mercator(central_longitude=-60))
    ax.set_extent([-86, -34, 25.5, 48.5], crs=PC)
    ax.add_feature(cfeature.NaturalEarthFeature("physical", "land", "10m"), facecolor="#E8E4DA", edgecolor="none")
    ax.add_feature(cfeature.NaturalEarthFeature("physical", "coastline", "10m"), facecolor="none", edgecolor=GREY, lw=0.6)
    ax.set_facecolor("#F4F8FB")
    gl = ax.gridlines(draw_labels=True, x_inline=False, y_inline=False, color="#C5D3DD", lw=0.4, ls=":")
    gl.top_labels = gl.right_labels = False
    t = np.linspace(0, 1, 100)
    ax.plot(np.r_[-80 + 40 * t, np.full(100, -40), -40 - 40 * t, np.full(100, -80)],
            np.r_[np.full(100, 30), 30 + 15 * t, np.full(100, 45), 45 - 15 * t], "k--", lw=1.1, transform=PC)
    for r, c in enumerate(pav):
        lo, la = contour(c)
        ax.fill(lo, la, color=COUL8[r], alpha=0.08, transform=PC)
        ax.plot(lo, la, color=COUL8[r], lw=2.2, transform=PC)
        ax.text(c[4, 4, 0], c[4, 4, 1], f" {r}", color=COUL8[r], fontsize=12, fontweight="bold", va="top", transform=PC)
        n = int(p.get(r, 0))
        if n:
            ax.text(c[64, 64, 0], c[64, 64, 1], f"{n} cases", ha="center", va="center", fontsize=12, fontweight="bold",
                    color=NAVY, transform=PC, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
    ax.plot(lon_n, lat_n, "k.", ms=1.5, transform=PC)
    fig.tight_layout()
    sauver(fig, "carte_pavage.png")

# ---------- 5. sorties : NeurOST d'origine, fine-tuning single, fine-tuning multi (un passage de test) ----------
def cartes_sorties(poids, noms, nom_fichier, sst=False):
    """Sur le passage de test du 10/02/2024 : entrée, vérité KaRIn, puis pour chaque modèle la fauchée reconstruite
    (ligne du haut, seulement là où KaRIn mesure) et l'erreur sous la fauchée (ligne du bas). Cadrage sur la fauchée."""
    import torch
    sys.path += [R, f"{R}/src", *[f"{R}/my_work/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
    from dataset_swot import SwotNadirKarinDataset
    from src.simvp_model import SimVP_Model_no_skip, SimVP_Model_no_skip_sst
    kw = dict(npz_path=f"{D}/exemples_GS_feuille23.npz", csv_path=f"{D}/exemples_GS_feuille23.csv")
    if sst:
        kw.update(sst_prefix=f"{D}/sst_GS_pavage_f23", sst_feuille=8, use_sst=True)
    ds = SwotNadirKarinDataset(jeu="test", **kw)
    i = int(np.flatnonzero(ds.meta.fichier.str.contains(EXEMPLE))[0])
    x, y = ds[i]
    c = y[15][y[15, :, 2] != 0].numpy()
    ix, iy = np.rint(c[:, 0]).astype(int), np.rint(c[:, 1]).astype(int)     # pixels (colonne, ligne)
    vrai = np.full((128, 128), np.nan); vrai[iy, ix] = c[:, 2] * 0.0986 + 0.074
    entree = x[15, 0].numpy(); entree = np.where(entree != 0, entree * 0.0986 + 0.074, np.nan)
    preds = []
    for p in poids:
        cls, ch = (SimVP_Model_no_skip_sst, 2) if sst else (SimVP_Model_no_skip, 1)
        m = cls(in_shape=(30, ch, 128, 128), model_type="gsta", hid_S=8, hid_T=128, drop=0.2, drop_path=0.15).cuda()
        sd = torch.load(p, map_location="cuda", weights_only=False); sd = sd.get("model_state_dict", sd)
        m.load_state_dict({k.removeprefix("module."): v for k, v in sd.items()}); m.eval()
        with torch.no_grad():
            preds.append(m(x[None].cuda())[0, 15, 0].cpu().numpy() * 0.0986 + 0.074)
    V, E = 0.5, 0.25
    ext = [-480, 480, -480, 480]
    n = len(preds)
    fig, axs = plt.subplots(2, n + 1, figsize=(3.2 * (n + 1), 8.4), constrained_layout=True)
    im = axs[0, 0].imshow(entree, cmap="RdBu_r", vmin=-V, vmax=V, extent=ext)
    axs[0, 0].set_title("Entrée : trace nadir", loc="left", fontsize=13)
    axs[1, 0].imshow(vrai, cmap="RdBu_r", vmin=-V, vmax=V, extent=ext)
    axs[1, 0].set_title("Vérité : KaRIn", loc="left", fontsize=13)
    masque = np.isfinite(vrai)
    for k, (pr, nom) in enumerate(zip(preds, noms)):
        axs[0, k + 1].imshow(np.where(masque, pr, np.nan), cmap="RdBu_r", vmin=-V, vmax=V, extent=ext)
        axs[0, k + 1].set_title(nom + "\n(fauchée reconstruite)", loc="left", fontsize=13)
        err = np.where(masque, pr - vrai, np.nan)
        rm = 100 * np.sqrt(np.nanmean(err ** 2))
        ie = axs[1, k + 1].imshow(err, cmap="PuOr_r", vmin=-E, vmax=E, extent=ext)
        axs[1, k + 1].set_title(f"erreur sous la fauchée\nRMSE {fr(rm)} cm", loc="left", fontsize=12)
    # cadrage sur la fauchée (± 40 km) : pixels -> km (colonne j : x = -480 + 7,5 (j + 0,5) ; ligne i : y = 480 - 7,5 (i + 0,5))
    lig, col = np.nonzero(masque)
    xk, yk = -480 + 7.5 * (col + 0.5), 480 - 7.5 * (lig + 0.5)
    for a in axs.flat:
        a.grid(False); a.set_xticks([]); a.set_yticks([])
        a.set_xlim(xk.min() - 40, xk.max() + 40); a.set_ylim(yk.min() - 40, yk.max() + 40)
    fig.colorbar(im, ax=axs[0, :], shrink=0.85, label="SSH (m)")
    fig.colorbar(ie, ax=axs[1, :], shrink=0.85, label="prédiction − KaRIn (m)")
    sauver(fig, nom_fichier)


if "sorties" in QUOI and os.path.exists(f"{X1}/poids_base_B.pt"):
    cartes_sorties([f"{R}/input_data/model_weights/simvp_ssh_ns1000000_global_weights_epoch45",
                    f"{X1}/poids_base_A.pt", f"{X1}/poids_base_B.pt"],
                   ["NeurOST d'origine", "Fine-tuning\nsingle patch", "Fine-tuning\nmulti patch"], "sorties.png")

# ---------- 6. un hyperparamètre = une figure : base contre variante(s), single (haut) et multi (bas) ----------
HP = {  # fichier : (titre, [(réglage de la grille, étiquette)])
    "hp_lr.png": ("Taux d'apprentissage", [("lr 1e-4", "lr 1e-4"), ("lr 1e-5", "lr 1e-5")]),
    "hp_batch.png": ("Taille du batch", [("batch 16", "batch 16")]),
    "hp_dropout.png": ("Dropout", [("sans dropout", "sans dropout")]),
    "hp_gel.png": ("Partie entraînée", [("traducteur gelé", "traducteur gelé")]),
}
BASE_LBL = {"hp_lr.png": "lr 3e-5 (base)", "hp_batch.png": "batch 4 (base)", "hp_dropout.png": "dropout actif (base)",
            "hp_gel.png": "tout entraîné (base)"}
COUL_V = [TEAL, ORANGE]


def panneaux(axl, axv, courbes, avant):
    # courbes : liste de (étiquette, couleur, loss (graines, n), val (graines, n+1))
    for lbl, col, lt, vv in courbes:
        p = np.arange(1, lt.shape[1] + 1) * 100
        axl.fill_between(p, lt.min(0), lt.max(0), color=col, alpha=0.15, lw=0); axl.plot(p, lt.mean(0), color=col, lw=2, label=lbl)
        p = np.arange(vv.shape[1]) * 100
        axv.fill_between(p, vv.min(0), vv.max(0), color=col, alpha=0.15, lw=0); axv.plot(p, vv.mean(0), color=col, lw=2, label=lbl)
    axv.axhline(avant, color=REF, ls="--", lw=1)
    for a in (axl, axv):
        a.set_xlim(0, 3000)


if "hp" in QUOI and all(os.path.exists(f"{X1}/variantes_{j}.json") for j in "AB"):
    K = json.load(open(f"{X1}/courbes.json"))
    V = {j: json.load(open(f"{X1}/variantes_{j}.json"))["runs"] for j in "AB"}
    arr = lambda rs, k: np.array([r[k] for r in rs])
    for fichier, (titre, variantes) in HP.items():
        complet = all(len([r for r in V[j] if r["reglage"] == reg]) == 3 for j in "AB" for reg, _ in variantes)
        if not complet:
            print("pas encore :", fichier); continue
        fig, axs = plt.subplots(2, 2, figsize=(14, 7.6), constrained_layout=True, sharex=True)
        for row, (jeu, nomjeu) in enumerate([("A", "Single patch"), ("B", "Multi patch")]):
            base = [r for r in K["runs"] if r["jeu"] == jeu]
            courbes = [(BASE_LBL[fichier], NAVY, arr(base, "loss_train"), arr(base, "rmse_val"))]
            for (reg, lbl), col in zip(variantes, COUL_V):
                rs = [r for r in V[jeu] if r["reglage"] == reg]
                courbes.append((lbl, col, arr(rs, "loss_train"), arr(rs, "rmse_val")))
            panneaux(axs[row, 0], axs[row, 1], courbes, K["avant_val"])
            axs[row, 0].set_ylabel(f"{nomjeu}\nloss (MSE normalisée)", color=NAVY, fontweight="bold")
            axs[row, 1].set_ylabel("RMSE validation (cm)")
            axs[row, 1].set_ylim(11.8, 15.2)
        axs[0, 0].set_title("Loss d'entraînement", loc="left"); axs[0, 1].set_title("Validation", loc="left")
        axs[1, 0].set_xlabel("pas d'apprentissage"); axs[1, 1].set_xlabel("pas d'apprentissage")
        axs[0, 1].legend(loc="upper left")
        sauver(fig, fichier)

# BatchNorm : étude préliminaire (single patch, 30 époques = 1 890 pas), mêmes axes en pas.
if "hp" in QUOI:
    H = json.load(open(f"{R}/my_work/presentations/entrainement/runs/hyperparametres.json"))
    fig, (al, av) = plt.subplots(1, 2, figsize=(14, 4.6), constrained_layout=True)
    for nom, lbl, col in [("BatchNorm figées (retenu)", "BatchNorm figées (base)", NAVY), ("BatchNorm libres", "BatchNorm libres", TEAL)]:
        rs = [r for r in H if r["groupe"] == "batchnorm" and r["nom"] == nom]
        lt, vv = np.array([r["loss_train"] for r in rs]), np.array([r["rmse_val"] for r in rs])
        p = np.arange(1, lt.shape[1] + 1) * 63
        al.fill_between(p, lt.min(0), lt.max(0), color=col, alpha=0.15, lw=0); al.plot(p, lt.mean(0), color=col, lw=2, label=lbl)
        p = np.arange(vv.shape[1]) * 63
        av.fill_between(p, vv.min(0), vv.max(0), color=col, alpha=0.15, lw=0); av.plot(p, vv.mean(0), color=col, lw=2, label=lbl)
    al.set_title("Loss d'entraînement", loc="left"); av.set_title("Validation (cm)", loc="left")
    al.set_ylabel("Single patch\nloss (MSE normalisée)", color=NAVY, fontweight="bold")
    for a in (al, av):
        a.set_xlabel("pas d'apprentissage"); a.set_xlim(0, 1890)
    av.legend(loc="upper right")
    sauver(fig, "hp_batchnorm.png")

# ---------- 7. expérience SST (my_work/runs/experience_sst) ----------
XS = f"{R}/my_work/runs/experience_sst"
if "sst" in QUOI and os.path.exists(f"{XS}/final.json"):
    F = json.load(open(f"{XS}/final.json"))
    # (a) loss et validation : SSH + SST (traits pleins) et SSH seule sur les mêmes exemples (tirets), single et multi
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    for (mod, ls, lbl_m) in [("ssh_sst", "-", "SSH + SST"), ("ssh", "--", "SSH seule")]:
        for jeu, col, nomjeu in [("A", TEAL, "single"), ("B", ORANGE, "multi")]:
            rs = [r for r in F["runs"] if r["modele"] == mod and r["jeu"] == jeu]
            if not rs:
                continue
            lt, vv = np.array([r["loss_train"] for r in rs]), np.array([r["rmse_val"] for r in rs])
            p = np.arange(1, lt.shape[1] + 1) * 100
            a1.plot(p, lt.mean(0), color=col, lw=2, ls=ls, label=f"{lbl_m}, {nomjeu} patch")
            p = np.arange(vv.shape[1]) * 100
            a2.fill_between(p, vv.min(0), vv.max(0), color=col, alpha=0.12, lw=0)
            a2.plot(p, vv.mean(0), color=col, lw=2, ls=ls, label=f"{lbl_m}, {nomjeu} patch")
    for mod, txt in [("ssh_sst", "SSH + SST d'origine"), ("ssh", "SSH seule d'origine")]:
        if mod in F["avant"]:
            a2.axhline(F["avant"][mod]["val"], color=REF, ls=":", lw=1.2)
            a2.text(1500, F["avant"][mod]["val"], f"{txt} : {fr(F['avant'][mod]['val'])} cm", va="bottom", fontsize=10, color=GREY)
    a1.set_title("Loss d'entraînement", loc="left"); a1.set_ylabel("MSE normalisée (moyenne sur 100 pas)")
    a2.set_title("RMSE de validation (cm)", loc="left")
    for a in (a1, a2):
        a.set_xlabel("pas d'apprentissage"); a.set_xlim(0, 3000)
    a1.legend(loc="upper right", fontsize=10)
    sauver(fig, "sst_courbes.png")
    # (b) cartes de sortie SSH + SST
    if os.path.exists(f"{XS}/poids_ssh_sst_B.pt"):
        cartes_sorties([f"{R}/input_data/model_weights/simvp_ssh_sst_ns1000000global_weights_epoch46",
                        f"{XS}/poids_ssh_sst_A.pt", f"{XS}/poids_ssh_sst_B.pt"],
                       ["NeurOST SSH + SST\nd'origine", "SSH + SST, fine-tuning\nsingle patch", "SSH + SST, fine-tuning\nmulti patch"],
                       "sst_sorties.png", sst=True)
    # (c) quantité de données : SSH + SST contre SSH seule (expérience 1)
    if os.path.exists(f"{XS}/courbe.json"):
        C = json.load(open(f"{XS}/courbe.json"))["runs"]
        C += [{"n_passages": 946, "test": r["test"]} for r in F["runs"] if r["modele"] == "ssh_sst" and r["jeu"] == "B"]
        C1 = json.load(open(f"{X1}/courbe.json"))["runs"]
        fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
        for runs, col, lbl in [(C1, NAVY, "SSH seule"), (C, ORANGE, "SSH + SST")]:
            n = sorted({r["n_passages"] for r in runs})
            t = np.array([[r["test"] for r in runs if r["n_passages"] == k] for k in n])
            ax.fill_between(n, t.min(1), t.max(1), color=col, alpha=0.15, lw=0)
            ax.plot(n, t.mean(1), "-o", color=col, lw=2, ms=7, mec="white", mew=1.5, label=lbl)
        ax.set_xscale("log"); ax.set_xticks(n, [str(k) for k in n]); ax.minorticks_off()
        ax.set_xlabel("passages d'entraînement, multi patch (échelle log)"); ax.set_ylabel("RMSE test (cm)")
        ax.set_title("Quantité de données : SSH seule contre SSH + SST", loc="left"); ax.legend()
        sauver(fig, "sst_donnees.png")
