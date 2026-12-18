"""SSH reconstruite par les trois modèles de l'expérience SST masquée (carte entière, ±200 km, ±70 km) sur un passage de test.
Ligne du haut : SST du jour vue par le réseau et SSH du jour 15 sur tout le patch (tirets : limite du masque).
Ligne du bas : sous la fauchée, KaRIn puis l'erreur (modèle − KaRIn) de chaque modèle, avec sa RMSE.
Gulf Stream, multi patch, SST 30 j, graine 0. La médiane de KaRIn est retirée de toutes les SSH.
-> my_work/figures/3_fine_tuning_sst_30j/sst_masquee_ssh.png. Lancer depuis la racine : python ... [n° d'exemple, défaut 43 : écart 70 km − carte entière proche de la médiane des 96 passages]"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, torch
from scipy.spatial import cKDTree
R = "/home/nora/projects/NeurOST/my_work"; NUM = int(sys.argv[1]) if len(sys.argv) > 1 else 43; sys.argv = sys.argv[:1]; sys.path += [*[f"{R}/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
import experience_sst as E
v = lambda z: f"{z:.2f}".replace(".", ",")
plt.rcParams.update({"font.size": 14, "axes.titleweight": "bold", "axes.titlecolor": "#0B3954"})
CAS = [("Carte entière", np.inf, f"{R}/runs/experience_sst/poids_ssh_sst_B.pt", "#257de0"),
       ("± 200 km autour de la trace", 200, f"{R}/runs/experience_sst_masque/poids_bande200_g0.pt", "#E07A1F"),
       ("± 70 km autour de la trace", 70, f"{R}/runs/experience_sst_masque/poids_bande70_g0.pt", "#8B3A62")]

_, _, dlt = E.donnees(True); ds = dlt.dataset; i = NUM - 1
x, y = ds[i]; c = y[E.J][y[E.J, :, 2] != 0]; px, py = c[:, 0].numpy(), c[:, 1].numpy(); karin = c[:, 2].numpy() * E.STD_SSH
nad = np.argwhere(x[E.J, 0].numpy() != 0); li, co = nad[:, 0], nad[:, 1]
d = cKDTree(nad).query(np.argwhere(np.ones((128, 128))))[0].reshape(128, 128) * 7.5
med = np.median(karin); m = E.modele("ssh_sst"); S, P = {}, {}
for n, w, f, _ in CAS:
    xm = x.clone(); xm[:, 1] *= torch.from_numpy((d <= w).astype(np.float32))
    m.load_state_dict(torch.load(f)); m.eval()
    with torch.no_grad():
        o = m(xm[None].cuda())[:, E.J]
        P[n] = E.interpolate_values(o, c[None, :, :2].cuda())[0].cpu().numpy() * E.STD_SSH
        S[n] = o[0, 0].cpu().numpy() * E.STD_SSH
sst = x[E.J, 1].numpy() * 8.726 + 293.307 - 273.15
rms = lambda e: 100 * np.sqrt(np.mean(e ** 2))
def img(val):
    I = np.full((128, 128), np.nan); I[np.rint(py).astype(int), np.rint(px).astype(int)] = val; return I

date = str(ds.meta.t_debut.iat[i])[:10]; q = np.percentile(np.abs(karin - med), 98); qe = .15
fig, ax = plt.subplots(2, 4, figsize=(21, 12.5), layout="constrained", gridspec_kw=dict(height_ratios=[1, 1.15]))
a = ax[0, 0]; lim = np.percentile(sst, [2, 98]); im = a.imshow(sst, cmap="RdYlBu_r", vmin=lim[0], vmax=lim[1])
a.set_title("SST du jour\n(carte entière)", loc="left", fontsize=13); fig.colorbar(im, ax=a, shrink=.8, label="°C")
for k, (n, w, _, col) in enumerate(CAS):
    a = ax[0, k + 1]; im = a.imshow(S[n] - med, cmap="RdBu_r", vmin=-q, vmax=q); a.set_title(f"SSH reconstruite\n{n}", loc="left", color=col, fontsize=13)
    if np.isfinite(w): a.contour(d, levels=[w], colors="#14232E", linestyles="--", linewidths=1.5)
    if k == 2: fig.colorbar(im, ax=a, shrink=.8, label="SSH (m)")
for a in ax[0]: a.plot(co, li, ".", color="k", ms=1.5); a.set_xticks([]); a.set_yticks([])
zx, zy = (px.min() - 8, px.max() + 8), (py.max() + 3, py.min() - 3)
a = ax[1, 0]; im = a.imshow(img(karin - med), cmap="RdBu_r", vmin=-q, vmax=q); a.set_title("Vérité : KaRIn", loc="left")
a.text(.03, .02, f"écart type {v(100 * karin.std())} cm", transform=a.transAxes, fontsize=15, weight="bold", bbox=dict(fc="white", ec="#9AA7AF"))
fig.colorbar(im, ax=a, shrink=.7, label="SSH (m)")
for k, (n, w, _, col) in enumerate(CAS):
    a = ax[1, k + 1]; e = P[n] - karin; im = a.imshow(img(e), cmap="PuOr_r", vmin=-qe, vmax=qe)
    a.set_title(f"Erreur (modèle − KaRIn)\n{n}", loc="left", color=col, fontsize=13)
    a.text(.03, .02, f"RMSE {v(rms(e))} cm", transform=a.transAxes, fontsize=15, weight="bold", bbox=dict(fc="white", ec="#9AA7AF"))
    if k == 2: fig.colorbar(im, ax=a, shrink=.7, extend="both", label="erreur (m)")
    print(n, "RMSE passage", round(rms(e), 2))
for a in ax[1]: a.plot(co, li, ".", color="#333333", ms=1.5); a.set_xlim(*zx); a.set_ylim(*zy); a.set_xticks([]); a.set_yticks([])
fig.suptitle(f"SST masquée : SSH du jour 15 · passage du {date} (test n° {NUM}) · points noirs : trace nadir · tirets : limite de la SST gardée · "
             f"médiane KaRIn retirée", x=.01, ha="left", fontsize=14, color="#4F5F6A")
fig.savefig(f"{R}/figures/3_fine_tuning_sst_30j/sst_masquee_ssh.png", dpi=140)
