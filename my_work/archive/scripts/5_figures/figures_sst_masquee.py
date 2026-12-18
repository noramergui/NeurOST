"""Récap de l'expérience SST masquée (experience_sst_masque.py) -> my_work/figures/3_fine_tuning_sst_30j/sst_masquee_{masques,resultats}.png
Gulf Stream, multi patch, SST 30 jours, graine 0, 96 passages de test. Lancer depuis la racine du projet."""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from scipy.spatial import cKDTree
R = "/home/nora/projects/NeurOST/my_work"; sys.argv = sys.argv[:1]; sys.path += [*[f"{R}/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
import experience_sst as E
F = f"{R}/figures/3_fine_tuning_sst_30j"; v = lambda x: f"{x:.2f}".replace(".", ",")
plt.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlecolor": "#0B3954", "axes.axisbelow": True})
C = [("Carte entière", "#257de0"), ("± 200 km autour de la trace", "#E07A1F"), ("± 70 km autour de la trace (la fauchée)", "#8B3A62")]
# 1. les masques sur un exemple de test
_, _, dlt = E.donnees(True); ds = dlt.dataset; x, _ = ds[48]; sst = x[E.J, 1].numpy() * 8.726 + 293.307 - 273.15; nad = x[E.J, 0].numpy() != 0
d = cKDTree(np.argwhere(nad)).query(np.argwhere(np.ones((128, 128))))[0].reshape(128, 128) * 7.5
fig, ax = plt.subplots(1, 3, figsize=(16, 6), layout="constrained"); lim = np.percentile(sst, [2, 98])
for a, (n, c), w in zip(ax, C, (np.inf, 200, 70)):
    im = a.imshow(np.where(d <= w, sst, np.nan), cmap="RdYlBu_r", vmin=lim[0], vmax=lim[1]); a.set_facecolor("#E5E8EA")
    yy, xx = np.nonzero(nad); a.plot(xx, yy, ".", color="k", ms=2.5); a.set_title(n, loc="left", color=c); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_visible(True); s.set_color("#9AA7AF")
    a.text(2, 125, f"{100 * np.mean(d <= w):.0f} % du patch", fontsize=14, color="#14232E", bbox=dict(fc="white", ec="none", alpha=.8))
fig.colorbar(im, ax=ax, label="SST le jour du passage (°C)", shrink=.85); fig.suptitle(f"Ce que voit le réseau (passage du {str(ds.meta.t_debut.iat[48])[:10]}) · points noirs : trace nadir · gris : SST mise à zéro", x=.02, ha="left", fontsize=15)
fig.savefig(f"{F}/sst_masquee_masques.png", dpi=170); plt.close(fig)
# 2. résultats : erreur de test et validation
full = [r for r in json.load(open(f"{R}/runs/experience_sst/final.json"))["runs"] if r["modele"] == "ssh_sst" and r["jeu"] == "B" and r["graine"] == 0][0]
av = json.load(open(f"{R}/runs/experience_sst/final.json"))["avant"]["ssh_sst"]["test"]
runs = [dict(full, avant={"test": av})] + [json.load(open(f"{R}/runs/experience_sst_masque/bande{b}_g0.json")) for b in (200, 70)]
fig, (a, b) = plt.subplots(1, 2, figsize=(16, 6), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1.15]))
for k, ((n, c), r) in enumerate(zip(C, runs)):
    y = 2 - k; a.barh(y, r["test"], .55, color=c); a.plot(r["avant"]["test"], y, "o", ms=11, mfc="white", mec=c, mew=2.5)
    a.text(r["test"] / 2, y, f"{v(r['test'])} cm", ha="center", va="center", color="white", weight="bold", fontsize=18); a.text(r["avant"]["test"] + .3, y, f"avant : {v(r['avant']['test'])}", va="center", fontsize=13, color="#4F5F6A")
    b.plot(np.arange(len(r["rmse_val"])) * 100, r["rmse_val"], color=c, lw=2.5, label=n); print(n, round(r["test"], 3), round(r["avant"]["test"], 2), r["pas_meilleur"])
a.set_yticks([2, 1, 0], [n for n, _ in C]); a.tick_params(axis="y", length=0); a.set_xlim(0, 15.5); a.set_xlabel("Erreur sur le test (cm) · rond : avant fine-tuning"); a.set_title("Erreur sur le test", loc="left"); a.grid(axis="x", color="#E4E9EC")
b.set_ylim(6, 13); b.set_xlim(0, 3000); b.set_xlabel("pas d'apprentissage"); b.set_ylabel("RMSE de validation (cm)"); b.set_title("Validation pendant l'entraînement", loc="left"); b.legend(frameon=False); b.grid(color="#E4E9EC")
fig.suptitle("Gulf Stream · multi patch · SST 30 jours · graine 0 · 96 passages de test", x=.02, ha="left", fontsize=14, color="#4F5F6A"); fig.savefig(f"{F}/sst_masquee_resultats.png", dpi=170)
