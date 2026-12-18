"""Figures du deck « Fauchée imaginée · suite des travaux » -> my_work/figures/12_deck_suite/. Lancer depuis la racine du projet."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
R = "/home/nora/projects/NeurOST/my_work"; F = f"{R}/figures/12_deck_suite"; os.makedirs(F, exist_ok=True)
plt.rcParams.update({"font.size": 18, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9AA7AF", "text.color": "#14232E",
                     "axes.labelcolor": "#14232E", "xtick.color": "#4F5F6A", "ytick.color": "#14232E", "axes.axisbelow": True})
v = lambda x, n=2: f"{x:.{n}f}".replace(".", ",")
TEAL, ORANGE, BLEU, GRIS, NOIR = "#087E8B", "#E07A1F", "#257de0", "#8796A0", "#14232E"
# single / multi, 3 graines, SST 30 j
def single_multi(fichier, cles, ref, sortie, xlim):
    r = json.load(open(f"{R}/runs/{fichier}"))["rmse_globale_cm"]; fig, ax = plt.subplots(figsize=(14, 4.4))
    for y, (nom, c) in enumerate([("multi patch", ORANGE), ("single patch", TEAL)]):
        x = [r[k] for k in cles(nom)]; ax.plot(x, [y] * 3, "o", ms=14, color=c, alpha=.75, mec="white")
        ax.text(max(x) + .12, y, f"moyenne {v(np.mean(x))} cm", va="center", fontsize=19)
        print(sortie, nom, np.round(x, 2), np.mean(x))
    ax.axvline(r[ref], color=NOIR, ls="--"); ax.text(r[ref] + .06, 1.5, f"référence {v(r[ref])} cm", fontsize=17)
    ax.set_yticks([0, 1], ["multi patch", "single patch"]); ax.set_ylim(-.6, 1.75); ax.set_xlim(*xlim); ax.grid(axis="x", color="#E4E9EC")
    ax.set_xlabel("Erreur sur le test (cm) ; un point = une graine"); ax.tick_params(axis="y", length=0); fig.tight_layout(); fig.savefig(f"{F}/{sortie}.png", dpi=150); plt.close(fig)
REF = "NeurOST référence (swon + Sentinel-6, SSH + SST 30 j)"
g = lambda p: lambda n: [p.format(n) + s for s in ("", " (graine 1)", " (graine 2)")]
single_multi("evaluation_reference/resume.json", g("SSH + SST 30 j, fine-tuning {}"), REF, "single_multi_gulf_stream", (4, 8))
single_multi("evaluation_autre_patch/Kuro/resume.json", g("SST 30 j, {}"), REF, "single_multi_kuroshio", (4.4, 10))
# apport à la carte, GS et Açores
fig, ax = plt.subplots(1, 2, figsize=(16, 5), sharey=True, sharex=True)
N = [("Fauchée imaginée", "FT (swon)"), ("Correction simple", "simple (swon)"), ("Les deux", "simple (swon) + FT (swon)")]
for nom, (f, z) in {"gulf": ("controles_nadir.csv", "GS"), "azo": ("controles_nadir_azores.csv", "Azo")}.items():
    c = pd.read_csv(f"{R}/donnees/analyses/combinaison/{f}"); c = c[(c.zone == z) & (c.region == "toute la fauchée")].set_index("methode"); a = ax[0 if nom == "gulf" else 1]
    for k, (l, m) in zip([2, 1, 0], N):
        r = c.loc[m]; a.barh(k, r.gain, .5, color=BLEU if l == "Fauchée imaginée" else GRIS)
        a.errorbar(r.gain, k, xerr=[[r.gain - r.bas], [r.haut - r.gain]], color=NOIR, capsize=5); a.text(r.haut + .15, k, f"{v(r.gain, 1)} %", va="center", fontsize=20, weight="bold")
    a.set_title({"gulf": "Gulf Stream", "azo": "Açores"}[nom], loc="left", weight="bold"); a.set_xlabel("Baisse de l'erreur (%)"); a.set_xlim(0, 9); a.tick_params(axis="y", length=0); a.spines["left"].set_visible(False)
ax[0].set_yticks([2, 1, 0], [l for l, _ in N]); fig.tight_layout(); fig.savefig(f"{F}/apport_deux_zones.png", dpi=150); plt.close(fig)
# Açores : erreurs
r = json.load(open(f"{R}/runs/evaluation_autre_patch/Azo/resume.json"))["rmse_globale_cm"]; A = lambda n: json.load(open(f"{R}/runs/experience_azores_sst30/{n}_g0.json"))["test"]
B = [("NeurOST d'origine,\nmêmes entrées", r["NeurOST d'origine (SST 30 j, sans fine-tuning)"], GRIS), ("Modèle Gulf Stream\n(sans réentraînement)", r["SST 30 j, multi patch"], ORANGE),
     ("Réentraîné aux Açores,\ndepuis NeurOST", A("A1"), BLEU), ("Réentraîné aux Açores,\ndepuis Gulf Stream", A("A2"), BLEU), ("Référence\n(2 satellites)", r[REF], NOIR)]
fig, ax = plt.subplots(figsize=(14, 6))
for k, (l, x, c) in enumerate(B[::-1]): ax.barh(k, x, .6, color=c); ax.text(x + .03, k, f"{v(x)} cm", va="center", fontsize=20, weight="bold")
ax.set_yticks(range(5), [b[0] for b in B[::-1]]); ax.set_xlim(0, 3.2); ax.set_xlabel("Erreur sur le test (cm)"); ax.tick_params(axis="y", length=0); fig.tight_layout(); fig.savefig(f"{F}/acores_erreurs.png", dpi=150); plt.close(fig)
# correction simple : beta(distance), Gulf Stream (3 périodes, r lissé à 20 km)
d = pd.read_parquet(f"{R}/donnees/analyses/combinaison/controles_nadir_points_GS.parquet"); e = d.swot - d.reference; bo = [0, 8, 12, 16, 20, 24, 28, 32, 40, 50, 70]; b = pd.cut(d.dist, bo, right=False)
q = pd.DataFrame(dict(n=e * d.rs20, q=d.rs20 ** 2)).groupby(b, observed=True).sum(); be = (q.n / q.q).values; x = (np.array(bo[:-1]) + np.array(bo[1:])) / 2; print("beta", np.round(be, 2))
fig, ax = plt.subplots(figsize=(13, 4.8)); ax.plot(x, be, "-o", color=BLEU, lw=3, ms=10); ax.set_ylim(0, 1.05); ax.set_xlim(0, 65); ax.grid(axis="y", color="#E4E9EC")
ax.set_xlabel("Distance à la trace nadir (km)"); ax.set_ylabel("Part de l'erreur reportée (β)"); fig.tight_layout(); fig.savefig(f"{F}/correction_beta.png", dpi=150)
