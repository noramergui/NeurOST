"""Figures du bilan « fauchée imaginée » pour les encadrants (Gulf Stream, 96 passages de test, graine 0).
Sorties : my_work/figures/11_bilan_fauchee_imaginee/{erreur_selon_distance,apport_a_la_carte}.png
Lancer depuis la racine du projet :  python my_work/scripts/5_figures/figures_bilan_fauchee.py
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
R = "/home/nora/projects/NeurOST/my_work"
FIG = f"{R}/figures/11_bilan_fauchee_imaginee"; os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 17, "axes.spines.top": False, "axes.spines.right": False, "text.color": "#14232E", "axes.labelcolor": "#14232E",
                     "axes.edgecolor": "#9AA7AF", "xtick.color": "#4F5F6A", "ytick.color": "#4F5F6A"})
a = pd.read_parquet(f"{R}/donnees/analyses/combinaison/points_regimes_GS.parquet").sort_values("exemple", kind="stable").reset_index(drop=True)
for n, f, c in (("P1", "experience_proche_en_proche/test_P1_g0", "roule"), ("P2", "experience_proche_en_proche/test_P2_g0", "roule"), ("F1", "experience_faux_nadirs/test_F1_g0", "pred")):
    t = pd.read_parquet(f"{R}/runs/{f}.parquet").reset_index(drop=True)
    assert (t.exemple.values == a.exemple.values).all() and np.abs(t.swot.values - a.swot.values).max() < 1e-5
    a[n] = t[c].values
B = [0, 15, 25, 35, 45, 55, 70]; a["bande"] = np.digitize(a.dist, B)
S = [("reference", "Référence 2 satellites", "#14232E", "-", "o"), ("sst30_multi", "Fine-tuning direct", "#257de0", "-", "o"), ("F1", "Faux nadirs", "#00906e", "--", "s"),
     ("P2", "Proche en proche (P2)", "#d97706", "-", "^"), ("P1", "Proche en proche (P1)", "#a8336b", "-", "D")]
rm = lambda x, n: 100 * np.sqrt(((x[n] - x.swot) ** 2).mean())
G = {n: rm(a, n) for n, *_ in S}
D = pd.DataFrame({n: a.groupby("bande").apply(lambda x: rm(x, n)) for n, *_ in S})
print(G); print(D.round(2))
fig, ax = plt.subplots(figsize=(15, 6.6)); x = np.arange(6)
for n, l, c, ls, m in S: ax.plot(x, D[n], color=c, ls=ls, marker=m, lw=3 if n == "reference" else 2.2, ms=8)
dy = {"F1": -.25, "sst30_multi": .25}
for n, l, c, ls, m in S: ax.text(5.15, D[n].iloc[-1] + dy.get(n, 0), f"{l} : {G[n]:.2f} cm".replace(".", ","), va="center", fontsize=16)
ax.text(5.15, 12.6, "Erreur sur toute la fauchée", fontsize=15, color="#4F5F6A")
ax.tick_params(axis='x', pad=10); ax.set_xlim(-.4, 7.6); ax.set_ylim(0, 13); ax.set_xticks(x, [f"{p}–{q} km" for p, q in zip(B[:-1], B[1:])]); ax.grid(axis="y", color="#E4E9EC")
ax.set_axisbelow(True); ax.spines["bottom"].set_bounds(-.4, 5.1); ax.set_xlabel("Distance à la trace nadir", loc="left"); ax.set_ylabel("RMSE (cm)")
fig.tight_layout(); fig.savefig(f"{FIG}/erreur_selon_distance.png", dpi=150); plt.close(fig)

c = pd.read_csv(f"{R}/donnees/analyses/combinaison/controles_nadir.csv")
c = c[(c.zone == "GS") & (c.region == "toute la fauchée")].set_index("methode")
N = [("Fauchée imaginée", "FT (swon)"), ("Correction simple par le nadir", "simple (swon)"), ("Les deux", "simple (swon) + FT (swon)")]
fig, ax = plt.subplots(figsize=(13, 4.6)); y = np.arange(3)[::-1]
for k, (l, n) in zip(y, N):
    r = c.loc[n]; ax.barh(k, r.gain, height=.5, color="#257de0" if n.startswith("FT") else "#8796A0")
    ax.errorbar(r.gain, k, xerr=[[r.gain - r.bas], [r.haut - r.gain]], color="#14232E", capsize=5, lw=1.6)
    ax.text(r.haut + .15, k, f"{r.gain:.1f} %".replace(".", ","), va="center", fontsize=20, weight="bold")
ax.set_yticks(y, [l for l, _ in N]); ax.set_xlim(0, 9); ax.set_xlabel("Baisse de l'erreur de la carte de référence (%), intervalle à 95 %"); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
fig.tight_layout(); fig.savefig(f"{FIG}/apport_a_la_carte.png", dpi=150)
