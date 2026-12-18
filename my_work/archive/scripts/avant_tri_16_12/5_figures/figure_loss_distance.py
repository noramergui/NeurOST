"""Loss (MSE de l'anomalie / S², comme à l'entraînement) selon la distance à la trace nadir, sur les passages de test.
Référence = réseau qui prédirait « anomalie = 0 ». Réseau = moyenne des 3 graines (bande = min–max des graines).
Gulf Stream (experience_anomalies) et Açores (experience_anomalies_azores, réentraîné sur les anomalies).
Sortie : figures/13_apprentissage_anomalies/loss_selon_distance.png"""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
R = "/home/nora/projects/NeurOST/my_work"
REF, RES = "#14232E", "#257de0"; v = lambda x, n=2: f"{x:.{n}f}".replace(".", ",")
plt.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlecolor": "#0B3954", "axes.axisbelow": True})
import json
# (nom, points de test, S = écart type de l'anomalie KaRIn sur l'entraînement, lu dans le résultat de la graine 0)
JEUX = [(nom, f"{R}/runs/{d}/points_test.parquet", json.load(open(f"{R}/runs/{d}/{f}_g0.json"))["s_res_m"])
        for nom, d, f in (("Gulf Stream", "experience_anomalies", "anomalies"), ("Açores", "experience_anomalies_azores", "anomalies_azo"))]
BORDS = np.arange(6, 68, 4)                                     # classes de 4 km (peu de pixels sous 6 km)
C = (BORDS[:-1] + BORDS[1:]) / 2

fig, ax = plt.subplots(2, 2, figsize=(16, 10), gridspec_kw={"height_ratios": [2, 1]}, sharex=True)
for j, (nom, f, S) in enumerate(JEUX):
    d = pd.read_parquet(f); k = np.digitize(d.dist, BORDS) - 1; ok = (k >= 0) & (k < len(C))
    d, k = d[ok], k[ok]
    l0 = np.array([(d.anomalie[k == i] ** 2).mean() / S**2 for i in range(len(C))])
    lg = np.array([[((d[g][k == i] - d.anomalie[k == i]) ** 2).mean() / S**2 for i in range(len(C))] for g in ("g0", "g1", "g2")])
    b = 100 * (1 - lg / l0)
    a = ax[0, j]
    a.plot(C, l0, "-o", color=REF, lw=3, ms=7, label="Référence (anomalie prédite = 0)")
    a.fill_between(C, lg.min(0), lg.max(0), color=RES, alpha=.2, lw=0); a.plot(C, lg.mean(0), "-o", color=RES, lw=3, ms=7, label="Référence + anomalie apprise (3 graines)")
    a.axvspan(0, 25, color="#E9F2FC", zorder=0)
    l0t = (d.anomalie ** 2).mean() / S**2; lgt = np.mean([((d[g] - d.anomalie) ** 2).mean() / S**2 for g in ("g0", "g1", "g2")])
    m = d.dist < 25; l0p = (d.anomalie[m] ** 2).mean() / S**2; lgp = np.mean([((d[g][m] - d.anomalie[m]) ** 2).mean() / S**2 for g in ("g0", "g1", "g2")])
    a.set_title(f"{nom}\nfauchée entière {v(l0t)} → {v(lgt)} (−{v(100*(1-lgt/l0t), 0)} %) · < 25 km {v(l0p)} → {v(lgp)} (−{v(100*(1-lgp/l0p), 0)} %)", loc="left", fontsize=13)
    a.set_ylabel("loss = MSE(anomalie) / S²"); a.set_ylim(0, None); a.grid(axis="y", color="#E4E9EC"); a.legend(frameon=False, loc="upper left", fontsize=13)
    a = ax[1, j]
    a.fill_between(C, b.min(0), b.max(0), color=RES, alpha=.2, lw=0); a.plot(C, b.mean(0), "-o", color=RES, lw=3, ms=7)
    a.axhline(0, color="#5C6B73", lw=1); a.axvspan(0, 25, color="#E9F2FC", zorder=0)
    a.set_ylabel("baisse de la loss (%)"); a.set_xlabel("distance à la trace nadir (km)"); a.grid(axis="y", color="#E4E9EC")
    a.set_xlim(BORDS[0], BORDS[-1])
fig.suptitle("Loss selon la distance au nadir, passages de test (bande bleu clair : < 25 km)", x=.01, ha="left", fontsize=14, color="#4F5F6A")
fig.tight_layout(); fig.savefig(f"{R}/figures/13_apprentissage_anomalies/loss_selon_distance.png", dpi=130, bbox_inches="tight")
