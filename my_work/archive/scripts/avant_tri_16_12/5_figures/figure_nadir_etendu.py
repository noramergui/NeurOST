"""Figure : RMSE selon la distance au nadir, référence / nadir étendu / anomalie (3 graines), Gulf Stream, 96 passages de test.
Entrée : runs/experience_anomalies/nadir_etendu_points.parquet (nadir_etendu.py). Sortie : figures/13_apprentissage_anomalies/nadir_etendu_distance.png"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
R = "/home/nora/projects/NeurOST/my_work"
Q = pd.read_parquet(f"{R}/runs/experience_anomalies/nadir_etendu_points.parquet")
bords = np.arange(8, 66, 4); mil = (bords[:-1] + bords[1:]) / 2
rm = lambda col: [100 * np.sqrt(np.mean(Q.loc[(Q.dist >= a) & (Q.dist < b), col] ** 2)) for a, b in zip(bords[:-1], bords[1:])]
plt.rcParams.update({"font.size": 14, "axes.titleweight": "bold", "axes.titlecolor": "#0B3954"})
fig, ax = plt.subplots(1, 2, figsize=(17, 6.5), layout="constrained", gridspec_kw=dict(width_ratios=[1.25, 1]))
C = {"ref": "#14232E", "a": "#b0b0b0", "b": "#e07b25", "r": "#257de0"}
for a_, (col, lab, c, ls) in enumerate([("e_ref", "Référence seule (carte 2 sats + SST)", C["ref"], "-"),
                                        ("e_a", "Nadir étendu (nadir recopié en travers)", C["a"], "--"),
                                        ("e_g0", "Réseau : carte + anomalie apprise (3 graines)", C["r"], "-")]):
    for k in (0, 1):
        ax[k].plot(mil, rm(col), ls, color=c, lw=2.8, marker="o", ms=5, label=lab)
for g in (1, 2):
    for k in (0, 1): ax[k].plot(mil, rm(f"e_g{g}"), "-", color=C["r"], lw=1, alpha=.5)
ax[0].set_title("RMSE sous KaRIn selon la distance au nadir", loc="left")
ax[1].set_title("Zoom : référence et réseau", loc="left"); ax[1].set_ylim(2.3, 5.5)
for k in (0, 1):
    ax[k].set_xlabel("Distance au nadir (km)"); ax[k].set_ylabel("RMSE (cm)"); ax[k].grid(alpha=.3)
ax[0].legend(fontsize=12, loc="upper left")
fig.suptitle("Gulf Stream, 96 passages de test · RMSE globale : référence 4,39 cm · nadir étendu 12,42 · réseau 4,11",
             x=.01, ha="left", fontsize=13, color="#4F5F6A")
fig.savefig(f"{R}/figures/13_apprentissage_anomalies/nadir_etendu_distance.png", dpi=160)
