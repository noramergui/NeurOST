"""AÇORES (copie de figures_anomalies.py) : experience_2_nadirs.py acores --cible anomalies, analyse_anomalies_azores_complete.py -> figures/13_apprentissage_anomalies/acores_*.png
Origine : Figures de l'apprentissage des anomalies (experience_2_nadirs.py gulf_stream --cible anomalies, analyse_anomalies.py) -> my_work/figures/13_apprentissage_anomalies/
  anomalies_resultats.png : erreur par période (gauche) et selon la distance au nadir (droite), référence et référence + anomalie apprise
  anomalies_courbes.png   : loss et validation des 3 graines
  anomalies_exemple.png   : un passage de test — KaRIn, référence, référence + anomalie, et leurs erreurs
Lancer depuis la racine du projet."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
R = "/home/nora/projects/NeurOST/my_work"; F = f"{R}/figures/13_apprentissage_anomalies"; os.makedirs(F, exist_ok=True)
REF, RES, GR = "#14232E", "#257de0", "#5C6B73"; v = lambda x, n=2: f"{x:.{n}f}".replace(".", ",")
plt.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlecolor": "#0B3954", "axes.axisbelow": True})
P = pd.read_parquet(f"{R}/runs/experience_anomalies_azores/points_test.parquet"); T = pd.read_csv(f"{R}/runs/experience_anomalies_azores/analyse_complete.csv").set_index("groupe")
G = [c for c in P if c.startswith("g") and c[1:].isdigit()]
# 1. résultats
fig, (a, b) = plt.subplots(1, 2, figsize=(17, 6.3), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1.15]))
pers = ["toute la fauchée", "Jan–fév 2024", "Août–oct 2024", "Avr–mai 2025"]
for k, p in enumerate(pers):
    r, m = T.loc[p, "référence (cm)"], T.loc[p, "moyenne graines (cm)"]; gs = [T.loc[p, f"graine {g[1:]} (cm)"] for g in G]
    a.bar(k - .2, r, .38, color=REF, label="Référence" if k == 0 else None); a.bar(k + .2, m, .38, color=RES, label="Après fine-tuning sur anomalies" if k == 0 else None)
    a.plot([k + .2] * len(gs), gs, "_", color="white", ms=14, mew=2)
    a.text(k + .2, m + .03, f"−{v(T.loc[p, 'gain moyen (%)'], 1)} %", ha="center", fontsize=14, weight="bold", color=RES)
a.set_xticks(range(4), ["Toute la\nfauchée", "Jan–fév\n2024", "Août–oct\n2024", "Avr–mai\n2025"]); a.set_ylabel("RMSE (cm)"); a.set_ylim(0, 2.3)
a.legend(frameon=False, loc="upper left", fontsize=13); a.set_title("Erreur par période", loc="left"); a.grid(axis="y", color="#E4E9EC")
D = ["8–15 km", "15–25 km", "25–35 km", "35–50 km", "50–64 km"]; x = np.arange(5)
b.plot(x, [T.loc[d, "référence (cm)"] for d in D], "-o", color=REF, lw=3, ms=9, label="Référence")
b.plot(x, [T.loc[d, "moyenne graines (cm)"] for d in D], "-o", color=RES, lw=3, ms=9, label="Après fine-tuning sur anomalies")
for k, d in enumerate(D):
    b.text(k, T.loc[d, "moyenne graines (cm)"] - .045, (f"−{v(T.loc[d, 'gain moyen (%)'], 0)} %" if round(T.loc[d, 'gain moyen (%)']) > 0 else "0 %"), ha="center", color=RES, fontsize=14, weight="bold")
b.set_xticks(x, D); b.set_xlabel("Distance à la trace nadir"); b.set_ylabel("RMSE (cm)"); b.set_ylim(1.3, 1.85); b.legend(frameon=False, loc="upper left"); b.grid(axis="y", color="#E4E9EC")
b.set_title("Erreur selon la distance au nadir", loc="left")
fig.suptitle(f"Apprendre les anomalies · Açores, multi patch, SSH seule · 92 passages de test · gain total {v(T.loc['toute la fauchée', 'gain moyen (%)'], 1)} % "
             f"[IC 95 % : {v(T.loc['toute la fauchée', 'IC gain bas (%)'], 1)} à {v(T.loc['toute la fauchée', 'IC gain haut (%)'], 1)} %]", x=.01, ha="left", fontsize=14, color="#4F5F6A")
fig.savefig(f"{F}/acores_anomalies_resultats.png", dpi=170); plt.close(fig)
# 2. courbes
J = [json.load(open(f"{R}/runs/experience_anomalies_azores/anomalies_azo_g{g[1:]}.json")) for g in G]; ref = J[0]["reference_seule"]["val"]
fig, (a, b) = plt.subplots(1, 2, figsize=(15, 5.5), layout="constrained")
for (nom, ax, k, xs) in (("loss", a, "loss_train", np.arange(1, 31) * 100), ("val", b, "rmse_val", np.arange(31) * 100)):
    Y = np.array([j[k] for j in J]); ax.fill_between(xs, Y.min(0), Y.max(0), color=RES, alpha=.18, lw=0); ax.plot(xs, Y.mean(0), color=RES, lw=2.5, label="moyenne des 3 graines")
    ax.set_xlim(0, 3000); ax.set_xlabel("pas d'apprentissage"); ax.grid(color="#E4E9EC")
b.axhline(ref, color=REF, ls=":", lw=2); b.text(2980, ref + .005, f"référence seule : {v(ref)} cm", ha="right", va="bottom", fontsize=13)
for j in J: b.plot(j["pas_meilleur"], j["meilleure_val"], "o", color=RES, ms=8, mec="white")
a.set_ylim(0); a.set_ylabel("MSE normalisée de l'anomalie"); a.set_title("Loss d'entraînement", loc="left"); a.legend(frameon=False)
b.set_ylabel("RMSE de validation (cm)"); b.set_title("Validation (ronds : meilleur pas)", loc="left")
fig.savefig(f"{F}/acores_anomalies_courbes.png", dpi=170); plt.close(fig)
# 3. un passage : celui où le gain absolu (graine 0) est le plus proche du gain médian parmi les passages à forte erreur de référence
e = P.assign(r2=P.anomalie ** 2, f2=(P.anomalie - P.g0) ** 2).groupby("exemple")[["r2", "f2"]].mean().pipe(np.sqrt) * 100
cand = e[e.r2 > e.r2.median()]; g = (cand.r2 - cand.f2); i = int((g - g.median()).abs().idxmin())
import sys; sys.path += [*[f"{R}/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
import outils_entrainement as E
te = E.jeux_anomalies("acores")[2]      # exemples de test
rn, c, rk = te.brut(i); ref_pts = te.rc[i, :len(c)]; karin = c[:, 2]; pred = P[P.exemple == i].g0.values; x_, y_ = c[:, 0] / 1e3, c[:, 1] / 1e3
nad = np.argwhere(te.ds.entrees[i] != 0); kx, ky = ((nad[:, 1] + .5) * 7.5 - 480), (480 - (nad[:, 0] + .5) * 7.5)
date = str(te.ds.meta.t_debut.iat[i])[:10]; mid = np.median(karin); q = np.ceil(np.percentile(abs(karin - mid), 98) * 20) / 20; qe = .05
fig, ax = plt.subplots(1, 5, figsize=(20, 7.5), layout="constrained")
L5 = [("KaRIn (vérité)", karin - mid, "s"), ("Référence", ref_pts - mid, "s"), ("Après fine-tuning anomalies", ref_pts + pred - mid, "s"),
      (f"Erreur de la référence\nRMSE {v(e.r2[i])} cm", ref_pts - karin, "e"), (f"Erreur après correction\nRMSE {v(e.f2[i])} cm", ref_pts + pred - karin, "e")]
for a, (t, w, k) in zip(ax, L5):
    im = a.scatter(x_, y_, c=w, s=5, marker="s", cmap="RdBu_r" if k == "s" else "PuOr_r", vmin=-(q if k == "s" else qe), vmax=(q if k == "s" else qe))
    a.plot(kx, ky, "k.", ms=1.5); a.set_aspect(1); a.set_xticks([]); a.set_yticks([]); a.set_title(t, loc="left", fontsize=14)
    a.set_xlim(x_.min() - 30, x_.max() + 30); a.set_ylim(y_.min() - 10, y_.max() + 10)
    if a in (ax[2], ax[4]): fig.colorbar(im, ax=a, shrink=.7, label="SSH, médiane retirée (m)" if k == "s" else "écart à KaRIn (m)")
fig.suptitle(f"Passage du {date} (exemple de test n° {i + 1}, graine 0) · points noirs : trace nadir", x=.01, ha="left", fontsize=14, color="#4F5F6A")
fig.savefig(f"{F}/acores_anomalies_exemple.png", dpi=170); print("exemple", i + 1, date, round(e.r2[i], 2), round(e.f2[i], 2))
