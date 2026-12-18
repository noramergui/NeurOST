"""Repère « nadir étendu » sur la fauchée KaRIn, Gulf Stream, 96 passages de test (mêmes exemples, mêmes points que experience_2_nadirs.py gulf_stream --cible anomalies).
On travaille dans les cases 7,5 km de nos exemples : cases nadir de l'entrée, cases KaRIn de la cible.
Direction de la trace : droite ajustée (ACP) sur les centres des cases nadir du passage ; s = abscisse le long de la trace.
Pour chaque case KaRIn, on lit le nadir à la même abscisse s (interpolation linéaire le long de la trace) = report perpendiculaire.
  (a) nadir pur      : SSH estimée = nadir(s)                                    (aucune carte)
  (b) carte + écart  : SSH estimée = référence(case) + [nadir − référence](s)    (écart mesuré aux cases nadir, recopié en travers)
Comparés à : référence seule, apprentissage des anomalies (graines 0-2, runs/experience_anomalies/points_test.parquet).
RMSE globale (IC 95 % du gain par tirage de passages dans chaque période) et par classe de distance au nadir.
Sorties : my_work/runs/experience_anomalies/nadir_etendu.csv, nadir_etendu_points.parquet
Lancer depuis la racine du projet."""
import sys
sys.path += [*["/home/nora/projects/NeurOST/my_work/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
import numpy as np, pandas as pd
import outils_entrainement as E
te = E.jeux_anomalies("gulf_stream")[2]      # exemples de test
R = "/home/nora/projects/NeurOST/my_work/runs/experience_anomalies"
L, N = 960e3, 128
P = pd.read_parquet(f"{R}/points_test.parquet")                     # même ordre de points que te.brut(i)

lignes, ecarts_trace, trous = [], [], []
for i in range(len(te)):
    rn, c, rk = te.brut(i)
    e = te.ds.entrees[i].astype(np.float64)
    r_, c_ = np.nonzero(e)                                           # cases nadir : image[ligne, colonne], nord en haut
    xn = -L / 2 + (c_ + .5) * L / N                                  # centre de case en m (même convention que la cible)
    yn = -L / 2 + (N - 1 - r_ + .5) * L / N
    vn, rnn = e[r_, c_], rn[r_, c_]                                  # nadir (m) et écart nadir − référence (m)
    # direction de la trace par ACP sur les cases nadir
    m0 = np.array([xn.mean(), yn.mean()]); u = np.linalg.svd(np.c_[xn, yn] - m0, full_matrices=False)[2][0]
    sn = (np.c_[xn, yn] - m0) @ u
    ecarts_trace.append(np.abs((np.c_[xn, yn] - m0) @ np.array([-u[1], u[0]])).max())
    o = np.argsort(sn); sn, vn, rnn = sn[o], vn[o], rnn[o]
    sk = (c[:, :2] - m0) @ u                                         # abscisse des cases KaRIn le long de la trace
    a = np.interp(sk, sn, vn)
    ok = np.isfinite(rnn)
    b_ecart = np.interp(sk, sn[ok], rnn[ok]) if ok.sum() > 1 else np.full(len(sk), np.nan)
    # trou de nadir : distance (le long de la trace) à la case nadir la plus proche
    trous.append(np.min(np.abs(sk[:, None] - sn[None, :]), axis=1))
    lignes.append(pd.DataFrame(dict(exemple=i, e_a=a - c[:, 2],               # (a) nadir pur − KaRIn
                                    e_b=b_ecart - rk)))                        # (b) (réf + écart) − KaRIn = écart − anomalie KaRIn
Q = pd.concat(lignes, ignore_index=True)
assert len(Q) == len(P)
Q["trou_km"] = np.concatenate(trous) / 1e3
for k in ["periode", "dist", "anomalie", "g0", "g1", "g2"]:
    Q[k] = P[k].values
Q["e_ref"] = -Q.anomalie                                                 # référence − KaRIn
for g in (0, 1, 2):
    Q[f"e_g{g}"] = Q[f"g{g}"] - Q.anomalie                              # (réf + anomalie prédite) − KaRIn
Q["e_anomalies"] = Q[["e_g0", "e_g1", "e_g2"]].mean(axis=1)              # moyenne des 3 graines (pour l'affichage)
Q = Q[np.isfinite(Q.e_ref) & np.isfinite(Q.e_b)].reset_index(drop=True)
print(f"écart max des cases nadir à la droite ajustée : médiane {np.median(ecarts_trace) / 1e3:.1f} km, max {np.max(ecarts_trace) / 1e3:.1f} km | "
      f"points à plus de 20 km d'une case nadir le long de la trace : {100 * (Q.trou_km > 20).mean():.1f} %")

rmse = lambda e: 100 * np.sqrt(np.mean(np.square(e)))
MOD = {"Référence seule": "e_ref", "(a) nadir étendu pur": "e_a", "(b) carte + écart nadir étendu": "e_b",
       "Anomalies, graine 0": "e_g0", "Anomalies, graine 1": "e_g1", "Anomalies, graine 2": "e_g2"}
CL = [(8, 15), (15, 25), (25, 35), (35, 50), (50, 64)]
rows = []
for nom, col in MOD.items():
    d = {"modèle": nom, "global": rmse(Q[col])}
    for a_, b_ in CL:
        s = Q[(Q.dist >= a_) & (Q.dist < b_)]; d[f"{a_}–{b_} km"] = rmse(s[col])
    rows.append(d)
T = pd.DataFrame(rows)

# IC 95 % des gains, par tirage de passages dans chaque période (comme analyse_anomalies.py)
rng = np.random.default_rng(0)
grp = Q.groupby("exemple")
sse = grp[[c for c in MOD.values()] + ["e_anomalies"]].agg(lambda e: float(np.sum(np.square(e)))); n = grp.size()
per = grp.periode.first()
def tirage():
    idx = np.concatenate([rng.choice(per.index[per == p], (per == p).sum()) for p in per.unique()]); return idx
B = [tirage() for _ in range(2000)]
def gain(col_a, col_b):   # gain relatif de b par rapport à a, en %
    f = lambda idx: 100 * (1 - np.sqrt(sse.loc[idx, col_b].sum() / n.loc[idx].sum()) / np.sqrt(sse.loc[idx, col_a].sum() / n.loc[idx].sum()))
    v = [f(idx) for idx in B]; return f(sse.index), np.percentile(v, 2.5), np.percentile(v, 97.5)
pd.set_option("display.width", 200); pd.set_option("display.precision", 2)
print(T.to_string(index=False))
for a_, b_, lab in [("e_ref", "e_a", "(a) vs référence"), ("e_ref", "e_b", "(b) vs référence"), ("e_ref", "e_anomalies", "anomalies (moy. 3 graines) vs référence"),
                    ("e_b", "e_anomalies", "anomalies vs (b)")]:
    g, lo, hi = gain(a_, b_); print(f"gain {lab} : {g:+.2f} % [{lo:+.2f} ; {hi:+.2f}]")
T.to_csv(f"{R}/nadir_etendu.csv", index=False)
Q.to_parquet(f"{R}/nadir_etendu_points.parquet")
