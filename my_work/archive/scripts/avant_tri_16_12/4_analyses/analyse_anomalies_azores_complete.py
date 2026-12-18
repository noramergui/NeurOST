"""Açores : copie d'analyse_anomalies.py pour experience_2_nadirs.py acores --cible anomalies (92 passages de test, patch central). Distance au nadir :
distance perpendiculaire à la droite ajustée sur les cases nadir (comme analyse_anomalies_azores.py). Sorties : runs/experience_anomalies_azores/analyse_complete.csv, points_test.parquet
Origine : Analyse de l'apprentissage des anomalies (experience_2_nadirs.py gulf_stream --cible anomalies) sur les 96 passages de test : par graine, par période, par distance au nadir.
IC à 95 % du gain sur la référence : 2000 tirages de passages, dans chaque période. (sorties : voir plus haut)
Lancer depuis la racine : python my_work/scripts/4_analyses/analyse_anomalies.py"""
import glob, json, re, sys
sys.path += [*["/home/nora/projects/NeurOST/my_work/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
import numpy as np, pandas as pd, torch
sys.argv = sys.argv[:1]
import outils_entrainement as E
_, _, te, S = E.jeux_anomalies("acores")      # exemples de test et échelle de normalisation
R = "/home/nora/projects/NeurOST/my_work/runs"
def distances(i):
    _, c, _ = te.brut(i); e = te.ds.entrees[i]; r_, c_ = np.nonzero(e); L_, N_ = 960e3, 128
    xy = np.c_[-L_ / 2 + (c_ + .5) * L_ / N_, -L_ / 2 + (N_ - 1 - r_ + .5) * L_ / N_]; m0 = xy.mean(0); u = np.linalg.svd(xy - m0, full_matrices=False)[2][0]
    return np.abs((c[:, :2] - m0) @ np.array([-u[1], u[0]])) / 1e3
dates = pd.to_datetime(te.ds.meta.t_debut, format="mixed")
per = np.where(dates < "2024-03-01", "Jan–fév 2024", np.where(dates.dt.year == 2024, "Août–oct 2024", "Avr–mai 2025"))
P = []
for i in range(len(te)):
    rn, c, rk = te.brut(i); P.append(pd.DataFrame(dict(exemple=i, periode=per[i], dist=distances(i), anomalie=rk)))
P = pd.concat(P, ignore_index=True)
m = E.modele("ssh")
for f in sorted(glob.glob(f"{R}/experience_anomalies_azores/poids_anomalies_azo_g*.pt")):
    g = int(re.search(r"_g(\d+)", f).group(1)); m.load_state_dict(torch.load(f)); m.eval(); v = []
    with torch.no_grad():
        for i in range(len(te)):
            x, y = te[i]; c = y[E.J][: len(P[P.exemple == i])]
            v.append((E.interpolate_values(m(x[None].cuda())[:, E.J], c[None, :, :2].cuda())[0].cpu().numpy() * S))
    P[f"g{g}"] = np.concatenate(v)
G = [c for c in P if c.startswith("g")]
P["e_ref"] = P.anomalie ** 2
for g in G: P[f"e_{g}"] = (P.anomalie - P[g]) ** 2
rm = lambda x, c: 100 * np.sqrt(x[c].mean())
L = []
def ligne(nom, x, b=None):
    d = {"groupe": nom, "n_points": len(x), "référence (cm)": rm(x, "e_ref")}
    for g in G: d[f"graine {g[1:]} (cm)"] = rm(x, f"e_{g}")
    d["moyenne graines (cm)"] = np.mean([d[f"graine {g[1:]} (cm)"] for g in G]); d["gain moyen (%)"] = 100 * (1 - d["moyenne graines (cm)"] / d["référence (cm)"])
    if b is not None: d["IC gain bas (%)"], d["IC gain haut (%)"] = b
    L.append(d)
# IC par passage, toutes graines confondues (gain de la moyenne des graines)
agg = P.groupby(["periode", "exemple"])[["e_ref"] + [f"e_{g}" for g in G]].agg(["sum", "count"])
rng = np.random.default_rng(0); ids = {p: agg.loc[p].index.values for p in agg.index.unique(0)}
def ic(sel_points=None):
    A = agg if sel_points is None else P[sel_points].groupby(["periode", "exemple"])[["e_ref"] + [f"e_{g}" for g in G]].agg(["sum", "count"])
    out = []
    for _ in range(2000):
        t = pd.concat([A.loc[p].iloc[rng.integers(0, len(A.loc[p]), len(A.loc[p]))] for p in A.index.unique(0)])
        r = np.sqrt(t[("e_ref", "sum")].sum() / t[("e_ref", "count")].sum()); f = np.mean([np.sqrt(t[(f"e_{g}", "sum")].sum() / t[(f"e_{g}", "count")].sum()) for g in G])
        out.append(100 * (1 - f / r))
    return tuple(np.percentile(out, [2.5, 97.5]))
ligne("toute la fauchée", P, ic())
for p in ("Jan–fév 2024", "Août–oct 2024", "Avr–mai 2025"): ligne(p, P[P.periode == p])
B = [8, 15, 25, 35, 50, 64]
for a, b in zip(B[:-1], B[1:]): s = (P.dist >= a) & (P.dist < b); ligne(f"{a}–{b} km", P[s], ic(s))
pas = {g: json.load(open(f"{R}/experience_anomalies_azores/anomalies_azo_{g}.json"))["pas_meilleur"] for g in ["g" + g[1:] for g in G]}
T = pd.DataFrame(L); T.to_csv(f"{R}/experience_anomalies_azores/analyse_complete.csv", index=False); P.to_parquet(f"{R}/experience_anomalies_azores/points_test.parquet")
pd.set_option("display.width", 250); print("meilleurs pas", pas); print(T.round(2).to_string(index=False))
