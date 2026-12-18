"""Analyse rapide des anomalies aux Açores (experience_anomalies_azores.py) : RMSE par classe de distance au nadir et IC 95 % du gain sur la référence
(tirage de passages dans chaque période), pour le réentraînement (graines disponibles) et le transfert du modèle Gulf Stream (graine 0).
Distance au nadir : distance perpendiculaire à la droite ajustée sur les cases nadir (comme nadir_etendu.py). Lancer depuis la racine."""
import glob, re, sys
sys.argv = [sys.argv[0], "0"]
sys.path += [*["/home/nora/projects/NeurOST/my_work/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
import numpy as np, pandas as pd, torch
SRC = open("/home/nora/projects/NeurOST/my_work/scripts/3_entrainement/experience_anomalies_azores.py").read().split("E.STD_SSH = S")[0]
ns = {"__name__": "analyse"}; exec(compile(SRC, "experience_anomalies_azores.py", "exec"), ns)
E, te, S_AZ, S_GS = ns["E"], ns["te"], ns["S"], ns["S_GS"]
R = "/home/nora/projects/NeurOST/my_work/runs"; L, N = 960e3, 128
dates = pd.to_datetime(te.ds.meta.t_debut, format="mixed")
per = np.where(dates < "2024-03-01", "Jan–fév 2024", np.where(dates.dt.year == 2024, "Août–oct 2024", "Avr–mai 2025"))
modeles = {f"réentraîné g{re.search(r'_g(\d+)', f).group(1)}": (f, S_AZ) for f in sorted(glob.glob(f"{R}/experience_anomalies_azores/poids_anomalies_azo_g*.pt"))}
modeles["transfert GS g0"] = (f"{R}/experience_anomalies/poids_anomalies_g0.pt", S_GS)
P = []
for i in range(len(te)):
    rn, c, rk = te.brut(i); e = te.ds.entrees[i]
    r_, c_ = np.nonzero(e); xy = np.c_[-L / 2 + (c_ + .5) * L / N, -L / 2 + (N - 1 - r_ + .5) * L / N]
    m0 = xy.mean(0); u = np.linalg.svd(xy - m0, full_matrices=False)[2][0]
    d = np.abs((c[:, :2] - m0) @ np.array([-u[1], u[0]])) / 1e3
    P.append(pd.DataFrame(dict(exemple=i, periode=per[i], dist=d, e_ref=-rk)))
P = pd.concat(P, ignore_index=True)
m = E.modele("ssh")
for nom, (f, s) in modeles.items():
    m.load_state_dict(torch.load(f)); m.eval(); v = []
    with torch.no_grad():
        for i in range(len(te)):
            te.s = s; x, y = te[i]; n = int((P.exemple == i).sum()); c = y[E.J][:n]
            v.append(E.interpolate_values(m(x[None].cuda())[:, E.J], c[None, :, :2].cuda())[0].cpu().numpy() * s)
    P[nom] = np.concatenate(v) + P.e_ref                          # anomalie prédite − anomalie KaRIn = erreur de (réf + anomalie)
P = P[np.isfinite(P.e_ref)]
rm = lambda e: 100 * np.sqrt(np.mean(np.square(e)))
CL = [(8, 15), (15, 25), (25, 35), (35, 50), (50, 64)]
cols = ["e_ref"] + list(modeles)
T = pd.DataFrame([{"modèle": c, "global": rm(P[c]), **{f"{a}–{b} km": rm(P.loc[(P.dist >= a) & (P.dist < b), c]) for a, b in CL}} for c in cols])
pd.set_option("display.width", 200); pd.set_option("display.precision", 3); print(T.to_string(index=False))
g = P.groupby("exemple"); sse = g[cols].agg(lambda e: float(np.sum(np.square(e)))); n = g.size(); pe = g.periode.first()
rng = np.random.default_rng(0)
B = [np.concatenate([rng.choice(pe.index[pe == p], (pe == p).sum()) for p in pe.unique()]) for _ in range(2000)]
for c in modeles:
    f = lambda idx: 100 * (1 - np.sqrt(sse.loc[idx, c].sum() / n.loc[idx].sum()) / np.sqrt(sse.loc[idx, "e_ref"].sum() / n.loc[idx].sum()))
    v = [f(idx) for idx in B]; print(f"gain {c} vs référence : {f(sse.index):+.2f} % [{np.percentile(v, 2.5):+.2f} ; {np.percentile(v, 97.5):+.2f}]")
for p in pe.unique():
    idx = pe.index[pe == p]
    print(p, " ".join(f"{c}: {100 * (1 - np.sqrt(sse.loc[idx, c].sum() / sse.loc[idx, 'e_ref'].sum())):+.1f} %" for c in modeles))
T.to_csv(f"{R}/experience_anomalies_azores/analyse.csv", index=False)
