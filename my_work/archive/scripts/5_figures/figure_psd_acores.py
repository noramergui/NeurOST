"""Açores : PSD (gauche) et score spectral (droite), tous les segments des 92 passages de test ensemble -> my_work/figures/6_acores/psd_score_acores.png
Même méthode que figures_analyses.ipynb (psd, resolution_effective). Données : psd_single_multi.py Azo. Lancer depuis la racine."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, scipy.signal
R = "/home/nora/projects/NeurOST/my_work"; DX, NPT = 2.0, 200
def psd(segments):
    k, p = scipy.signal.welch(np.asarray(segments).flatten(), fs=1.0 / DX, nperseg=NPT, scaling="density", noverlap=0)
    return k[1:], p[1:]
def resolution_effective(k, score):
    sous = np.where(score < 0.5)[0]
    if len(sous) == 0 or sous[0] == 0: return np.nan
    i = sous[0]; f = (score[i - 1] - 0.5) / (score[i - 1] - score[i])
    return 1 / (k[i - 1] + f * (k[i] - k[i - 1]))
S = np.load(f"{R}/donnees/analyses/single_multi/Azo_psd.npz"); w = S["swot"]; pas = S["passage"]
C = [("reference", "Référence (2 satellites)", "#14232E", "-"), ("sst30_multi", "Modèle Gulf Stream, sans réentraînement", "#E07A1F", "-"),
     ("azo_single", "Réentraîné aux Açores, single patch", "#087E8B", "--"), ("azo_multi", "Réentraîné aux Açores, multi patch", "#257de0", "-")]
plt.rcParams.update({"font.size": 14, "axes.titleweight": "bold", "axes.titlecolor": "#0B3954"})
fig, (a, b) = plt.subplots(1, 2, figsize=(16, 7), layout="constrained"); k, pw = psd(w); a.loglog(k, pw, "k:", lw=2.5, label="SWOT KaRIn")
rng = np.random.default_rng(0); ids = np.unique(pas); print(len(w), "segments,", len(ids), "passages avec au moins un segment, sur 92")
idx = {i: np.flatnonzero(pas == i) for i in ids}; tir = [np.concatenate([idx[i] for i in rng.choice(ids, len(ids))]) for _ in range(300)]
for c, n, col, ls in C:
    _, pm = psd(S[c]); _, pe = psd(S[c] - w); sc = 1 - pe / pw; l = resolution_effective(k, sc)
    bo = [resolution_effective(k, 1 - psd(S[c][t] - w[t])[1] / psd(w[t])[1]) for t in tir]; ic = np.nanpercentile(bo, [2.5, 97.5])
    print(f"{n}: λx {l:.0f} km [{ic[0]:.0f} ; {ic[1]:.0f}] | score à 400/200/133/100/80/50 km", [round(float(np.interp(1 / x, k, sc)), 2) for x in (400, 200, 133, 100, 80, 50)], "| PSD modèle/SWOT à 100, 50 km", [round(float(np.interp(1/x, k, pm/pw)), 3) for x in (100, 50)])
    a.loglog(k, pm, color=col, ls=ls, lw=2.5, label=n); b.semilogx(k, sc, color=col, ls=ls, lw=2.5, label=f"{n} : {l:.0f} km")
    b.axvline(1 / l, color=col, ls=":", lw=1.2)
b.axhline(.5, color="k", ls=":"); b.set_ylim(0, 1)
for x in (a, b):
    x.axvspan(1 / 20, k.max(), color="gray", alpha=.1); x.grid(alpha=.3, which="both"); x.set_xlabel("Nombre d'onde (cycles/km)"); x.secondary_xaxis("top", functions=(lambda z: 1 / np.maximum(z, 1e-9), lambda z: 1 / np.maximum(z, 1e-9))).set_xlabel("Longueur d'onde (km)")
a.set_ylabel("PSD (m² / (cycles/km))"); b.set_ylabel("Score : 1 − PSD(erreur) / PSD(SWOT)"); a.set_title("Açores : spectres"); b.set_title("Açores : score spectral"); a.legend(fontsize=12, loc="lower left"); b.legend(fontsize=12, title="Résolution (score = 0,5)", loc="upper right")
fig.savefig(f"{R}/figures/6_acores/psd_score_acores.png", dpi=180)
