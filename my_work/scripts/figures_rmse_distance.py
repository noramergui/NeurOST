"""RMSE selon la distance au nadir : référence et fine-tuning SST 30 j multi patch (graine 0), une figure par zone.
Bande : IC à 95 % (1000 tirages de passages, dans chaque période). Sorties : my_work/figures/11_bilan_fauchee_imaginee/rmse_distance_{gulf_stream,acores}.png"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
R = "/home/nora/projects/NeurOST/my_work"; B = [0, 15, 25, 35, 45, 55, 70]; v = lambda x: f"{x:.2f}".replace(".", ",")
plt.rcParams.update({"font.size": 16, "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlecolor": "#0B3954", "axes.axisbelow": True})
for z, titre, ft, nom, n_pass in (("GS", "Gulf Stream", "Fine-tuning (multi patch)", "gulf_stream", 96), ("Azo", "Açores", "Fine-tuning aux Açores (multi patch)", "acores", 92)):
    d = pd.read_parquet(f"{R}/donnees/analyses/combinaison/points_regimes_{z}.parquet"); assert d.exemple.nunique() == n_pass
    d["b"] = np.digitize(d.dist, B) - 1; rng = np.random.default_rng(0); fig, ax = plt.subplots(figsize=(10, 6.4), layout="constrained")
    ids = {p: g.exemple.unique() for p, g in d.groupby("periode")}; tir = [np.concatenate([rng.choice(i, len(i)) for i in ids.values()]) for _ in range(1000)]
    for c, l, col in (("sst30_multi", ft, "#257de0"), ("reference", "Référence (2 satellites)", "#14232E")):
        e2 = (d[c] - d.swot) ** 2; s = e2.groupby([d.exemple, d.b]).agg(["sum", "size"]).unstack(fill_value=0); a, n = s["sum"], s["size"]
        y = 100 * np.sqrt(a.sum() / n.sum()).values; bo = np.array([100 * np.sqrt(a.loc[t].sum().values / n.loc[t].sum().values) for t in tir]); lo, hi = np.percentile(bo, [2.5, 97.5], axis=0)
        ax.fill_between(range(6), lo, hi, color=col, alpha=.15, lw=0); ax.plot(range(6), y, "-o", color=col, lw=3, ms=9, label=f"{l} : {v(100 * np.sqrt(e2.mean()))} cm")
        print(titre, c, np.round(y, 2), "IC bas", np.round(lo, 2), "haut", np.round(hi, 2))
    ax.set_xticks(range(6), [f"{p}–{q}" for p, q in zip(B[:-1], B[1:])]); ax.set_xlabel("Distance à la trace nadir (km)"); ax.set_ylabel("RMSE (cm)"); ax.set_ylim(0); ax.grid(axis="y", color="#E4E9EC")
    ax.set_title(f"{titre} : erreur selon la distance au nadir ({n_pass} passages de test)", loc="left", fontsize=15); ax.legend(frameon=False, title="Erreur sur toute la fauchée", loc="lower right")
    fig.savefig(f"{R}/figures/11_bilan_fauchee_imaginee/rmse_distance_{nom}.png", dpi=180); plt.close(fig)
