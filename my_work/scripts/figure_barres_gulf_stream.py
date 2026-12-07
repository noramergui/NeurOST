"""Gulf Stream : erreur sur le test (96 passages), référence, NeurOST d'origine avec les mêmes entrées (hachuré) et fine-tunings ; fine-tunings : moyenne de 3 graines, trait = min-max. -> my_work/figures/12_deck_suite/gulf_stream_erreurs.png"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
R = "/home/nora/projects/NeurOST/my_work"; v = lambda x: f"{x:.2f}".replace(".", ",")
plt.rcParams.update({"font.size": 18, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9AA7AF", "text.color": "#14232E", "xtick.color": "#4F5F6A", "ytick.color": "#14232E"})
ref = [x for k, x in json.load(open(f"{R}/runs/evaluation_reference/resume.json"))["rmse_globale_cm"].items() if k.startswith("NeurOST référence")][0]
t = lambda f, m, j: [r["test"] for r in json.load(open(f"{R}/runs/{f}/final.json"))["runs"] if r["modele"] == m and r["jeu"] == j]
o = lambda f, m: [json.load(open(f"{R}/runs/{f}/final.json"))["avant"][m]["test"]]     # NeurOST d'origine, mêmes entrées, sans fine-tuning
L = []
for n, f, m, c in (("SSH seule", "experience_sst", "ssh", "#8796A0"), ("SST 1 j", "experience_sst_1j", "ssh_sst", "#E07A1F"), ("SST 30 j", "experience_sst", "ssh_sst", "#257de0")):
    L += [(f"NeurOST d'origine, {n}", o(f, m), c, True)] + [(f"Fine-tuning {n}, {p}", t(f, m, j), c, False) for p, j in (("single patch", "A"), ("multi patch", "B"))]
L += [("Référence (2 satellites)", [ref], "#14232E", False)]
fig, ax = plt.subplots(figsize=(15, 9))
for k, (n, x, c, orig) in enumerate(L[::-1]):
    m = np.mean(x); ax.barh(k, m, .68, color="white" if orig else c, edgecolor=c, lw=2, hatch="//" if orig else None); print(n, np.round(x, 2), round(m, 2))
    if len(x) > 1: ax.errorbar(m, k, xerr=[[m - min(x)], [max(x) - m]], color="#14232E", capsize=4, lw=1.5)
    ax.text(max(x) + .15, k, f"{v(m)} cm", va="center", fontsize=20, weight="bold")
ax.set_yticks(range(len(L)), [l[0] for l in L[::-1]]); ax.set_xlim(0, 19); ax.set_xlabel("Erreur sur le test (cm)"); ax.tick_params(axis="y", length=0)
fig.tight_layout(); fig.savefig(f"{R}/figures/12_deck_suite/gulf_stream_erreurs.png", dpi=180)
