"""Figure du bilan de la partie 1 : erreur de NeurOST (sans fine-tuning) selon le nombre de jours de traces nadir reçues,
comparée à ce que le fine-tuning à 1 nadir obtient avec la seule trace du passage.

Entrée : my_work/donnees/analyses/rmse/rmse_selon_jours_de_traces.json (4_analyses/rmse_selon_jours_de_traces.py)
Utilisation, depuis la racine du dépôt :  python my_work/scripts/5_figures/figure_bilan_partie1.py
Sortie : my_work/figures/2_fine_tuning_ssh/bilan_partie1.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RACINE = next(p for p in Path(__file__).resolve().parents if (p / "src" / "interp_utils.py").exists())
ENTREE = RACINE / "my_work/donnees/analyses/rmse/rmse_selon_jours_de_traces.json"
SORTIE = RACINE / "my_work/figures/2_fine_tuning_ssh/bilan_partie1.png"
COULEURS = {"ssh": "#087E8B", "ssh_sst": "#E07A1F"}
NOMS = {"ssh": "SSH seule", "ssh_sst": "SSH + SST"}
BLEU_NUIT, GRIS = "#0B3954", "#5C6B73"
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRIS,
                     "axes.labelcolor": GRIS, "xtick.color": GRIS, "ytick.color": GRIS, "axes.titlecolor": BLEU_NUIT,
                     "axes.titlesize": 14, "axes.titleweight": "bold", "axes.grid": True, "grid.color": "#DDE4E9",
                     "legend.frameon": False, "legend.fontsize": 11})
v = lambda x: f"{x:.2f}".replace(".", ",")


def main():
    r = json.load(open(ENTREE))
    n_jours = [2 * k + 1 if k < 15 else 30 for k in r["k"]]           # jours de traces reçus
    fig, ax = plt.subplots(figsize=(11, 6.2), constrained_layout=True)
    X0 = -3                                                            # position de « trace du passage seule »
    ax.axvline(-1, color=GRIS, lw=0.8)
    for nom, c in COULEURS.items():
        ax.plot(n_jours, r["NeurOST"][nom], "o-", color=c, lw=2.2, ms=6,
                label=f"NeurOST d'origine, {NOMS[nom]}, traces SWOT nadir + Sentinel-6")
        ax.text(30.6, r["NeurOST"][nom][-1], f"{v(r['NeurOST'][nom][-1])} cm", color=c, fontsize=11, va="center")
        t = r["1 trace"][nom]
        ft = np.mean(t["fine-tuning"])
        # la trace du passage seule : avant (cercle vide) et après fine-tuning (cercle plein), reliés par une flèche
        ax.plot(X0, t["avant"], "o", mfc="white", mec=c, mew=2, ms=9)
        ax.plot(X0, ft, "o", color=c, ms=9)
        ax.annotate("", xy=(X0, ft + 0.2), xytext=(X0, t["avant"] - 0.2), arrowprops=dict(arrowstyle="->", color=c, lw=1.8))
    t, ts = r["1 trace"]["ssh"], r["1 trace"]["ssh_sst"]
    ax.text(X0 - 0.6, 13.4, f"fine-tuning, SSH seule : {v(t['avant'])} → {v(np.mean(t['fine-tuning']))} cm",
            color=COULEURS["ssh"], fontsize=11)
    ax.text(X0 - 0.6, 2.2, f"fine-tuning, SSH + SST : {v(ts['avant'])} → {v(np.mean(ts['fine-tuning']))} cm",
            color=COULEURS["ssh_sst"], fontsize=11)
    ax.text(0.99, 0.97, f"prédire 0 (variabilité de la SSH) : {v(r['prédire 0'])} cm, hors échelle", transform=ax.transAxes,
            color=GRIS, ha="right", va="top", fontsize=11)
    ax.set_xticks([X0, 1, 3, 5, 7, 11, 15, 21, 30], ["trace du\npassage\nseule", "1", "3", "5", "7", "11", "15", "21", "30"])
    ax.set_xlim(X0 - 1.5, 34)
    ax.set_ylim(0, 14.5)
    ax.set_xlabel("jours de traces nadir données à NeurOST, centrés sur le passage")
    ax.set_ylabel("RMSE sous la fauchée (cm)")
    ax.set_title(f"Gulf Stream, {r['n_passages']} passages de test : plus de traces fait bien mieux que le fine-tuning", loc="left")
    ax.legend(loc="upper right", bbox_to_anchor=(1, 0.9))
    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(SORTIE, dpi=170)
    print("écrit", SORTIE)


if __name__ == "__main__":
    main()
