"""Les deux références à 2 nadirs (partie 2) sur un passage de test, dans la même présentation que celles à 1 nadir
(figure de la partie 1, notebooks/figures_fine_tuning.ipynb §6-0), pour les comparer à l'œil.

NeurOST d'origine, sans fine-tuning, reçoit la SSH de SWOT nadir et de Sentinel-6 sur les 30 jours centrés sur le passage
(construire_entrees_2sats.py), seule (modèle SSH seule) ou avec 30 jours de SST MUR (modèle SSH + SST). Les deux cartes
sont calculées sur le seul patch d'évaluation, sans fusion de patchs voisins.

Utilisation, depuis la racine du dépôt :
    python my_work/scripts/5_figures/figure_references_2_nadirs.py [--passage 20240210T021041]
Sortie : my_work/figures/13_apprentissage_anomalies/references_2_nadirs.png
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "3_entrainement"))
import outils_entrainement as O

L_KM, N = 960, 128
CASE_KM = L_KM / N
ECHELLE_SSH = 0.5                                  # couleurs de -0,5 à +0,5 m, comme la figure de la partie 1
BLEU_NUIT, GRIS = "#0B3954", "#5C6B73"
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRIS,
                     "axes.labelcolor": GRIS, "xtick.color": GRIS, "ytick.color": GRIS, "axes.titlecolor": BLEU_NUIT,
                     "axes.titlesize": 14, "axes.titleweight": "bold"})


def km(lignes, colonnes):
    """Case (ligne, colonne) -> centre (x, y) en km sur le patch."""
    return -L_KM / 2 + CASE_KM * (colonnes + 0.5), L_KM / 2 - CASE_KM * (lignes + 0.5)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--passage", default="20240210T021041", help="morceau du nom du fichier SWOT du passage de test")
    a = p.parse_args()

    avec, sans = (O.DeuxNadirs("gulf_stream", "single", "test", sst=s) for s in (True, False))
    i = int(np.flatnonzero(avec.ds.meta.fichier.str.contains(a.passage).values)[0])
    assert avec.disponible[i], "entrées 2 nadirs non calculées pour ce passage"
    date = str(avec.ds.meta.t_debut.iat[i])[:10]
    x, y = avec[i]
    points = y[O.J][y[O.J, :, 2] != 0].numpy()                     # (colonne, ligne, SSH normalisée) des points KaRIn
    verite = np.full((N, N), np.nan)
    verite[np.rint(points[:, 1]).astype(int), np.rint(points[:, 0]).astype(int)] = points[:, 2] * O.STD_SSH + O.MOY_SSH
    fauchee = np.isfinite(verite)
    sst = x[O.J, 1].numpy()
    sst = np.where(sst != 0, sst * 8.726 + 293.307 - 273.15, np.nan)  # normalisation NeurOST -> °C
    traces = (x[:, 0] != 0).any(0).numpy()                          # cases mesurées au moins un jour sur les 30
    trace_jour = (avec.ds[i][0][O.J, 0] != 0).numpy()              # trace nadir SWOT du passage (jour 15)

    references = []
    for nom, entree, titre in (("ssh", sans[i][0], "2 nadirs, SSH seule"), ("ssh_sst", x, "2 nadirs + SST")):
        m = O.modele(nom)
        with torch.no_grad():
            sortie = m(entree[None].to(O.device))[:, O.J]
            v = O.interpolate_values(sortie, torch.from_numpy(points[None, :, :2]).to(O.device))[0].cpu().numpy()
        rmse = 100 * O.STD_SSH * np.sqrt(np.mean((v - points[:, 2]) ** 2))   # au point KaRIn exact, comme les tableaux
        references.append((sortie[0].cpu().numpy().squeeze() * O.STD_SSH + O.MOY_SSH,
                           f"Référence {titre}\nRMSE sous la fauchée {rmse:.2f} cm".replace(".", ",")))

    etendue = [-L_KM / 2, L_KM / 2, -L_KM / 2, L_KM / 2]
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.3), constrained_layout=True)
    for ax, (carte, titre) in zip(axs, references):
        image = ax.imshow(carte, cmap="RdBu_r", vmin=-ECHELLE_SSH, vmax=ECHELLE_SSH, extent=etendue)
        ax.set_title(titre, loc="left", fontsize=13)
    image_sst = axs[2].imshow(sst, cmap="Greys_r", extent=etendue, alpha=0.55)
    axs[2].imshow(verite, cmap="RdBu_r", vmin=-ECHELLE_SSH, vmax=ECHELLE_SSH, extent=etendue)
    axs[2].set_title(f"Vérité KaRIn, sur la SST du jour\n{date[8:10]}/{date[5:7]}/{date[:4]}", loc="left", fontsize=13)
    for ax in axs:
        ax.plot(*km(*np.nonzero(traces)), ".", color="#8A8A8A", ms=0.8)     # traces des 30 jours
        ax.plot(*km(*np.nonzero(trace_jour)), "k.", ms=1.5)                  # trace du passage
        ax.contour(fauchee, levels=[0.5], colors=GRIS, linewidths=0.8, extent=etendue, origin="upper")
        ax.set_xlabel("x (km)")
    axs[0].set_ylabel("y (km)")
    fig.colorbar(image, ax=axs[:2], shrink=0.8, label="SSH (m)")
    fig.colorbar(image_sst, ax=axs[2], shrink=0.8, label="SST (°C)")
    sortie = O.RACINE / "my_work/figures/13_apprentissage_anomalies/references_2_nadirs.png"
    fig.savefig(sortie, dpi=200)
    print("écrit", sortie)


if __name__ == "__main__":
    main()
