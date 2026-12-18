"""Les références NeurOST sur un passage de test, avant tout fine-tuning : SSH seule et SSH + SST, à côté de la vérité KaRIn.

Deux figures, dans la même présentation et à la même échelle de couleurs, pour les comparer à l'œil :
  --nadirs 1  (partie 1) : NeurOST reçoit seulement la trace nadir du passage, au jour 15 (29 jours vides)
              -> figures/2_fine_tuning_ssh/references_1_nadir.png
  --nadirs 2  (partie 2) : NeurOST reçoit SWOT nadir et Sentinel-6 sur les 30 jours centrés sur le passage
              (construire_entrees_2sats.py) -> figures/13_apprentissage_anomalies/references_2_nadirs.png
Par défaut, les deux.

Modèles : poids d'origine de NeurOST, SSH seule (canal SSH seulement) et SSH + SST (30 jours de SST MUR en plus).
Les cartes sont la sortie du jour 15 sur le seul patch d'évaluation, sans fusion de patchs voisins. La RMSE est calculée
aux points KaRIn exacts, comme dans les tableaux.

Utilisation, depuis la racine du dépôt :
    python my_work/scripts/5_figures/figure_references.py [--nadirs 1|2] [--passage 20240210T021041]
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
ECHELLE_SSH = 0.5                                  # couleurs de -0,5 à +0,5 m
MOY_SST, STD_SST = 293.307, 8.726                  # normalisation de la SST dans NeurOST (K)
SORTIES = {1: "2_fine_tuning_ssh/references_1_nadir.png", 2: "13_apprentissage_anomalies/references_2_nadirs.png"}
BLEU_NUIT, GRIS = "#0B3954", "#5C6B73"
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRIS,
                     "axes.labelcolor": GRIS, "xtick.color": GRIS, "ytick.color": GRIS, "axes.titlecolor": BLEU_NUIT,
                     "axes.titlesize": 14, "axes.titleweight": "bold"})


def km(lignes, colonnes):
    """Case (ligne, colonne) -> centre (x, y) en km sur le patch."""
    return -L_KM / 2 + CASE_KM * (colonnes + 0.5), L_KM / 2 - CASE_KM * (lignes + 0.5)


def entrees(nadirs, passage):
    """Entrée (30, 2, 128, 128) avec SST, cible, date et trace du passage, pour le passage de test choisi."""
    ds = O.DeuxNadirs("gulf_stream", "single", "test") if nadirs == 2 else O.exemples("gulf_stream", "single", "test", sst="mur")
    meta = ds.ds.meta if nadirs == 2 else ds.meta
    i = int(np.flatnonzero(meta.fichier.str.contains(passage).values)[0])
    if nadirs == 2:
        assert ds.disponible[i], "entrées 2 nadirs non calculées pour ce passage"
    x, y = ds[i]
    trace = ((ds.ds if nadirs == 2 else ds)[i][0][O.J, 0] != 0).numpy()     # trace nadir SWOT du passage (jour 15)
    return x, y, str(meta.t_debut.iat[i])[:10], trace


def figure(nadirs, passage):
    x, y, date, trace = entrees(nadirs, passage)
    points = y[O.J][y[O.J, :, 2] != 0].numpy()                     # (colonne, ligne, SSH normalisée) des points KaRIn
    verite = np.full((N, N), np.nan)
    verite[np.rint(points[:, 1]).astype(int), np.rint(points[:, 0]).astype(int)] = points[:, 2] * O.STD_SSH + O.MOY_SSH
    fauchee = np.isfinite(verite)
    sst = x[O.J, 1].numpy()
    sst = np.where(sst != 0, sst * STD_SST + MOY_SST - 273.15, np.nan)
    toutes_traces = (x[:, 0] != 0).any(0).numpy()                   # cases mesurées au moins un jour sur les 30

    references = []
    for nom, entree, titre in (("ssh", x[:, :1], "SSH seule"), ("ssh_sst", x, "SSH + SST")):
        m = O.modele(nom)
        with torch.no_grad():
            sortie = m(entree[None].to(O.device))[:, O.J]
            v = O.interpolate_values(sortie, torch.from_numpy(points[None, :, :2]).to(O.device))[0].cpu().numpy()
        rmse = 100 * O.STD_SSH * np.sqrt(np.mean((v - points[:, 2]) ** 2))
        references.append((sortie[0].cpu().numpy().squeeze() * O.STD_SSH + O.MOY_SSH,
                           f"Référence {nadirs} nadir{'s' if nadirs > 1 else ''}, {titre}\n"
                           f"RMSE sous la fauchée {rmse:.2f} cm".replace(".", ",")))
        print(f"{nadirs} nadir(s), {titre} : {rmse:.2f} cm")

    etendue = [-L_KM / 2, L_KM / 2, -L_KM / 2, L_KM / 2]
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.3), constrained_layout=True)
    for ax, (carte, titre) in zip(axs, references):
        image = ax.imshow(carte, cmap="RdBu_r", vmin=-ECHELLE_SSH, vmax=ECHELLE_SSH, extent=etendue)
        ax.set_title(titre, loc="left", fontsize=13)
    axs[2].imshow(verite, cmap="RdBu_r", vmin=-ECHELLE_SSH, vmax=ECHELLE_SSH, extent=etendue)
    axs[2].set_title(f"Vérité KaRIn du jour\n{date[8:10]}/{date[5:7]}/{date[:4]}", loc="left", fontsize=13)
    for ax in axs:
        if nadirs == 2:
            if ax != axs[2]:
                ax.plot(*km(*np.nonzero(toutes_traces)), ".", color="#8A8A8A", ms=0.8)    # traces des 30 jours
        ax.plot(*km(*np.nonzero(trace)), "k.", ms=1.5)                               # trace du passage
        ax.contour(fauchee, levels=[0.5], colors=GRIS, linewidths=0.8, extent=etendue, origin="upper")
        ax.grid(False)
        ax.set_xlabel("x (km)")
    axs[0].set_ylabel("y (km)")
    fig.colorbar(image, shrink=0.8, label="SSH (m)")
    sortie = O.RACINE / "my_work/figures" / SORTIES[nadirs]
    fig.savefig(sortie, dpi=200)
    print("écrit", sortie)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nadirs", type=int, choices=[1, 2], help="1 ou 2 nadirs (défaut : les deux figures)")
    p.add_argument("--passage", default="20240210T021041", help="morceau du nom du fichier SWOT du passage de test")
    a = p.parse_args()
    for nadirs in [a.nadirs] if a.nadirs else [1, 2]:
        figure(nadirs, a.passage)


if __name__ == "__main__":
    main()
