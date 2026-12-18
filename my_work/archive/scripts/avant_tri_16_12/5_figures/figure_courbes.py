"""Courbes d'entraînement de chaque expérience : loss d'entraînement et RMSE de validation au fil des pas, Gulf Stream et Açores.

Une figure par expérience, 2 x 2 panneaux : une ligne par région ; à gauche la loss d'entraînement (moyenne sur chaque
tranche de 100 pas), à droite la RMSE de validation (mesurée tous les 100 pas). Pas 0 = NeurOST d'origine, avant
fine-tuning ; pour la loss, il vient de 4_analyses/loss_pas0.py (à lancer avant).
Courbe = moyenne des 3 graines, bande = min–max ; point = meilleur pas de chaque graine (poids gardés).
Tirets : niveau avant entraînement. Pointillés : référence. À 1 nadir, la référence est NeurOST d'origine, c'est-à-dire le
niveau avant entraînement. À 2 nadirs + SST, la référence est la carte fusionnée (RMSE de validation seulement) ; pour les
anomalies, c'est la référence seule (anomalie prédite nulle), en loss comme en RMSE.

Utilisation, depuis la racine du dépôt :
    python my_work/scripts/5_figures/figure_courbes.py [expérience ...]
Expériences : 1_nadir_ssh, 1_nadir_ssh_sst, 2_nadirs_ssh_sst, 2_nadirs_ssh, anomalies (défaut : toutes).
Sorties : my_work/figures/courbes_entrainement/courbes_<expérience>.png
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RACINE = next(p for p in Path(__file__).resolve().parents if (p / "src" / "interp_utils.py").exists())
RUNS = RACINE / "my_work/runs"
SORTIE = RACINE / "my_work/figures/courbes_entrainement"
PAS0 = RACINE / "my_work/donnees/analyses/courbes/loss_pas0.json"
GRAINES = (0, 1, 2)
# expérience -> (titre, région -> motif du fichier de résultats, avec {g} pour la graine)
EXPERIENCES = {
    "1_nadir_ssh": ("1 nadir, SSH seule", {"gulf_stream": "experience_1_nadir/gulf_stream_ssh_aleatoire_g{g}.json",
                                          "acores": "experience_1_nadir/acores_ssh_aleatoire_g{g}.json"}),
    "1_nadir_ssh_sst": ("1 nadir + SST", {"gulf_stream": "experience_1_nadir/gulf_stream_ssh_sst_aleatoire_g{g}.json",
                                          "acores": "experience_1_nadir/acores_ssh_sst_aleatoire_g{g}.json"}),
    "2_nadirs_ssh_sst": ("2 nadirs + SST, fine-tuning direct", {"gulf_stream": "experience_2sats/2sats_g{g}.json",
                                                                 "acores": "experience_2sats_azores/2sats_azo_g{g}.json"}),
    "2_nadirs_ssh": ("2 nadirs sans SST, fine-tuning direct", {"gulf_stream": "experience_2sats_sans_sst/2sats_sans_sst_g{g}.json",
                                                               "acores": "experience_2sats_azores_sans_sst/2sats_azo_sans_sst_g{g}.json"}),
    "anomalies": ("2 nadirs + SST, apprentissage des anomalies", {"gulf_stream": "experience_anomalies/anomalies_g{g}.json",
                                                                 "acores": "experience_anomalies_azores/anomalies_azo_g{g}.json"}),
}
NOMS = {"gulf_stream": "Gulf Stream", "acores": "Açores"}
COULEURS = {"gulf_stream": "#087E8B", "acores": "#E07A1F"}
BLEU_NUIT, GRIS = "#0B3954", "#5C6B73"
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRIS,
                     "axes.labelcolor": GRIS, "xtick.color": GRIS, "ytick.color": GRIS, "axes.titlecolor": BLEU_NUIT,
                     "axes.titlesize": 14, "axes.titleweight": "bold", "axes.grid": True, "grid.color": "#DDE4E9",
                     "legend.frameon": False, "legend.fontsize": 11})
v = lambda x: f"{x:.2f}".replace(".", ",")


def figure(experience):
    titre, motifs = EXPERIENCES[experience]
    fig, axs = plt.subplots(2, 2, figsize=(14, 8.5), constrained_layout=True, sharex=True)
    pas0 = json.load(open(PAS0))[experience]
    for ligne, (region, motif) in enumerate(motifs.items()):
        R = [json.load(open(RUNS / motif.format(g=g))) for g in GRAINES]
        c = COULEURS[region]
        loss = np.column_stack([pas0[region]["pas0"], [r["loss_train"] for r in R]])
        pas_loss = 100 * np.arange(loss.shape[1])
        # référence : 1 nadir -> NeurOST d'origine (= avant) ; 2 nadirs + SST -> carte fusionnée ; anomalies -> référence seule
        ref_val = nom_ref = None
        if "reference_seule" in R[0]:
            ref_val, nom_ref = R[0]["reference_seule"]["val"], "référence seule"
        elif experience == "2_nadirs_ssh_sst":
            ref_val = json.load(open(RUNS / EXPERIENCES["anomalies"][1][region].format(g=0)))["reference_seule"]["val"]
            nom_ref = "référence (carte fusionnée)"
        avant = "avant entraînement = référence" if experience.startswith("1_nadir") else "avant entraînement"
        if experience.startswith("2_nadirs"):
            avant += " (1 patch)"
        val = np.array([r["rmse_val"] for r in R])
        pas_val = 100 * np.arange(val.shape[1])
        test = np.mean([r["test"] for r in R])

        a = axs[ligne, 0]
        a.plot(pas_loss, loss.mean(0), color=c, lw=2)
        a.fill_between(pas_loss, loss.min(0), loss.max(0), color=c, alpha=0.2, lw=0)
        a.axhline(loss[:, 0].mean(), color=GRIS, ls="--", lw=1.2, label=f"{avant} : {loss[:, 0].mean():.3f}".replace(".", ","))
        if "reference_seule" in pas0[region]:
            lr = pas0[region]["reference_seule"]
            a.axhline(lr, color=BLEU_NUIT, ls=":", lw=1.5, label=f"référence seule : {lr:.3f}".replace(".", ","))
        a.set_title(f"{NOMS[region]} : loss d'entraînement", loc="left")
        a.set_ylabel("loss (unités normalisées)")
        a.legend(loc="best")

        a = axs[ligne, 1]
        a.plot(pas_val, val.mean(0), color=c, lw=2, label="validation (moyenne des 3 graines)")
        a.fill_between(pas_val, val.min(0), val.max(0), color=c, alpha=0.2, lw=0)
        a.axhline(val[:, 0].mean(), color=GRIS, ls="--", lw=1.2, label=f"{avant} : {v(val[:, 0].mean())} cm")
        if ref_val is not None:
            a.axhline(ref_val, color=BLEU_NUIT, ls=":", lw=1.5, label=f"{nom_ref} : {v(ref_val)} cm")
        for r in R:
            a.plot(r["pas_meilleur"], r["meilleure_val"], "o", color=c, mec="white", ms=7)
        a.set_title(f"{NOMS[region]} : RMSE de validation (test : {v(test)} cm)", loc="left")
        a.set_ylabel("RMSE (cm)")
        a.legend(loc="best")
    for a in axs[1]:
        a.set_xlabel("pas d'entraînement")
    fig.suptitle(f"{titre} · patchs tirés au hasard, 3 graines (bande = min–max, point = meilleur pas)", x=0.01, ha="left",
                 fontsize=13, color=GRIS)
    SORTIE.mkdir(parents=True, exist_ok=True)
    f = SORTIE / f"courbes_{experience}.png"
    fig.savefig(f, dpi=170)
    print("écrit", f)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("experiences", nargs="*", choices=[[], *EXPERIENCES], default=[])
    a = p.parse_args()
    for e in a.experiences or EXPERIENCES:
        figure(e)


if __name__ == "__main__":
    main()
