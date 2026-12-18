# Figures, rangées par thème

| Dossier | Contenu | Produit par |
| --- | --- | --- |
| `1_construction_dataset/` | maillage, calendrier | `notebooks/figures_fine_tuning.ipynb` §1 à 4 |
| `2_fine_tuning_ssh/` | 1 nadir, SSH seule : cartes, réglages et comparaison des placements de patchs (archivés) ; `references_1_nadir.png` ; `bilan_partie1.png` | `notebooks/figures_fine_tuning.ipynb` §5 à 7 ; `scripts/5_figures/figure_references.py --nadirs 1` ; `scripts/5_figures/figure_bilan_partie1.py` |
| `3_fine_tuning_sst_30j/` | 1 nadir + SST : courbes, cartes, quantité de données, spectres | `notebooks/figures_fine_tuning.ipynb` §8 ; `psd_selon_distance_1_nadir.png` : `scripts/4_analyses/psd_1_nadir_distance.py` ; `sst_masquee_ssh.png` et `bande15_50_recap.png` : scripts archivés |
| `5_analyses_neurost_swot/` | colonnes de la fauchée utilisées pour les spectres | `scripts/5_figures/figure_colonnes_psd.py` |
| `1_construction_dataset/carte_zones.png` | patchs d'entraînement et d'évaluation, Gulf Stream et Açores | `scripts/5_figures/figure_zones.py` |
| `courbes_entrainement/` | loss d'entraînement et RMSE de validation de chaque expérience (patchs tirés au hasard, 3 graines) | `scripts/5_figures/figure_courbes.py` |
| `13_apprentissage_anomalies/` | anomalies, Gulf Stream et Açores ; `tous_gs/` et `tous_acores/` : une figure par passage de test ; `references_2_nadirs.png` : `figure_references.py --nadirs 2` | `scripts/4_analyses/`, `scripts/5_figures/` |
