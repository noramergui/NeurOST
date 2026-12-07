# Figures, rangées par thème

Toutes les figures actives sont produites par deux notebooks (une cellule par figure) :
`notebooks/figures_fine_tuning.ipynb` (dossiers 1 à 4) et `notebooks/figures_analyses.ipynb` (dossier 5).

| dossier | contenu | produit par |
|---|---|---|
| `1_construction_dataset/` | maillage et projection, calendrier train / val / test, cartes single / multi patch, pavage | `figures_fine_tuning.ipynb` §1–4 |
| `2_fine_tuning_ssh/` | courbes single / multi patch, cartes de sortie, une figure par hyperparamètre (`hp_*`) | `figures_fine_tuning.ipynb` §5–7 |
| `3_fine_tuning_sst_30j/` | expérience SSH + SST, SST sur 30 jours | `figures_fine_tuning.ipynb` §8 |
| `4_fine_tuning_sst_j15/` | expérience SSH + SST du jour : courbes, sorties, données, bilan, comparaisons SSH seule et NeurOST | `figures_fine_tuning.ipynb` §9 |
| `5_analyses_neurost_swot/` | NeurOST sur une fauchée SWOT : RMSE par passage, PSD, fauchées, SST 1 j / 30 j, trois configurations | `figures_analyses.ipynb` |
| `6_acores/` | propositions de pavage aux Açores (marée interne HRET + bathymétrie) | `scripts/proposition_pavage_azores.py` |
| `archive/` | `anciennes_analyses/` (premiers notebooks), `deux_fauchees_par_jour/` (première version des analyses, `scripts/analyses_neurost_swot.py figures`), `anciens_decks/` (figures des decks .pptx) | — |
