# Scripts archivés

Scripts des études préliminaires. Leurs résultats sont dans `my_work/runs/archive/` (voir son README).
Les chemins ont été mis à jour vers les dossiers d'archive : ils restent relançables depuis la racine du projet.

| script | rôle | pourquoi archivé |
|---|---|---|
| `lister_passages.py` | première liste des passages de la boîte GS | remplacé par le notebook 01 |
| `select_regions.py` | extraire des feuilles NeurOST d'une région (Açores) | analyse d'avant le fine-tuning |
| `entrainer_toutes_feuilles.py` | fine-tuning sur les 44 feuilles qui se chevauchent | jeu abandonné (redondant) |
| `tester_seuil_nadir.py` | effet du seuil de cases nadir, 44 feuilles | conclusion acquise : aucun effet |
| `construire_dataset_GS_seuil75.py` | exemples nadir → KaRIn, gardés à partir de 75 cases nadir : a produit les jeux actuels ; utilisé par `lancer_azores.sh` et `lancer_kuroshio.sh` | remplacé par `construire_dataset.py` (sans seuil) |
| `tester_hyperparametres.py` | lr, batch, dropout, BatchNorm, gel, feuille 23 | refait dans `experience1.py` |
| `entrainer_pavage.py` | pavage, validation sur le pavage | refait dans `experience1.py` (validation feuille 23) |
| `precalculer_sst_feuilles.py` | SST MUR sur les 44 feuilles | à adapter au pavage quand on reprendra la SST |
| `entrainer_sst.py` | fine-tuning SSH + SST, 44 feuilles | idem |
| `telecharger_sst_manquante.sh`, `lancer_sst_apres_telechargement.sh` | téléchargement MUR et enchaînement SST | terminé (734 jours, 11/07/2023 → 13/07/2025) |
| `suite_calculs.sh` | enchaînement automatique analyses → figures de la présentation | appelait les anciens scripts de figures, remplacés par les notebooks |

Autres dossiers :
- `decks_pptx/` : construction des deux anciens decks .pptx (`build_deck.js`, `build_deck_entrainement.js`, `node_modules/`, `make_charts.py`, `make_figures.py`, `figure_pavage.py`).
- `scripts_figures_encadrants/` : premiers scripts de figures de la présentation Slides, remplacés par `notebooks/figures_fine_tuning.ipynb`.
