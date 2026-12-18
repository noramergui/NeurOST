# Présentations pour les encadrants

Toutes les commandes se lancent depuis la racine du projet. Les graphiques sont des images PNG
(Keynote n'affiche pas les graphiques natifs de pptxgenjs).

## Deck 1 : construire les paires nadir → KaRIn — `NeurOST_paires_nadir_KaRIn.pptx`

Chaîne de traitement (notebooks 01-02), puis les deux jeux de données de l'expérience 1 (A : feuille 23, B : pavage)
et pourquoi les 44 feuilles NeurOST qui se chevauchent ont été abandonnées.

    python3 my_work/presentations/make_figures.py my_work/presentations/figures   # figures du notebook 02
    python3 my_work/presentations/figure_pavage.py                                # carte du pavage
    python3 my_work/presentations/make_charts.py                                  # graphiques des deux decks
    NODE_PATH=my_work/presentations/node_modules node my_work/presentations/build_deck.js

## Deck 2 : fine-tuning — `entrainement/NeurOST_fine_tuning.pptx`

Introduction et chemin parcouru → méthode (notebook 03) → premier résultat (feuille 23) → expérience 1 (en cours)
→ études préliminaires, étiquetées en haut à droite de chaque slide :
- NOTEBOOK 03 : premier résultat, feuille 23 ;
- ÉTUDE PRÉLIMINAIRE : conclusions utiles, protocole refait dans l'expérience 1 ;
- ABANDONNÉ : 44 feuilles qui se chevauchent, gardé pour expliquer le choix du pavage ;
- PRÉLIMINAIRE · à refaire : SST sur les 44 feuilles.

Les chiffres et courbes sont lus dans `entrainement/runs/` (copies des résultats de `my_work/runs/`).

    NODE_PATH=my_work/presentations/node_modules node my_work/presentations/entrainement/build_deck_entrainement.js
