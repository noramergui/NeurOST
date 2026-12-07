# Jeu des 44 feuilles NeurOST du Gulf Stream (archivé)

Feuilles de `input_data/coord_grids_gulfstream.npy`, qui se chevauchent fortement : un passage traverse en médiane
17 feuilles, d'où ~15 exemples presque identiques par passage.

- `passages_GS_feuilles.csv` : 1 859 passages sur l'emprise des 44 feuilles
- `exemples_GS_toutes_feuilles.*` : 29 713 exemples, dont 22 574 gardés (train 10 360 / val 2 112 / test 4 048)
- `sst_GS_feuilles.npy`, `sst_GS_dates.npy` : SST MUR sur les 44 feuilles, 734 jours (2 Go)

Remplacé par le pavage sans chevauchement (`donnees/exemples_GS_pavage.*`), qui donne le même modèle
avec 6,5 fois moins d'exemples. La SST est à recalculer sur le pavage quand on la reprendra.
