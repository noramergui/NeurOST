# Études préliminaires (avant l'expérience 1)

Résultats gardés pour mémoire : ils expliquent les choix de l'expérience 1. Aucun n'est à relancer tel quel.

| dossier | script (dans scripts/archive/) | ce que ça a montré |
|---|---|---|
| `feuille23_notebook03/` | notebook 03 | run 1 (dropout coupé par erreur) et run 2 (dropout actif) sur la feuille 23 : 13,24 → 12,03 cm en validation, 12,52 → 11,79 cm en test |
| `etude_hyperparametres_feuille23/` | `tester_hyperparametres.py` | feuille 23, 30 époques, 3 graines : BatchNorm figées indispensables ; lr et batch changent la vitesse, pas le niveau ; traducteur gelé = 84 % du gain avec 0,3 % des poids |
| `44_feuilles/` | `entrainer_toutes_feuilles.py`, `tester_seuil_nadir.py` | 44 feuilles NeurOST qui se chevauchent : 10,66 → 9,55 cm en val, presque rien de plus que la feuille 23 seule ; le seuil de cases nadir ne change rien |
| `pavage_preliminaire/` | `entrainer_pavage.py` | pavage sans chevauchement, val sur le pavage : même résultat que les 44 feuilles avec 6,5 fois moins d'exemples → la redondance n'apporte rien |
| `sst_44_feuilles/` | `precalculer_sst_feuilles.py`, `entrainer_sst.py` | SSH + SST sur les 44 feuilles : test 9,30 → 5,42 cm (SST 30 jours), 5,97 cm (jours 0-15), 6,50 cm (jour 15 seul) |
| `logs_divers/` | — | vide pour l'instant |

Les chemins dans les scripts archivés ont été mis à jour vers ces dossiers : ils peuvent être relus et relancés si besoin.

- `decks_fine_tuning/` : résultats (json, csv, logs) que montrait l'ancien deck `NeurOST_fine_tuning.pptx`.
