# my_work — fine-tuning de NeurOST : trace nadir SWOT → SSH sous la fauchée KaRIn (Gulf Stream)

Tout le travail personnel est ici. Le reste du dossier `NeurOST/` est le code d'origine de NeurOST
(`src/`, `predict_ssh.py`, `merge_maps.py`...), plus `predict_swon.py` (copie modifiée de `predict_ssh.py`,
voir plus bas) et les sorties de NeurOST dans `predictions/`.

**Où on en est.** Fine-tuning de NeurOST pour reconstruire KaRIn à partir d'une seule trace nadir.
Deux jeux d'entraînement (single patch = le patch Gulf Stream, multi patch = pavage de 8 patchs), validation et test
sur le patch Gulf Stream. Résultats (test) : SSH seule 12,52 → 11,7 cm ; SSH + SST du jour 16,4 → 8,2 cm.
Explications complètes : doc de cours « Comprendre le fine-tuning de NeurOST sur SWOT » (onglet Cours).

## Où est quoi

```
my_work/
├── README.md                    ce fichier
├── notebooks/
│   ├── figures_fine_tuning.ipynb   TOUTES les figures du fine-tuning (une cellule par figure) → figures/1_… à 4_…
│   ├── figures_analyses.ipynb      TOUTES les figures des analyses NeurOST / SWOT (une cellule par figure) → figures/5_analyses_neurost_swot/
│   ├── fine_tuning/                01 liste des passages → 02 paires du patch Gulf Stream → 03 entraînement pas à pas
│   └── analyses/anciens/          premiers notebooks d'analyse (voir son README : réglages à revoir)
├── figures/                     TOUTES les figures, rangées par thème (voir son README) ; figures/archive/ = anciennes figures
├── scripts/                     code ACTIF (voir la chaîne ci-dessous) ; scripts/archive/ = études préliminaires
├── donnees/
│   ├── passages_GS.csv, exemples_GS_feuille23.*     single patch (patch Gulf Stream, « feuille 23 » de NeurOST)
│   ├── coord_grids_GS_pavage.npy, passages_GS_pavage.csv, exemples_GS_pavage.*   multi patch (pavage)
│   ├── sst_GS_pavage_f23_*.npy  SST MUR sur les 8 patchs du pavage + le patch Gulf Stream (indice 8)
│   ├── analyses/                résultats des analyses NeurOST / SWOT (RMSE, segments PSD ; une_fauchee/)
│   └── archive_44_feuilles/     jeu des 44 feuilles NeurOST qui se chevauchent (abandonné)
├── runs/
│   ├── experience1/             SSH seule : grille, final, courbe, courbes, variantes_A/B (.json), poids_base_A/B.pt
│   ├── experience_sst/          SSH + SST, SST sur 30 jours : final.json, courbe.json, poids
│   ├── experience_sst_1j/       SSH + SST, SST du jour seulement : final.json, courbe.json, poids
│   ├── experience_azores/       fine-tuning aux Açores (single, pavages A et B) : resultats.json, poids (arrêté après 10 runs, reprenable)
│   ├── evaluation_reference/    NeurOST de référence (swon + S6, 30 jours) sur les exemples de test 2024
│   ├── notebook03/              poids écrits par le notebook 03
│   ├── logs/                    sorties texte des scripts
│   └── archive/                 résultats des études préliminaires (voir son README)
└── presentations/
    ├── README.md                liens vers la présentation Slides et le doc de cours (versions en ligne)
    ├── Comprendre_le_fine-tuning_de_NeurOST_sur_SWOT.pdf   copie du doc de cours
    └── archive/                 les deux anciens decks .pptx
```

## La chaîne, dans l'ordre

Tous les scripts se lancent depuis la racine du projet (`/home/nora/projects/NeurOST`) ; leur en-tête donne la commande.

| étape | quoi | produit |
|---|---|---|
| single patch | notebooks `fine_tuning/01_liste_passages_GS` puis `02_extraction_passage_GS` | `donnees/passages_GS.csv`, `donnees/exemples_GS_feuille23.*` |
| multi patch, 1 | `scripts/creer_pavage_GS.py` | `donnees/coord_grids_GS_pavage.npy` |
| multi patch, 2 | `scripts/lister_passages_feuilles.py` (~20 min) | `donnees/passages_GS_pavage.csv` |
| multi patch, 3 | `scripts/construire_dataset_GS.py` (partition par défaut) | `donnees/exemples_GS_pavage.*` |
| Dataset PyTorch | `scripts/dataset_swot.py` (vérifié par `scripts/test_dataset_swot.py`) | — |
| comprendre la boucle | notebook `fine_tuning/03_entrainement` | `runs/notebook03/` |
| expérience 1 (SSH seule) | `scripts/experience1.py grille`, `final`, `courbe` (+ `courbes`, `variantes A\|B`, `poids` pour les figures) | `runs/experience1/` |
| SST | `scripts/precalculer_sst_pavage.py` | `donnees/sst_GS_pavage_f23_*.npy` |
| expérience SST | `scripts/experience_sst.py final [j15]`, puis `courbe [j15]` (j15 = SST du jour seulement) | `runs/experience_sst[_j15]/` |
| figures du fine-tuning | `notebooks/figures_fine_tuning.ipynb` | `figures/1_…` à `figures/4_…` |
| NeurOST « swon seul » 2024 | `scripts/lancer_neurost_swon_1jour.sh` (via `predict_swon.py` + `merge_maps.py`) | `predictions/merged_products/*_swon1j_2024/` |
| analyses, cartes fusionnées | `scripts/analyses_neurost_swot.py calcul` (méthodes de `anciens/psd_neurost_swot` et `comparaison_swot`) | `donnees/analyses/rmse/RMSE_swon1j_*`, `psd_swon1j_*` |
| analyses, anciennes cartes | `scripts/psd_anciennes_cartes.py` | `donnees/analyses/psd_ancien_*` |
| analyses, une fauchée à la fois | `scripts/analyses_une_fauchee.py calcul`, puis `scripts/controle_sst_30j.py` | `donnees/analyses/une_fauchee/` |
| figures des analyses | `notebooks/figures_analyses.ipynb` | `figures/5_analyses_neurost_swot/` |
| Açores, pavage | `scripts/proposition_pavage_azores.py` (cartes), `scripts/creer_pavage_GS.py <boîte>` | `figures/6_acores/`, `donnees/coord_grids_Azo_*.npy` |
| Açores, fine-tuning | `scripts/lancer_azores.sh` (exemples, SST, puis `experience_azores.py`) | `runs/experience_azores/` |
| courbes rapides | `scripts/tracer_courbes.py <logs ou .json>` | une image de courbes loss / RMSE |

## En dehors de my_work

- `predict_swon.py` (racine) : `predict_ssh.py` + deux options, `--demi_fenetre` (jours de SSH gardés autour du jour
  central) et `--sst_demi_fenetre` (jours de SST gardés). Doit être lancé depuis la racine.
- `predictions/merged_products/` : en haut, les runs utilisés (`*_swon1j_2024` = swon seul + SST du jour ;
  `*_swon_1y` = anciens runs avec swon + AltiKa + Sentinel-6 LR et SST 30 jours ; `*_swon_s6_2024` = swon + Sentinel-6 HR,
  SST 30 jours). Les anciens runs fusionnés ont été supprimés (place disque) ; leurs cartes non fusionnées restent dans
  `predictions/unmerged_zarrs/archive/`.

## Ce qui est archivé et pourquoi

- **Les 44 feuilles NeurOST qui se chevauchent** : un passage y donnait ~15 exemples presque identiques ; le pavage
  donne le même modèle avec 6,5 fois moins d'exemples.
- **L'étude des hyperparamètres sur la feuille 23** : refaite dans l'expérience 1.
- **Les premiers notebooks d'analyse** (`notebooks/analyses/anciens/`) : leurs runs « swon » gardaient AltiKa et
  Sentinel-6 LR et la SST sur 30 jours ; refaits proprement (scripts d'analyse + `figures_analyses.ipynb`).
- **Les anciens decks .pptx** (`presentations/archive/`) : remplacés par la présentation Slides ; leurs scripts dans `scripts/archive/decks_pptx/`, leurs figures dans `figures/archive/anciens_decks/`.
