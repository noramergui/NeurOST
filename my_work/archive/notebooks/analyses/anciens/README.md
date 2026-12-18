# Premiers notebooks d'analyse NeurOST / SWOT (archivés)

Gardés pour mémoire ; leurs méthodes de calcul sont reprises telles quelles dans `my_work/scripts/analyses_neurost_swot.py`.
Les figures qu'ils produisent vont dans `figures/` (ce dossier).

| notebook | ce qu'il faisait |
|---|---|
| `comparaison_swot.ipynb` | RMSE journalière NeurOST − SWOT (boîte Açores ou Gulf Stream), test de la demi-fenêtre de SSH |
| `psd_neurost_swot.ipynb` | PSD le long de la fauchée et score spectral (méthode de référence) |
| `plot_swot_obs.ipynb` | carte des traces SWOT d'un jour |
| `sepration_passes.ipynb` | séparation des passes swon dans la boîte Gulf Stream |
| `split_data_fine_tuning.ipynb` | premier schéma du découpage train / val / test |
| `test_jours_KaRIn.ipynb` | test du nombre de points KaRIn par patch |
| `visualisation_patch.ipynb` | carte des 44 patchs NeurOST du Gulf Stream |

**À savoir avant de réutiliser leurs résultats :**
- les runs « swon » utilisés (`NeurOST_*_swon_1y`) retiraient 7 altimètres mais pas AltiKa (`alg`) ni Sentinel-6 LR
  (`s6a-lr`) : ce n'était pas « swon seul » ;
- la SST des runs SSH + SST couvrait les 30 jours (`--demi_fenetre` ne vidait que la SSH) ;
- dans `psd_neurost_swot.ipynb`, le dictionnaire `nst_dirs` associe « SSH + SST » au dossier SSH seule et inversement.
Les chemins vers `figures/` ont été mis à jour après le rangement. Les cartes `*_Nj_1month` utilisées par `comparaison_swot.ipynb`
ont été supprimées (26/11/2026) : il faudrait les refaire avec `merge_maps.py` depuis `predictions/unmerged_zarrs/archive/`.
