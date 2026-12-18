#!/bin/bash
# Enchaîne, sans intervention, tout ce qui suit les calculs en cours (lancé en nohup : survit à la déconnexion).
#  1. reconstructions NeurOST swon 1 jour finies -> analyses (RMSE, PSD, fauchées) -> figures dans notebooks/analyses/figures
#  2. variantes de l'expérience 1 finies -> figures hyperparamètres de la présentation
#  3. expérience SST finie -> figures SST (courbes, cartes, quantité de données)
cd /home/nora/projects/NeurOST
L=my_work/runs/logs
(
  until grep -q "^FINI" $L/log_neurost_swon_1jour.txt; do sleep 60; done
  python3 my_work/scripts/4_analyses/analyses_neurost_swot.py calcul && python3 my_work/scripts/4_analyses/analyses_neurost_swot.py figures
  echo "ANALYSES FINIES $(date)"
) > $L/log_analyses_swon1j.txt 2>&1 &
(
  until grep -q FINI $L/log_experience1_variantes_A.txt && grep -q FINI $L/log_experience1_variantes_B.txt; do sleep 60; done
  python3 my_work/presentations/figures_encadrants.py hp
  echo "FIGURES HP FINIES $(date)"
) > $L/log_figures_hp.txt 2>&1 &
(
  until grep -q FINI $L/log_experience_sst_courbe.txt 2>/dev/null; do sleep 60; done
  CUDA_VISIBLE_DEVICES=0 python3 my_work/presentations/figures_encadrants.py sst
  echo "FIGURES SST FINIES $(date)"
) > $L/log_figures_sst.txt 2>&1 &
wait
