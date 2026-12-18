#!/bin/bash
# Attend la fin de lancer_reference_trainval_azores.sh, puis lance le transfert et l'entraînement graine 0 (experience_anomalies_azores.py).
# Détaché : continue même si la session se ferme.  nohup setsid bash my_work/scripts/3_entrainement/chaine_anomalies_azores.sh > /dev/null 2>&1 &
cd /home/nora/projects/NeurOST
L=my_work/runs/logs
until grep -q "^FINI" $L/log_reference_trainval_azores.txt; do sleep 30; done
G=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1)
CUDA_VISIBLE_DEVICES=$G python -W ignore -u my_work/scripts/3_entrainement/experience_anomalies_azores.py transfert > $L/log_anomalies_azores_transfert.txt 2>&1
CUDA_VISIBLE_DEVICES=$G python -W ignore -u my_work/scripts/3_entrainement/experience_anomalies_azores.py 0 > $L/log_anomalies_azores_g0.txt 2>&1
