#!/bin/bash
# Graines 1 et 2 des anomalies aux Açores, puis analyse. Détaché :  nohup setsid bash my_work/scripts/3_entrainement/chaine_anomalies_azores_graines.sh > /dev/null 2>&1 &
cd /home/nora/projects/NeurOST
L=my_work/runs/logs
G=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1)
for g in 1 2; do
    CUDA_VISIBLE_DEVICES=$G python -W ignore -u my_work/scripts/3_entrainement/experience_anomalies_azores.py $g > $L/log_anomalies_azores_g$g.txt 2>&1
done
CUDA_VISIBLE_DEVICES=$G python -W ignore my_work/scripts/4_analyses/analyse_anomalies_azores.py > $L/log_analyse_anomalies_azores.txt 2>&1
echo FINI >> $L/log_analyse_anomalies_azores.txt
