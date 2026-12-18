#!/bin/bash
# Chaîne du fine-tuning aux Açores (lancer depuis la racine du projet, en nohup), une fois la liste des passages faite :
#   lister_passages_feuilles.py (emprise large) -> donnees/passages_Azo_pavage.csv
#  1. exemples : single patch, pavage A (38°W–19°W, 25°N–37°N, 2 x 2), pavage B (40°W–17°W, 29°N–37°N, 1 x 3)
#  2. SST MUR : un fichier par jeu
#  3. fine-tuning (experience_azores.py) sur le GPU le plus libre
cd /home/nora/projects/NeurOST
D=my_work/donnees; L=my_work/runs/logs; S=my_work/scripts
set -e
echo "=== 1. exemples $(date)" > $L/log_azores_chaine.txt
for jeu in single pavA pavB; do
    python -u $S/archive/construire_dataset_GS_seuil75.py $D/coord_grids_Azo_$jeu.npy $D/passages_Azo_pavage.csv $D/exemples_Azo_$jeu > $L/log_dataset_Azo_$jeu.txt 2>&1
done
echo "=== 2. SST $(date)" >> $L/log_azores_chaine.txt
for jeu in single pavA pavB; do
    python -u $S/1_donnees/precalculer_sst_pavage.py $D/sst_Azo_$jeu $D/coord_grids_Azo_$jeu.npy > $L/log_sst_Azo_$jeu.txt 2>&1
done
echo "=== 3. fine-tuning $(date)" >> $L/log_azores_chaine.txt
GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1)
echo "GPU choisi : $GPU" >> $L/log_azores_chaine.txt
CUDA_VISIBLE_DEVICES=$GPU python -u $S/3_entrainement/experience_azores.py > $L/log_experience_azores.txt 2>&1
echo "FINI $(date)" >> $L/log_azores_chaine.txt
