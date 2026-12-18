#!/bin/bash
# Référence NeurOST (SSH + SST 30 j, swon + Sentinel-6 LR, mêmes options que lancer_reference_test.sh) sur les périodes
# d'ENTRAÎNEMENT et de VALIDATION, ACORES (copie de lancer_reference_trainval.sh, grille coord_grids_azores), pour l'apprentissage des anomalies (nadir − référence -> KaRIn − référence).
# Pour chaque période : prédiction, fusion, extraction des valeurs utiles (extraire_reference.py, jeux GS_aleatoire et feuille23),
# puis suppression des cartes et des prédictions non fusionnées de la période (seules les valeurs extraites sont gardées).
# Variable JEUX : jeux à extraire (défaut « Azo_aleatoire Azo_single »), ex. JEUX=Azo_single pour ne refaire que le patch d'évaluation.
# Lancer depuis la racine du projet :  nohup setsid bash my_work/scripts/2_reference/lancer_reference_trainval_azores.sh > /dev/null 2>&1 &
cd /home/nora/projects/NeurOST
L=my_work/runs/logs; LOG=$L/log_reference_trainval_azores.txt; S=my_work/scripts
NOM=NeurOST_SSH-SST_Azo_swon_s6lr_trainval; GRILLE=input_data/coord_grids_azores.npy
RETIRES="al alg c2n h2b j3n s3a s3b s6a-hr"
PERIODES=${PERIODES:-"20230727:20231107 20231129:20231219 20240313:20240625 20240717:20240806 20241030:20250211 20250305:20250325 20250618:20250628"}
GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1)
echo "=== début $(date) | $PERIODES | GPU $GPU" >> $LOG
for p in $PERIODES; do
    debut=${p%:*}; fin=${p#*:}
    CUDA_VISIBLE_DEVICES=$GPU python predict_ssh.py --start $debut --end $fin --batch_size 50 --n_cpu_workers 8 \
        --coord_grid_path $GRILLE --experiment_name $NOM --withheld_sats $RETIRES > $L/log_predict_${NOM}_${debut}.txt 2>&1 \
        || { echo "ÉCHEC prédiction $debut $(date)" >> $LOG; continue; }
    python merge_maps.py --start $debut --end $fin --n_cpu_workers 8 --coord_grid_path $GRILLE --experiment_name $NOM \
        > $L/log_merge_${NOM}_${debut}.txt 2>&1 || { echo "ÉCHEC fusion $debut $(date)" >> $LOG; continue; }
    n=$(ls predictions/merged_products/$NOM | wc -l)
    for jeu in ${JEUX:-Azo_aleatoire Azo_single}; do
        python -W ignore $S/2_reference/extraire_reference.py $jeu predictions/merged_products/$NOM $debut $fin >> $LOG 2>&1 || echo "ÉCHEC extraction $jeu $debut" >> $LOG
    done
    rm -rf predictions/merged_products/$NOM predictions/unmerged_zarrs/${NOM}_unmerged_preds_${debut}_${fin}.zarr
    echo "=== période $debut-$fin : $n cartes, extraites puis supprimées $(date) | $(df -h --output=avail /home | tail -1)" >> $LOG
done
echo "FINI $(date)" >> $LOG
