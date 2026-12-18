#!/bin/bash
# Test de généralisation sur un patch jamais vu : le Kuroshio (patch NeurOST natif n° 4864, centre 145,9°E, 35,25°N).
#   1. passages SWOT qui traversent le patch      -> donnees/passages_Kuro.csv
#   2. exemples nadir -> KaRIn (mêmes règles)      -> donnees/exemples_Kuro_single.{npz,csv}
#   3. SST MUR sur le patch                       -> donnees/sst_Kuro_single_*
#   4. référence NeurOST (SSH + SST 30 j, swon + Sentinel-6 LR dt) sur les 3 périodes de test, grille de 44 patchs
#      autour (input_data/coord_grids_kuroshio.npy)  -> predictions/merged_products/NeurOST_SSH-SST_Kuro_swon_s6lr_test/
#   5. évaluation de tous les modèles               -> runs/evaluation_autre_patch/Kuro/
# Lancer depuis la racine du projet :  nohup setsid bash my_work/scripts/3_entrainement/lancer_kuroshio.sh > /dev/null 2>&1 &
cd /home/nora/projects/NeurOST
D=my_work/donnees; L=my_work/runs/logs; S=my_work/scripts
LOG=$L/log_kuroshio.txt
set -e
echo "=== 1. passages $(date)" > $LOG
python -u $S/1_donnees/lister_passages_feuilles.py /data1/data/obs/level3/SWOT/V-3 $D/coord_grids_Kuro_single.npy $D/passages_Kuro.csv > $L/log_passages_Kuro.txt 2>&1
echo "    $(($(wc -l < $D/passages_Kuro.csv) - 1)) passages" >> $LOG
echo "=== 2. exemples $(date)" >> $LOG
python -u $S/archive/construire_dataset_GS_seuil75.py $D/coord_grids_Kuro_single.npy $D/passages_Kuro.csv $D/exemples_Kuro_single > $L/log_dataset_Kuro.txt 2>&1
echo "=== 3. SST $(date)" >> $LOG
python -u $S/1_donnees/precalculer_sst_pavage.py $D/sst_Kuro_single $D/coord_grids_Kuro_single.npy > $L/log_sst_Kuro.txt 2>&1
echo "=== 4. référence $(date)" >> $LOG
GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1)
NOM=NeurOST_SSH-SST_Kuro_swon_s6lr_test
for p in 20240110:20240220 20240828:20241008 20250416:20250527; do
    debut=${p%:*}; fin=${p#*:}
    CUDA_VISIBLE_DEVICES=$GPU python predict_ssh.py --start $debut --end $fin --batch_size 50 --n_cpu_workers 8 \
        --coord_grid_path input_data/coord_grids_kuroshio.npy --experiment_name $NOM \
        --withheld_sats al alg c2n h2b j3n s3a s3b s6a-hr > $L/log_predict_${NOM}_${debut}.txt 2>&1
    python merge_maps.py --start $debut --end $fin --n_cpu_workers 8 --coord_grid_path input_data/coord_grids_kuroshio.npy \
        --experiment_name $NOM > $L/log_merge_${NOM}_${debut}.txt 2>&1
    echo "    période $debut : $(ls predictions/merged_products/$NOM | wc -l) cartes $(date)" >> $LOG
done
echo "=== 5. évaluation $(date)" >> $LOG
CUDA_VISIBLE_DEVICES=$GPU python $S/4_analyses/evaluer_autre_patch.py Kuro > $L/log_evaluation_Kuro.txt 2>&1
echo "FINI $(date)" >> $LOG
