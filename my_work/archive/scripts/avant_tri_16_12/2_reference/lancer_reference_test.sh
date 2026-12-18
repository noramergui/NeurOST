#!/bin/bash
# Run NeurOST de RÉFÉRENCE, seulement sur les périodes de TEST (motif de 231 jours depuis le 26/07/2023) :
#   10/01 → 20/02/2024, 28/08 → 08/10/2024, 16/04 → 27/05/2025  (entrées lues sur ±15 jours autour)
# Référence = modèle NeurOST SSH + SST, 2 satellites : swon (dt ; nrt identique à la V3 en 2025) + Sentinel-6 en temps
# différé (s6a-lr), 30 jours de SSH et 30 jours de SST MUR. Tous les autres altimètres retirés, dont s6a-hr.
# Gulf Stream puis Açores ; pour chacun, prédiction puis fusion de chaque période.
# Sorties : predictions/merged_products/NeurOST_SSH-SST_{GS,Azo}_swon_s6lr_test/ (une carte par jour de test)
# Lancer depuis la racine du projet :  nohup setsid bash my_work/scripts/2_reference/lancer_reference_test.sh > /dev/null 2>&1 &
cd /home/nora/projects/NeurOST
L=my_work/runs/logs
LOG=$L/log_reference_test.txt
PLACE_MIN_GO=100
RETIRES="al alg c2n h2b j3n s3a s3b s6a-hr"
PERIODES="20240110:20240220 20240828:20241008 20250416:20250527"
GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1)
echo "=== début $(date) | GPU $GPU" > $LOG
for run in "SSH-SST GS" "SSH-SST Azo"; do
    set -- $run; entree=$1; zone=$2
    if [ $zone = GS ]; then grille=input_data/coord_grids_gulfstream.npy; else grille=input_data/coord_grids_azores.npy; fi
    opt=""; [ $entree = SSH ] && opt="--no_sst"
    NOM=NeurOST_${entree}_${zone}_swon_s6lr_test
    for p in $PERIODES; do
        debut=${p%:*}; fin=${p#*:}
        echo "=== prédiction $NOM $debut-$fin $(date)" >> $LOG
        CUDA_VISIBLE_DEVICES=$GPU python predict_ssh.py --start $debut --end $fin --batch_size 50 --n_cpu_workers 8 $opt \
            --coord_grid_path $grille --experiment_name $NOM --withheld_sats $RETIRES > $L/log_predict_${NOM}_${debut}.txt 2>&1 \
            || { echo "ÉCHEC prédiction $NOM $debut $(date)" >> $LOG; continue; }
        libre=$(df --output=avail -BG predictions | tail -1 | tr -dc '0-9')
        if [ "$libre" -lt "$PLACE_MIN_GO" ]; then
            echo "FUSION NON LANCÉE $NOM $debut : ${libre} Go libres ($(date))" >> $LOG; continue
        fi
        python merge_maps.py --start $debut --end $fin --n_cpu_workers 8 --coord_grid_path $grille \
            --experiment_name $NOM > $L/log_merge_${NOM}_${debut}.txt 2>&1 || { echo "ÉCHEC fusion $NOM $debut $(date)" >> $LOG; continue; }
        echo "=== fusion finie $NOM $debut : $(ls predictions/merged_products/$NOM | wc -l) cartes en tout $(date)" >> $LOG
    done
done
echo "FINI $(date)" >> $LOG
