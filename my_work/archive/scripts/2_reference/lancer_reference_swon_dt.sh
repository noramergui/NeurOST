#!/bin/bash
# Refait les 4 runs NeurOST de référence de 2024 (swon + Sentinel-6 HR, 30 jours de SSH et de SST) avec le swon corrigé :
# du 01/07 au 19/11/2024, swon dt (vNov2024) au lieu de l'ancien swon nrt (vT22024), qui différait du nadir SWOT V3.
# (anciens fichiers : input_data/archive_cmems_sla/ ; ancien cache SSH : input_data/sla_cache/archive/ ;
#  anciennes prédictions non fusionnées : predictions/unmerged_zarrs/archive/*_ancien_swon_nrt_*)
# Ordre : SSH seule GS (reconstruit le cache SSH 2024), SSH + SST GS, SSH seule Açores, SSH + SST Açores.
# Après chaque prédiction : suppression des anciennes cartes fusionnées de CE run (accord de Nora, 30/11/2026), puis fusion
# (seulement s'il reste au moins 150 Go).
# Lancer depuis la racine du projet :  nohup setsid bash my_work/scripts/2_reference/lancer_reference_swon_dt.sh > /dev/null 2>&1 &
cd /home/nora/projects/NeurOST
L=my_work/runs/logs
LOG=$L/log_reference_swon_dt.txt
PLACE_MIN_GO=150
RETIRES="al alg c2n h2b j3n s3a s3b s6a-lr"
# GPU le moins chargé au lancement
GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1)
echo "=== début $(date) | GPU $GPU" > $LOG
for run in "SSH GS" "SSH-SST GS" "SSH Azo" "SSH-SST Azo"; do
    set -- $run; entree=$1; zone=$2
    if [ $zone = GS ]; then grille=input_data/coord_grids_gulfstream.npy; else grille=input_data/coord_grids_azores.npy; fi
    opt=""; [ $entree = SSH ] && opt="--no_sst"
    NOM=NeurOST_${entree}_${zone}_swon_s6_2024
    echo "=== prédiction $NOM $(date)" >> $LOG
    CUDA_VISIBLE_DEVICES=$GPU python predict_ssh.py --start 20240101 --end 20241231 --batch_size 50 --n_cpu_workers 8 $opt \
        --coord_grid_path $grille --experiment_name $NOM --withheld_sats $RETIRES > $L/log_predict_${NOM}.txt 2>&1 \
        || { echo "ÉCHEC prédiction $NOM $(date)" >> $LOG; continue; }
    echo "=== prédiction finie $NOM $(date)" >> $LOG
    rm -rf predictions/merged_products/$NOM
    libre=$(df --output=avail -BG predictions | tail -1 | tr -dc '0-9')
    if [ "$libre" -lt "$PLACE_MIN_GO" ]; then
        echo "FUSION NON LANCÉE $NOM : ${libre} Go libres, il en faut ${PLACE_MIN_GO} ($(date))" >> $LOG
        continue
    fi
    echo "=== fusion $NOM ($libre Go libres) $(date)" >> $LOG
    python merge_maps.py --start 20240101 --end 20241231 --n_cpu_workers 8 --coord_grid_path $grille \
        --experiment_name $NOM > $L/log_merge_${NOM}.txt 2>&1 || { echo "ÉCHEC fusion $NOM $(date)" >> $LOG; continue; }
    echo "=== fusion finie $NOM : $(ls predictions/merged_products/$NOM | wc -l) cartes $(date)" >> $LOG
done
echo "FINI $(date)" >> $LOG
