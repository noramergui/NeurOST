#!/bin/bash
# NeurOST SSH SEULE (--no_sst, 30 jours de SSH), 2024, en ne gardant que swon et Sentinel-6 HR (s6a-hr) :
# Gulf Stream puis Açores, chacun suivi de sa fusion (seulement s'il reste au moins 150 Go sur le disque).
# Pendant SSH seule des runs NeurOST_SSH-SST_{GS,Azo}_swon_s6_2024.
# Lancer depuis la racine du projet :  nohup bash my_work/scripts/2_reference/lancer_predict_swon_s6_ssh_seule.sh &
cd /home/nora/projects/NeurOST
L=my_work/runs/logs
PLACE_MIN_GO=150
for zone in GS Azo; do
    if [ $zone = GS ]; then grille=input_data/coord_grids_gulfstream.npy; else grille=input_data/coord_grids_azores.npy; fi
    NOM=NeurOST_SSH_${zone}_swon_s6_2024
    echo "=== prédiction $NOM $(date)" > $L/log_predict_${NOM}.txt
    CUDA_VISIBLE_DEVICES=1 python predict_ssh.py --start 20240101 --end 20241231 --batch_size 50 --n_cpu_workers 8 --no_sst \
        --coord_grid_path $grille --experiment_name $NOM \
        --withheld_sats al alg c2n h2b j3n s3a s3b s6a-lr >> $L/log_predict_${NOM}.txt 2>&1 || { echo "ÉCHEC prédiction" >> $L/log_predict_${NOM}.txt; continue; }
    echo "=== prédiction finie $(date)" >> $L/log_predict_${NOM}.txt
    libre=$(df --output=avail -BG predictions | tail -1 | tr -dc '0-9')
    if [ "$libre" -lt "$PLACE_MIN_GO" ]; then
        echo "FUSION NON LANCÉE : ${libre} Go libres, il en faut au moins ${PLACE_MIN_GO} ($(date))" > $L/log_merge_${NOM}.txt
        continue
    fi
    echo "=== fusion ($libre Go libres) $(date)" > $L/log_merge_${NOM}.txt
    python merge_maps.py --start 20240101 --end 20241231 --n_cpu_workers 8 --coord_grid_path $grille \
        --experiment_name $NOM >> $L/log_merge_${NOM}.txt 2>&1
    echo "FINI $(date)" >> $L/log_merge_${NOM}.txt
done
echo "TOUT FINI $(date)" > $L/log_swon_s6_ssh_seule_fin.txt
