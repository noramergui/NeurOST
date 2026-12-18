#!/bin/bash
# NeurOST SSH + SST (30 jours de SSH et de SST) sur les Açores, 2024, en ne gardant que swon et Sentinel-6 (s6a-hr).
# Puis fusion des patchs, SEULEMENT s'il reste assez de place sur le disque (une fusion annuelle ≈ 118 Go).
# Lancer depuis la racine du projet :  nohup bash my_work/scripts/2_reference/lancer_predict_swon_s6_azo.sh &
cd /home/nora/projects/NeurOST
NOM=NeurOST_SSH-SST_Azo_swon_s6_2024
L=my_work/runs/logs
PLACE_MIN_GO=150
echo "=== prédiction $(date)" > $L/log_predict_swon_s6_Azo.txt
CUDA_VISIBLE_DEVICES=1 python predict_ssh.py --start 20240101 --end 20241231 --batch_size 50 --n_cpu_workers 8 \
    --coord_grid_path input_data/coord_grids_azores.npy --experiment_name $NOM \
    --withheld_sats al alg c2n h2b j3n s3a s3b s6a-lr >> $L/log_predict_swon_s6_Azo.txt 2>&1 || { echo "ÉCHEC prédiction" >> $L/log_predict_swon_s6_Azo.txt; exit 1; }
echo "=== prédiction finie $(date)" >> $L/log_predict_swon_s6_Azo.txt
libre=$(df --output=avail -BG predictions | tail -1 | tr -dc '0-9')
if [ "$libre" -lt "$PLACE_MIN_GO" ]; then
    echo "FUSION NON LANCÉE : ${libre} Go libres sur le disque, il en faut au moins ${PLACE_MIN_GO} ($(date))" | tee $L/log_merge_swon_s6_Azo.txt
    exit 0
fi
echo "=== fusion ($libre Go libres) $(date)" > $L/log_merge_swon_s6_Azo.txt
python merge_maps.py --start 20240101 --end 20241231 --n_cpu_workers 8 --coord_grid_path input_data/coord_grids_azores.npy \
    --experiment_name $NOM >> $L/log_merge_swon_s6_Azo.txt 2>&1
echo "FINI $(date)" >> $L/log_merge_swon_s6_Azo.txt
