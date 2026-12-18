#!/bin/bash
# Reference NeurOST maps (same settings as run_reference_test.sh) on the TRAINING and VALIDATION periods, needed by the
# anomaly experiment (nadir - reference -> KaRIn - reference).
# For each period: prediction, merging, extraction of the values we need (extract_reference.py, for the training
# patches and the evaluation patch), then the maps of the period are deleted (only the extracted values are kept:
# the maps of all these periods would not fit on the disk).
# Usage, from the root of the repository:
#   nohup setsid bash my_work/scripts/2_reference/run_reference_trainval.sh <gulf_stream|azores> > /dev/null 2>&1 &
# Environment variable PERIODS: only these periods (default: all of them), e.g. PERIODS=20231129:20231219
cd "$(dirname "$0")/../../.."                      # root of the NeurOST repository
REGION=$1
case $REGION in
    gulf_stream) ZONE=GS; GRID=input_data/coord_grids_gulfstream.npy ;;
    azores) ZONE=Azo; GRID=input_data/coord_grids_azores.npy ;;
    *) echo "usage: bash run_reference_trainval.sh <gulf_stream|azores>"; exit 1 ;;
esac
LOGS=my_work/runs/logs; LOG=$LOGS/log_reference_trainval_$REGION.txt
NAME=NeurOST_SSH-SST_${ZONE}_swon_s6lr_trainval
LEFT_OUT="al alg c2n h2b j3n s3a s3b s6a-hr"
PERIODS=${PERIODS:-"20230727:20231107 20231129:20231219 20240313:20240625 20240717:20240806 20241030:20250211 20250305:20250325 20250618:20250628"}
GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1)
echo "=== start $(date) | $PERIODS | GPU $GPU" >> $LOG
for p in $PERIODS; do
    start=${p%:*}; end=${p#*:}
    CUDA_VISIBLE_DEVICES=$GPU python predict_ssh.py --start $start --end $end --batch_size 50 --n_cpu_workers 8 \
        --coord_grid_path $GRID --experiment_name $NAME --withheld_sats $LEFT_OUT > $LOGS/log_predict_${NAME}_${start}.txt 2>&1 \
        || { echo "FAILED prediction $start $(date)" >> $LOG; continue; }
    python merge_maps.py --start $start --end $end --n_cpu_workers 8 --coord_grid_path $GRID --experiment_name $NAME \
        > $LOGS/log_merge_${NAME}_${start}.txt 2>&1 || { echo "FAILED merging $start $(date)" >> $LOG; continue; }
    n=$(ls predictions/merged_products/$NAME | wc -l)
    for patches in train eval; do
        python -W ignore my_work/scripts/2_reference/extract_reference.py $REGION $patches \
            predictions/merged_products/$NAME $start $end >> $LOG 2>&1 || echo "FAILED extraction $patches $start" >> $LOG
    done
    rm -rf predictions/merged_products/$NAME predictions/unmerged_zarrs/${NAME}_unmerged_preds_${start}_${end}.zarr
    echo "=== period $start-$end: $n maps, extracted then deleted $(date) | $(df -h --output=avail /home | tail -1)" >> $LOG
done
echo "done $(date)" >> $LOG
