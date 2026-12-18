#!/bin/bash
# Reference NeurOST maps on the TEST periods only (231-day pattern from 26/07/2023):
#   10/01 -> 20/02/2024, 28/08 -> 08/10/2024, 16/04 -> 27/05/2025  (inputs read 15 days before and after)
# Reference = NeurOST SSH + SST model, 2 satellites: SWOT nadir (swon) + delayed-time Sentinel-6 (s6a-lr), 30 days of SSH
# and 30 days of MUR SST. All the other altimeters are left out, s6a-hr included.
# Gulf Stream then Azores; for each one, prediction then merging, period by period.
# Outputs: predictions/merged_products/NeurOST_SSH-SST_{GS,Azo}_swon_s6lr_test/ (one map per test day)
# Run from the root of the repository:
#   nohup setsid bash my_work/scripts/2_reference/run_reference_test.sh > /dev/null 2>&1 &
cd "$(dirname "$0")/../../.."                      # root of the NeurOST repository
LOGS=my_work/runs/logs
LOG=$LOGS/log_reference_test.txt
MIN_FREE_GB=100                                    # merging writes a lot: skip it if the disk is nearly full
LEFT_OUT="al alg c2n h2b j3n s3a s3b s6a-hr"
PERIODS="20240110:20240220 20240828:20241008 20250416:20250527"
GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1)
echo "=== start $(date) | GPU $GPU" > $LOG
for zone in GS Azo; do
    if [ $zone = GS ]; then grid=input_data/coord_grids_gulfstream.npy; else grid=input_data/coord_grids_azores.npy; fi
    NAME=NeurOST_SSH-SST_${zone}_swon_s6lr_test
    for p in $PERIODS; do
        start=${p%:*}; end=${p#*:}
        echo "=== prediction $NAME $start-$end $(date)" >> $LOG
        CUDA_VISIBLE_DEVICES=$GPU python predict_ssh.py --start $start --end $end --batch_size 50 --n_cpu_workers 8 \
            --coord_grid_path $grid --experiment_name $NAME --withheld_sats $LEFT_OUT > $LOGS/log_predict_${NAME}_${start}.txt 2>&1 \
            || { echo "FAILED prediction $NAME $start $(date)" >> $LOG; continue; }
        free=$(df --output=avail -BG predictions | tail -1 | tr -dc '0-9')
        if [ "$free" -lt "$MIN_FREE_GB" ]; then
            echo "MERGING SKIPPED $NAME $start: only ${free} GB free ($(date))" >> $LOG; continue
        fi
        python merge_maps.py --start $start --end $end --n_cpu_workers 8 --coord_grid_path $grid \
            --experiment_name $NAME > $LOGS/log_merge_${NAME}_${start}.txt 2>&1 \
            || { echo "FAILED merging $NAME $start $(date)" >> $LOG; continue; }
        echo "=== merged $NAME $start: $(ls predictions/merged_products/$NAME | wc -l) maps in total $(date)" >> $LOG
    done
done
echo "done $(date)" >> $LOG
