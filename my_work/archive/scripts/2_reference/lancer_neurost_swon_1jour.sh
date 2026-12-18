#!/bin/bash
# Reconstructions NeurOST 2024 avec SEULEMENT le nadir SWOT (swon) du jour central, et pour les runs SST
# la SST du jour central seulement. Les 9 autres altimètres présents dans le cache sont retirés
# (al alg c2n h2b j3n s3a s3b s6a-hr s6a-lr ; les anciens runs oubliaient alg et s6a-lr).
# Lancer depuis la racine du projet :  nohup bash my_work/scripts/2_reference/lancer_neurost_swon_1jour.sh > my_work/runs/logs/log_neurost_swon_1jour.txt 2>&1 &
set -e
RETIRES="al alg c2n h2b j3n s3a s3b s6a-hr s6a-lr swonc swon_gulfstream swon_gulfstream_passes"
for zone in GS Azo; do
  if [ $zone = GS ]; then grille=input_data/coord_grids_gulfstream.npy; else grille=input_data/coord_grids_azores.npy; fi
  for mod in SSH SSH-SST; do
    nom=NeurOST_${mod}_${zone}_swon1j_2024
    opt=""; [ $mod = SSH ] && opt="--no_sst"
    echo "=== $nom $(date)"
    CUDA_VISIBLE_DEVICES=1 python predict_swon.py --start 20240101 --end 20241231 --batch_size 50 --n_cpu_workers 8 \
      $opt --coord_grid_path $grille --experiment_name $nom --withheld_sats $RETIRES --demi_fenetre 0 --sst_demi_fenetre 0
    python merge_maps.py --start 20240101 --end 20241231 --n_cpu_workers 8 --coord_grid_path $grille --experiment_name $nom
  done
done
echo FINI $(date)
