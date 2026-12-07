#!/bin/bash
# Enchaîne tout le travail SST une fois le téléchargement MUR terminé :
#   1. attend la fin de tous les src/downloaders.py ;
#   2. vérifie que la SST couvre 2023-07-11 -> 2025-07-13 sans jour manquant (sinon s'arrête) ;
#   3. recalcule la SST sur les 44 feuilles ;
#   4. lance les trois entraînements SSH + SST (tous, j15, passe), l'un après l'autre.
# Lancer depuis la racine du projet :  bash my_work/scripts/archive/lancer_sst_apres_telechargement.sh
set -e                                   # on s'arrête à la première erreur
cd /home/nora/projects/NeurOST
export PYTHONWARNINGS=ignore

# 1. Attente : tant qu'un téléchargement tourne, on vérifie toutes les minutes.
while pgrep -f "src/downloaders.py" > /dev/null; do sleep 60; done
echo "$(date '+%d/%m %H:%M') téléchargements terminés"

# 2. Vérification de la couverture : un .zarr par jour, sans trou, sur toute la période nécessaire.
python3 - <<'EOF'
import os, sys, pandas as pd
jours = sorted(pd.to_datetime(f[:8]) for f in os.listdir("input_data/mur_coarse_zarrs") if f.endswith(".zarr"))
attendus = pd.date_range("2023-07-11", "2025-07-13", freq="D")
manquants = attendus.difference(pd.DatetimeIndex(jours))
print(f"SST : {len(jours)} jours, du {jours[0].date()} au {jours[-1].date()}")
if len(manquants):
    print(f"ARRÊT : {len(manquants)} jours manquants, par exemple {[str(d.date()) for d in manquants[:10]]}")
    sys.exit(1)
print("couverture complète")
EOF

# 3. SST sur les 44 feuilles.
python3 -u my_work/scripts/archive/precalculer_sst_feuilles.py > my_work/runs/archive/logs_divers/log_sst_feuilles.txt 2>&1
echo "$(date '+%d/%m %H:%M') SST précalculée"

# 4. Les trois entraînements.
for mode in tous j15 passe; do
    python3 -u my_work/scripts/archive/entrainer_sst.py "$mode" > "my_work/runs/archive/logs_divers/log_entrainement_sst_${mode}.txt" 2>&1
    echo "$(date '+%d/%m %H:%M') entraînement SST ${mode} terminé"
done
echo "TOUT EST FINI"
