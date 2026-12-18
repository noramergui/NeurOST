#!/bin/bash
# Retélécharge seulement les jours de SST MUR qui manquent entre 2023-07-11 et 2025-07-13.
# Calcule les plages de jours manquants (jours sans .zarr dans input_data/mur_coarse_zarrs),
# puis lance src/downloaders.py sur chaque plage, l'une après l'autre.
# Usage, depuis la racine du projet :  bash my_work/scripts/archive/telecharger_sst_manquante.sh <n_workers>
set -e
cd /home/nora/projects/NeurOST
N_WORKERS=${1:-8}

# Les plages manquantes, une par ligne : "début fin" au format AAAA-MM-JJ.
PLAGES=$(python3 - <<'EOF'
import os, pandas as pd
jours = pd.DatetimeIndex(sorted(pd.to_datetime(f[:8]) for f in os.listdir("input_data/mur_coarse_zarrs") if f.endswith(".zarr")))
manquants = pd.date_range("2023-07-11", "2025-07-13", freq="D").difference(jours)
if len(manquants):
    debut = prec = manquants[0]
    for d in list(manquants[1:]) + [None]:
        if d is None or (d - prec).days > 1:          # fin d'une plage contiguë
            print(debut.date(), prec.date())
            debut = d
        prec = d
EOF
)

if [ -z "$PLAGES" ]; then echo "aucun jour manquant"; exit 0; fi
echo "$(echo "$PLAGES" | wc -l) plages à télécharger :"
echo "$PLAGES"

echo "$PLAGES" | while read debut fin; do
    echo "$(date '+%d/%m %H:%M') téléchargement $debut -> $fin"
    python src/downloaders.py "$debut" "$fin" "$N_WORKERS" || echo "  échec sur $debut -> $fin (on continue)"
done
echo "$(date '+%d/%m %H:%M') fin des téléchargements"
