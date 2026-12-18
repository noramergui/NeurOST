"""Segments PSD des ANCIENNES cartes NeurOST (runs « swon_1y » : swon + AltiKa + Sentinel-6 LR, SST sur 30 jours),
sur toute l'année 2024, avec exactement la même méthode que analyses_neurost_swot.py (cartes fusionnées, toutes les
fauchées du jour dans la boîte). Sert à comparer les spectres des trois configurations dans figures_analyses.ipynb.
Sortie : my_work/donnees/analyses/psd_ancien_<zone>_2024.npz (swot, ssh, sst)
Lancer depuis la racine du projet :  python my_work/scripts/4_analyses/psd_anciennes_cartes.py
"""
import sys
from multiprocessing import Pool

import numpy as np

sys.path += [*["/home/nora/projects/NeurOST/my_work/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
import analyses_neurost_swot as A

A.MODELES = {"SSH seule": "NeurOST_SSH_{z}_swon_1y", "SSH + SST": "NeurOST_SSH-SST_{z}_swon_1y"}
if __name__ == "__main__":
    for zone in A.ZONES:
        with Pool(16) as pool:
            res = pool.map(A.un_jour, [(zone, j) for j in A.JOURS])
        seg = {k: [] for k in ["SWOT", "SSH seule", "SSH + SST"]}
        for r in res:
            if r is not None:
                for k in seg:
                    seg[k] += r[1][k]
        np.savez(f"{A.OUT}/psd_ancien_{zone}_2024.npz", swot=np.array(seg["SWOT"]), ssh=np.array(seg["SSH seule"]),
                 sst=np.array(seg["SSH + SST"]))
        print(zone, len(seg["SWOT"]), "segments", flush=True)
