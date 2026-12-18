"""Test de construire_dataset_GS_bande.py sur quelques fichiers : même nadir, moins de cible, distances gardées.
Lancer depuis la racine du projet :  python my_work/scripts/1_donnees/test_bande.py"""
import sys
sys.path.append("/home/nora/projects/NeurOST/my_work/scripts")      # pour archive/
import numpy as np, pandas as pd, xarray as xr
from archive import construire_dataset_GS_seuil75 as avant
import construire_dataset_GS_bande as apres
P = pd.read_csv("/home/nora/projects/NeurOST/my_work/donnees/passages_GS_pavage.csv")
for f in P.fichier.iloc[[0, 500, 1500]]:
    a, b = avant.exemples_du_passage(f), apres.exemples_du_passage(f)
    assert [x[0] for x in a] == [x[0] for x in b]
    for (r, ia, ca, na, ka), (_, ib, cb, nb, kb) in zip(a, b):
        print(f[-60:-30], "feuille", r, "| n_nadir", na, nb, "| entrée identique", np.array_equal(ia, ib), "| n_cible", ka, "->", kb, f"({100 * (1 - kb / ka):.0f} % retirés)")
with xr.open_dataset(P.fichier.iat[0]) as d:
    c = np.abs(d.cross_track_distance.values); print("colonnes gardées (km) :", sorted(set(c[(c > apres.DIST_MIN) & (c <= apres.DIST_MAX)].astype(int))))
