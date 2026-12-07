"""ÉTAPE 2 du jeu B : liste les passages SWOT qui traversent l'emprise d'un ensemble de feuilles.

Par défaut : les 8 feuilles du pavage (donnees/coord_grids_GS_pavage.npy, fait par creer_pavage_GS.py).
Même logique que le notebook 01, mais la boîte est l'emprise de toutes les feuilles (+ 0,1°) et les
18 959 fichiers SWOT sont lus en parallèle (une vingtaine de minutes).
Sortie : donnees/passages_GS_pavage.csv (mêmes colonnes que passages_GS.csv du notebook 01).
Lancer depuis my_work/scripts :  nohup python lister_passages_feuilles.py > ../runs/logs/log_passages_pavage.txt &
Autres feuilles :  python lister_passages_feuilles.py <grilles.npy> <sortie.csv>
"""
import sys
import glob                              # lister des fichiers avec un motif (*)
import re                                # expressions régulières : lire cycle et passe dans le nom du fichier
from multiprocessing import Pool         # lancer une fonction sur plusieurs cœurs en même temps

import numpy as np
import pandas as pd
import xarray as xr                      # ouvrir les fichiers NetCDF de SWOT

swot_dir = "/data1/data/obs/level3/SWOT/V-3"
# Les 44 feuilles : tableau (44, 128, 128, 2), dernier axe = (lon, lat) de chaque case.
# 1er argument (facultatif) : un autre fichier de feuilles ; 2e : le .csv de sortie.
GRILLES = sys.argv[1] if len(sys.argv) > 1 else "/home/nora/projects/NeurOST/my_work/donnees/coord_grids_GS_pavage.npy"
coord_grids = np.load(GRILLES)
# Le rectangle lon/lat qui contient toutes les feuilles, avec 0,1° de marge (comme boite_feuille).
boite = (coord_grids[..., 0].min() - 0.1, coord_grids[..., 0].max() + 0.1,
         coord_grids[..., 1].min() - 0.1, coord_grids[..., 1].max() + 0.1)
fichier_sortie = sys.argv[2] if len(sys.argv) > 2 else "/home/nora/projects/NeurOST/my_work/donnees/passages_GS_pavage.csv"


def infos_passage(fichier):
    """Dict décrivant le passage dans la boîte, None s'il ne la traverse pas, ou {'erreur': ...}."""
    lon_min, lon_max, lat_min, lat_max = boite
    try:
        # Le nom contient "_010_451_20240210T..." : on lit le cycle (010) et la passe (451).
        m = re.search(r"_(\d{3})_(\d{3})_\d{8}T", fichier)
        cycle, passe = int(m.group(1)), int(m.group(2))

        ds = xr.open_dataset(fichier)
        # Longitudes de 0..360 ramenées à -180..180, comme nos feuilles.
        lon = (ds["longitude"].values + 180) % 360 - 180
        lat = ds["latitude"].values
        # tri rapide : si aucun point dans la boîte, on s'arrête avant de lire la SSH
        if not ((lon > lon_min) & (lon < lon_max) & (lat > lat_min) & (lat < lat_max)).any():
            ds.close()
            return None

        # SSH corrigée, exactement comme dans les notebooks : anomalie non filtrée moins la correction KaRIn.
        ssh = (ds["ssha_unfiltered"].values
               - ds["LongWavelenghtError_cnst_swot_karin"].values
               - ds["LongWavelenghtError_lin_swot_karin"].values)
        temps = ds["time"].values                  # un temps par ligne de la grille
        # Masque 2D : dans la boîte ET SSH valide.
        dans_boite = ((lon > lon_min) & (lon < lon_max) &
                      (lat > lat_min) & (lat < lat_max) & np.isfinite(ssh))
        # Masque 2D des cases nadir : True aux positions (i_num_line, i_num_pixel).
        est_nadir = np.zeros(ssh.shape, dtype=bool)
        est_nadir[ds["i_num_line"].values, ds["i_num_pixel"].values] = True
        ds.close()
    except Exception as e:
        # Fichier illisible ou sans i_num_line : on ne plante pas, on renvoie l'erreur pour la noter.
        return {"erreur": f"{fichier} {e}"}

    karin_ok = dans_boite & ~est_nadir             # KaRIn = tout ce qui n'est pas nadir
    nadir_ok = dans_boite & est_nadir
    # Pas de KaRIn dans la boîte : passage inutile pour nous.
    if karin_ok.sum() == 0:
        return None
    # Lignes (donc instants) où il y a au moins un point KaRIn : pour dater le passage dans la boîte.
    lignes_ok = karin_ok.any(axis=1)
    return {"fichier": fichier, "cycle": cycle, "passe": passe,
            "t_debut": temps[lignes_ok].min(), "t_fin": temps[lignes_ok].max(),
            "n_nadir": int(nadir_ok.sum()), "n_karin": int(karin_ok.sum())}


# Ce bloc ne s'exécute que si on lance le script directement (pas quand on l'importe) ;
# c'est aussi obligatoire avec multiprocessing, sinon chaque processus relancerait tout.
if __name__ == "__main__":
    # Tous les fichiers SWOT L3, triés par nom (donc par cycle et passe).
    fichiers = sorted(glob.glob(f"{swot_dir}/SWOT_L3_LR_SSH_Expert_*.nc"))
    print(len(fichiers), "fichiers ; boîte :", tuple(round(float(b), 2) for b in boite), flush=True)

    liste, n_err = [], 0
    # 16 processus lisent des fichiers en même temps. imap rend les résultats dans l'ordre des fichiers ;
    # chunksize=20 : chaque processus reçoit 20 fichiers à la fois (moins d'échanges entre processus).
    with Pool(16) as pool:
        for i, infos in enumerate(pool.imap(infos_passage, fichiers, chunksize=20)):
            if infos is None:
                pass                                       # le passage ne traverse pas la zone
            elif "erreur" in infos:
                n_err += 1
                print("ERREUR", infos["erreur"][:200], flush=True)
            else:
                liste.append(infos)
            # Un message de progression tous les 1 000 fichiers (flush=True : écrit tout de suite dans le log).
            if i % 1000 == 0:
                print(i, "/", len(fichiers), "->", len(liste), "passages", flush=True)

    # Tableau final, trié par date de passage.
    passages = pd.DataFrame(liste).sort_values("t_debut").reset_index(drop=True)
    passages.to_csv(fichier_sortie, index=False)
    print("FINI :", len(passages), "passages,", n_err, "erreurs ->", fichier_sortie, flush=True)
