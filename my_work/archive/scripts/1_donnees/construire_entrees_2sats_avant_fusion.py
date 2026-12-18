"""Entrées « 2 nadirs × 30 jours » pour nos exemples : la SSH le long des traces swon + Sentinel-6 LR sur la fenêtre de 30 jours
centrée sur le jour du passage, mise en grille 128 x 128 sur le patch de l'exemple, exactement comme NeurOST pour la référence
(predict_ssh.py : NeurOST_dataset -> get_ssh_h5, mêmes satellites retirés que lancer_reference_*.sh, mêmes caches sla_cache).
Rien n'est normalisé ici (m ; 0 = case sans mesure). La SST 30 j existe déjà (sst_GS_pavage_f23, SwotNadirKarinDataset).
Exemples : ceux d'entraînement (pavage) et de validation/test (patch d'évaluation) des expériences SST / anomalies.
Sortie : my_work/donnees/entrees_2sats_{pavage,feuille23}.npy, mémoire (N_complet, 30, 128, 128) float32, rangée comme
         exemples_GS_<jeu>.csv (lignes non calculées = 0) + entrees_2sats_<jeu>_faites.npy (booléen par ligne).
Usage (racine) : python -u my_work/scripts/1_donnees/construire_entrees_2sats.py
"""
import datetime, os, sys, time
R = "/home/nora/projects/NeurOST"; os.chdir(R); sys.path += [R, f"{R}/src", *[f"{R}/my_work/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
import numpy as np, pandas as pd, h5py
sys.argv = sys.argv[:1]
import experience_sst as E
from src.dataloaders import NeurOST_dataset
from src.interp_utils import get_ssh_h5

D = E.D
RETIRES = ["al", "alg", "c2n", "h2b", "j3n", "s3a", "s3b", "s6a-hr"]          # comme lancer_reference_trainval.sh / _test.sh
PERIODES = ["20230727:20231107", "20231129:20231219", "20240313:20240625", "20240717:20240806", "20241030:20250211",
            "20250305:20250325", "20250618:20250628",                                          # entraînement / validation
            "20240110:20240220", "20240828:20241008", "20250416:20250527"]                      # test
GRILLES = {"pavage": np.load(f"{D}/coord_grids_GS_pavage.npy"),
           "feuille23": np.load(f"{R}/input_data/coord_grids_gulfstream.npy")[23:24]}
JEUX = {"pavage": ["train"], "feuille23": ["val", "test"]}
jour = lambda s: datetime.date(int(s[:4]), int(s[4:6]), int(s[6:]))

for nom, jeux in JEUX.items():
    complet = pd.read_csv(f"{D}/exemples_GS_{nom}.csv")
    G = GRILLES[nom]
    # les exemples utilisés (mêmes filtres que les expériences : SST disponible sur les 30 jours)
    lignes = []
    for j in jeux:
        ds = E.SwotNadirKarinDataset(jeu=j, use_sst=False, **(E.F23 if nom == "feuille23" else E.PAV))
        c = complet.reset_index().rename(columns={"index": "ligne"})
        cle = ["fichier", "t_debut"] + (["feuille"] if "feuille" in c else [])
        lignes += list(ds.meta[cle].merge(c[cle + ["ligne"]], on=cle, how="left").ligne.astype(int))
    lignes = np.array(sorted(set(lignes)))
    dates = pd.to_datetime(complet.t_debut, format="mixed").dt.date
    feuille = complet.feuille.values if "feuille" in complet else np.zeros(len(complet), int)

    sortie = f"{D}/entrees_2sats_{nom}.npy"
    X = np.lib.format.open_memmap(sortie, mode="w+", dtype=np.float32, shape=(len(complet), 30, 128, 128))
    fait = np.zeros(len(complet), bool)
    t0 = time.time()
    for p in PERIODES:
        debut, fin = jour(p[:8]), jour(p[9:])
        ici = [l for l in lignes if debut <= dates[l] <= fin]
        if not ici: continue
        nd = NeurOST_dataset(sst_zarr="input_data/mur_coarse_zarrs", start_date=debut, end_date=fin, N_t=30, mean_ssh=E.MOY if hasattr(E, "MOY") else 0.074,
                             std_ssh=0.0986, mean_sst=293.307, std_sst=8.726, coord_grids=G, leave_out_altimeters=True, withhold_sat=RETIRES)
        h5 = h5py.File(nd.sla_hdf5_path, "r")
        for l in ici:
            t = (dates[l] - debut).days + 30 // 2                       # indice du jour dans NeurOST_dataset (t_idxs commence à N_t//2)
            ssh, _ = get_ssh_h5(r=int(feuille[l]), t=t + nd.sla_t_offset, coord_grid=G, transformer_ll2xyz=nd.transformer_ll2xyz,
                                time_bins=nd.time_bins, lon_bins=nd.lon_bins, lat_bins=nd.lat_bins, n_t=30, n=128,
                                leave_out_altimeters=True, withhold_sat=RETIRES, filtered=False, h5f=h5)
            X[l] = ssh; fait[l] = True
        h5.close()
        print(f"{nom} {p} : {len(ici)} exemples ({time.time() - t0:.0f} s)", flush=True)
    X.flush(); np.save(f"{D}/entrees_2sats_{nom}_faites.npy", fait)
    manque = np.setdiff1d(lignes, np.flatnonzero(fait))
    print(f"{nom} : {fait.sum()} / {len(lignes)} exemples calculés ; manquants {len(manque)}"
          + (f" (dates {sorted(set(str(dates[l]) for l in manque))[:10]})" if len(manque) else ""), flush=True)
