"""Apprendre les anomalies AVEC la SST : comme experience_anomalies.py (entrée = nadir − référence au jour 15, cible = KaRIn − référence),
mais avec le modèle NeurOST SSH + SST (poids simvp_ssh_sst epoch46) et la SST MUR des 30 jours en canal 1, comme experience_sst.py.
But : voir si la SST (seule information 2D hors de la trace) permet au réseau de corriger autre chose qu'une tache étirée autour du nadir.
Mêmes exemples (train pavage, val / test patch d'évaluation), même normalisation S, même protocole (lr 3e-5, batch 4, 3 000 pas).
Usage (racine) : python -u my_work/scripts/3_entrainement/experience_anomalies_sst.py [graine] [verif] [l3s]
  l3s : SST L3S ODYSSEA projetée (precalculer_sst_l3s.py) au lieu de MUR -> runs/experience_anomalies_sst_l3s/
Sorties : my_work/runs/experience_anomalies_sst/anomalies_sst_g{graine}.json, poids_anomalies_sst_g{graine}.pt
"""
import json, os, sys, time
A = sys.argv[1:]; VERIF = "verif" in A; L3S = "l3s" in A; GRAINE = int(([a for a in A if a.isdigit()] or [0])[0]); sys.argv = sys.argv[:1]
import numpy as np, torch
from torch.utils.data import DataLoader

R = "/home/nora/projects/NeurOST"
# Réutilise exactement les jeux « anomalies » d'experience_anomalies.py (jusqu'à la ligne qui change STD_SSH) : classe Anomalies, S, tr, va, te.
SRC = open(f"{R}/my_work/scripts/3_entrainement/experience_anomalies.py").read().split("E.STD_SSH = S")[0]
ns = {"__name__": "anomalies_sst"}; exec(compile(SRC, "experience_anomalies.py", "exec"), ns)
E, Anomalies, S = ns["E"], ns["Anomalies"], ns["S"]
OUT = f"{R}/my_work/runs/experience_anomalies_sst" + ("_l3s" if L3S else ""); os.makedirs(OUT, exist_ok=True)
# Option "l3s" : SST L3S ODYSSEA (precalculer_sst_l3s.py, mêmes dates que MUR -> mêmes exemples) au lieu de MUR ; 0 = nuage / pas de donnée.
SSTP = dict(sst_prefix=f"{R}/my_work/donnees/sst_GS_l3s_pavage_f23") if L3S else {}


class AnomaliesSST(Anomalies):
    """Même exemple « anomalies », plus la SST MUR (30 jours, canal 1) telle que la fournit SwotNadirKarinDataset."""

    def __init__(self, base, jeu, nom):
        self.__dict__.update(base.__dict__)                    # rc, re, s, ds (SSH seule) du jeu « anomalies »
        self.sst = E.SwotNadirKarinDataset(jeu=jeu, use_sst=True, sst_jours="tous", **{**(E.F23 if nom == "feuille23" else E.PAV), **SSTP})
        # Sécurité : mêmes exemples, dans le même ordre, que le jeu SSH seule.
        cle = [c for c in ["fichier", "t_debut", "feuille"] if c in self.ds.meta]
        assert len(self.sst) == len(self.ds) and (self.sst.meta[cle].values == self.ds.meta[cle].values).all()

    def __getitem__(self, i):
        x1, y = Anomalies.__getitem__(self, i)                     # (30, 1, 128, 128) : anomalie nadir normalisée au jour 15
        xs, _ = self.sst[i]                                     # (30, 2, 128, 128) : SSH nadir, SST
        x = xs.clone(); x[:, 0] = x1[:, 0]                      # canal 0 = anomalie nadir, canal 1 = SST inchangée
        return x, y


tr, va, te = AnomaliesSST(ns["tr"], "train", "pavage"), AnomaliesSST(ns["va"], "val", "feuille23"), AnomaliesSST(ns["te"], "test", "feuille23")
print(f"S_RES = {100 * S:.2f} cm | {len(tr)} train, {len(va)} val, {len(te)} test | x {tuple(te[0][0].shape)}", flush=True)
E.STD_SSH = S                                                   # RMSE en cm de (référence + anomalie prédite) − KaRIn

dlv, dlt = [DataLoader(d, batch_size=8, num_workers=4) for d in (va, te)]
m0 = E.modele("ssh_sst")
avant = {"val": E.rmse_cm(m0, dlv), "test": E.rmse_cm(m0, dlt)}; del m0
print("NeurOST SSH + SST d'origine sur l'anomalie, avant entraînement :", avant, flush=True)
if VERIF:
    sys.exit()

t0 = time.time()
r, poids = E.entrainer("ssh_sst", tr, dlv, dlt, GRAINE)
n = f"anomalies_sst{'_l3s' if L3S else ''}_g{GRAINE}"
torch.save(poids, f"{OUT}/poids_{n}.pt")
json.dump(dict(graine=GRAINE, s_res_m=S, avant=avant, secondes=time.time() - t0, **r), open(f"{OUT}/{n}.json", "w"), indent=1)
print(f"{n} | meilleure val {r['meilleure_val']:.3f} au pas {r['pas_meilleur']} | test {r['test']:.3f} cm (référence seule 4,39 ; anomalie SSH seule 4,11) FINI", flush=True)
