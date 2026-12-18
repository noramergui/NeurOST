"""Fauchée KaRIn autour de swon à partir des entrées de la référence : 2 nadirs (swon + Sentinel-6 LR) sur 30 jours + SST 30 jours.
Le réseau ne voit jamais la carte de référence : il reçoit ce que NeurOST reçoit pour la faire (construire_entrees_2sats.py),
et part des poids NeurOST SSH + SST d'origine (epoch46) : avant entraînement, il fait donc (à la fusion des patchs près) la référence.
  canal 0 : SSH des traces swon + S6 LR, 30 jours, normalisée (x − 0,074) / 0,0986 aux cases mesurées, 0 ailleurs ;
  canal 1 : SST MUR 30 jours (SwotNadirKarinDataset, comme toutes les expériences SST).
Cible : SSH KaRIn du passage (jour 15), comme toujours. Mêmes exemples et même protocole qu'experience_sst.py / experience_anomalies.py
(entraînement multi patch = pavage, val/test = patch d'évaluation ; lr 3e-5, batch 4, 3 000 pas, meilleur pas en validation).
Usage (racine) : python -u my_work/scripts/3_entrainement/experience_2sats.py [graine] [verif]
Sorties : my_work/runs/experience_2sats/2sats_g{graine}.json, poids_2sats_g{graine}.pt
"""
import json, os, sys, time
A = sys.argv[1:]
VERIF = "verif" in A
GRAINE = int(([a for a in A if a.isdigit()] or [0])[0])
sys.argv = sys.argv[:1]
R = "/home/nora/projects/NeurOST"
sys.path += [*[f"{R}/my_work/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader, Dataset
import experience_sst as E

OUT = f"{R}/my_work/runs/experience_2sats"
os.makedirs(OUT, exist_ok=True)
MOY, STD = 0.074, 0.0986


class DeuxSats(Dataset):
    """x (30, 2, 128, 128) : canal 0 = SSH 2 nadirs × 30 jours, canal 1 = SST 30 jours ; y : KaRIn habituel."""

    def __init__(self, jeu, nom):
        self.ds = E.SwotNadirKarinDataset(jeu=jeu, use_sst=True, sst_jours="tous", **(E.F23 if nom == "feuille23" else E.PAV))
        complet = pd.read_csv(f"{E.D}/exemples_GS_{nom}.csv").reset_index().rename(columns={"index": "ligne"})
        cle = ["fichier", "t_debut"] + (["feuille"] if "feuille" in complet else [])
        m = self.ds.meta[cle].merge(complet[cle + ["ligne"]], on=cle, how="left")
        assert m.ligne.notna().all() and len(m) == len(self.ds)
        self.lignes = m.ligne.values.astype(int)
        self.X = np.load(f"{E.D}/entrees_2sats_{nom}.npy", mmap_mode="r")
        fait = np.load(f"{E.D}/entrees_2sats_{nom}_faites.npy")
        self.manque = int((~fait[self.lignes]).sum())

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        x, y = self.ds[i]
        s = np.array(self.X[self.lignes[i]])
        s[s != 0] = (s[s != 0] - MOY) / STD
        x = x.clone()
        x[:, 0] = torch.from_numpy(s)
        return x, y


tr, va, te = DeuxSats("train", "pavage"), DeuxSats("val", "feuille23"), DeuxSats("test", "feuille23")
print(f"{len(tr)} train, {len(va)} val, {len(te)} test | entrées manquantes : train {tr.manque}, val {va.manque}, test {te.manque}", flush=True)
dlv, dlt = [DataLoader(d, batch_size=8, num_workers=4) for d in (va, te)]

# Contrôle : NeurOST SSH + SST d'origine sur ces entrées, sans entraînement (≈ référence, 4,39 cm au test).
m0 = E.modele("ssh_sst")
avant = {"val": E.rmse_cm(m0, dlv), "test": E.rmse_cm(m0, dlt)}
del m0
print("NeurOST d'origine, entrées 2 nadirs × 30 j + SST 30 j, avant entraînement :", avant,
      "| référence fusionnée : val 4,51, test 4,39 cm", flush=True)
if VERIF:
    sys.exit()

assert va.manque == te.manque == 0
from torch.utils.data import Subset
fait = np.load(f"{E.D}/entrees_2sats_pavage_faites.npy")[tr.lignes]
tr_ok = Subset(tr, np.flatnonzero(fait))
print(f"entraînement : {len(tr_ok)} exemples avec entrées", flush=True)
t0 = time.time()
r, poids = E.entrainer("ssh_sst", tr_ok, dlv, dlt, GRAINE)
n = f"2sats_g{GRAINE}"
torch.save(poids, f"{OUT}/poids_{n}.pt")
json.dump(dict(graine=GRAINE, avant=avant, secondes=time.time() - t0, **r), open(f"{OUT}/{n}.json", "w"), indent=1)
print(f"{n} | meilleure val {r['meilleure_val']:.3f} au pas {r['pas_meilleur']} | test {r['test']:.3f} cm FINI", flush=True)
