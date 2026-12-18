"""Apprendre les anomalies aux Açores : copie d'experience_anomalies.py (Gulf Stream) pour la zone des Açores.
Entrée = nadir − référence (jour du passage), cible = KaRIn − référence ; prédiction finale = référence + sortie.
Référence : cartes NeurOST SSH + SST 30 j, swon + Sentinel-6 LR, grille coord_grids_azores
(lancer_reference_trainval_azores.sh / lancer_reference_test.sh -> extraire_reference.py -> donnees/reference_Azo_{pavA,single}.npz).
Exemples : entraînement multi patch = pavage A (4 patchs), validation et test = patch central (Azo_single), comme experience_azores_sst30.py.
Deux modes :
  transfert : modèles d'anomalies appris au Gulf Stream (experience_anomalies.py, graines 0-2), appliqués tels quels, normalisation S du Gulf Stream ;
  <graine>  : réentraînement aux Açores (NeurOST SSH d'origine, S recalculé sur l'entraînement des Açores), protocole d'experience_sst.py.
Usage (racine) : python -u my_work/scripts/3_entrainement/experience_anomalies_azores.py <transfert|graine> [verif]
Sorties : my_work/runs/experience_anomalies_azores/transfert.json ; anomalies_azo_g{graine}.json, poids_anomalies_azo_g{graine}.pt
Note : comme pour experience_anomalies.py, les scripts d'analyse peuvent exécuter ce fichier jusqu'à la ligne qui change STD_SSH.
"""
import json, os, sys, time
A = sys.argv[1:]
VERIF = "verif" in A
TRANSFERT = "transfert" in A
GRAINE = int(([a for a in A if a.isdigit()] or [0])[0])
sys.argv = sys.argv[:1]
sys.path += [*["/home/nora/projects/NeurOST/my_work/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader, Dataset
import experience_sst as E

D = E.D
OUT = f"{E.RACINE}/my_work/runs/experience_anomalies_azores"
os.makedirs(OUT, exist_ok=True)
S_GS = json.load(open(f"{E.RACINE}/my_work/runs/experience_anomalies/anomalies_g0.json"))["s_res_m"]   # normalisation du Gulf Stream


class Anomalies(Dataset):
    """Comme experience_anomalies.Anomalies, pour les jeux des Açores (nom : "Azo_pavA" ou "Azo_single")."""

    def __init__(self, jeu, nom, s=None):
        self.ds = E.SwotNadirKarinDataset(jeu=jeu, npz_path=f"{D}/exemples_{nom}.npz", csv_path=f"{D}/exemples_{nom}.csv",
                                          sst_prefix=f"{D}/sst_{nom}", use_sst=False)      # mêmes exemples que les expériences SST
        complet = pd.read_csv(f"{D}/exemples_{nom}.csv").reset_index().rename(columns={"index": "ligne"})
        cle = ["fichier", "t_debut", "feuille"]
        m = self.ds.meta[cle].merge(complet[cle + ["ligne"]], on=cle, how="left")
        assert m.ligne.notna().all() and len(m) == len(self.ds)
        r = np.load(f"{D}/reference_{nom}.npz")
        self.rc = r["ref_cible"][m.ligne.values]
        self.re = r["ref_entree"][m.ligne.values]
        self.s = s

    def __len__(self):
        return len(self.ds)

    def brut(self, i):
        e = self.ds.entrees[i].astype(np.float64)
        c = self.ds.cibles[i]
        c = c[(c != 0).any(1)].astype(np.float64)
        rn = np.where(e != 0, e - self.re[i], 0.)
        rk = c[:, 2] - self.rc[i, :len(c)]
        return rn, c, rk

    def __getitem__(self, i):
        x, y = self.ds[i]
        rn, c, rk = self.brut(i)
        x = torch.zeros_like(x)
        x[E.J, 0] = torch.from_numpy(np.nan_to_num(rn / self.s, nan=0.).astype(np.float32))
        y = y.clone()
        y[E.J, :len(c), 2] = torch.from_numpy(np.nan_to_num(rk / self.s, nan=0.).astype(np.float32))
        return x, y


tr = Anomalies("train", "Azo_pavA")
toutes = np.concatenate([tr.brut(i)[2] for i in range(len(tr))])
S = S_GS if TRANSFERT else float(np.nanstd(toutes))
tr.s = S
va, te = Anomalies("val", "Azo_single", S), Anomalies("test", "Azo_single", S)
print(f"S utilisé = {100 * S:.2f} cm ({'Gulf Stream' if TRANSFERT else 'Açores'}) | écart type de l'anomalie KaRIn Açores (train) "
      f"{100 * np.nanstd(toutes):.2f} cm | points sans référence (train) {100 * np.isnan(toutes).mean():.1f} % | "
      f"{len(tr)} train, {len(va)} val, {len(te)} test", flush=True)
E.STD_SSH = S

dlv, dlt = [DataLoader(d, batch_size=8, num_workers=4) for d in (va, te)]
zero = lambda dl: 100 * S * np.sqrt(sum(float((y[:, E.J, :, 2] ** 2).sum()) for _, y in dl) / sum(float((y[:, E.J, :, 2] != 0).sum()) for _, y in dl))
ref = {"val": zero(dlv), "test": zero(dlt)}
print("référence seule (anomalie prédite = 0) :", ref, "(attendu au test : 1,65 cm)", flush=True)
if VERIF:
    sys.exit()

if TRANSFERT:
    res = {"s_m": S, "reference_seule": ref, "graines": {}}
    for g in (0, 1, 2):
        m = E.modele("ssh")
        m.load_state_dict(torch.load(f"{E.RACINE}/my_work/runs/experience_anomalies/poids_anomalies_g{g}.pt", map_location="cuda"))
        m.eval()
        res["graines"][g] = {"val": E.rmse_cm(m, dlv), "test": E.rmse_cm(m, dlt)}
        print(f"transfert graine {g} :", res["graines"][g], flush=True)
    json.dump(res, open(f"{OUT}/transfert.json", "w"), indent=1)
    print("transfert FINI", flush=True)
    sys.exit()

m0 = E.modele("ssh")
avant = {"val": E.rmse_cm(m0, dlv), "test": E.rmse_cm(m0, dlt)}
del m0
t0 = time.time()
r, poids = E.entrainer("ssh", tr, dlv, dlt, GRAINE)
n = f"anomalies_azo_g{GRAINE}"
torch.save(poids, f"{OUT}/poids_{n}.pt")
json.dump(dict(graine=GRAINE, s_res_m=S, reference_seule=ref, avant=avant, secondes=time.time() - t0, **r),
          open(f"{OUT}/{n}.json", "w"), indent=1)
print(f"{n} | meilleure val {r['meilleure_val']:.3f} au pas {r['pas_meilleur']} | test {r['test']:.3f} cm (référence seule {ref['test']:.3f}) FINI", flush=True)
