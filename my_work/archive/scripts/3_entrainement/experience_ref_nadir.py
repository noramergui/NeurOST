"""Pseudo-fauchée à partir de la carte de référence + la trace nadir : entrée = (nadir, carte de référence), cible = KaRIn directement.
Variante « directe » d'experience_anomalies.py (là : entrée nadir − référence, cible KaRIn − référence) : ici rien n'est soustrait,
le réseau reçoit les deux et doit sortir la SSH KaRIn elle-même.

Modèle : NeurOST SSH + SST (deux canaux d'entrée, poids d'origine epoch46). Le canal SST est utilisé pour la carte de référence :
  canal 0 : SSH nadir au jour 15 (comme toutes nos expériences), 0 ailleurs ;
  canal 1 : carte de référence du jour du passage (cases 128 x 128, extraire_reference.py), répétée sur les 30 jours.
            Normalisée comme la SSH : (réf − 0,074) / 0,0986 ; cases sans référence -> 0.
La SST n'est donc plus donnée directement ; elle est déjà dans la référence (NeurOST SSH + SST 30 j, swon + S6 LR).
Cible : SSH KaRIn au jour 15, normalisée comme d'habitude ; la RMSE est directement celle de la sortie face à KaRIn (en cm).
Mêmes exemples, mêmes passages de test et même protocole qu'experience_anomalies.py (pavage pour l'entraînement, patch d'évaluation
pour val/test ; lr 3e-5, batch 4, 3 000 pas, meilleur pas en validation).
Usage (racine) : python -u my_work/scripts/3_entrainement/experience_ref_nadir.py [graine] [verif]
Sorties : my_work/runs/experience_ref_nadir/ref_nadir_g{graine}.json, poids_ref_nadir_g{graine}.pt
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

# Mêmes jeux qu'experience_anomalies.py : on exécute ce fichier jusqu'à la ligne qui change STD_SSH (exclue),
# ce qui donne tr, va, te (objets Anomalies : .ds = exemples habituels, .re = référence aux cases, .rc = référence aux points KaRIn).
SRC = open(f"{R}/my_work/scripts/3_entrainement/experience_anomalies.py").read().split("E.STD_SSH = S")[0]
ns = {"__name__": "ref_nadir"}
exec(compile(SRC, "experience_anomalies.py", "exec"), ns)
E, tr0, va0, te0 = ns["E"], ns["tr"], ns["va"], ns["te"]
assert E.STD_SSH == 0.0986                    # RMSE en cm de la SSH (pas de l'anomalie)

OUT = f"{R}/my_work/runs/experience_ref_nadir"
os.makedirs(OUT, exist_ok=True)
MOY, STD = 0.074, 0.0986


class RefNadir(Dataset):
    """x (30, 2, 128, 128) : canal 0 = nadir (jour 15), canal 1 = référence (30 jours) ; y : KaRIn habituel (inchangé)."""

    def __init__(self, anomalie, nom):
        self.ds = anomalie.ds
        # Carte de référence complète (extraire_reference.py, ref_carte), rangée comme le fichier complet des exemples :
        # on retrouve la ligne de chaque exemple gardé exactement comme dans la classe Anomalies.
        complet = pd.read_csv(f"{E.D}/exemples_GS_{nom}.csv").reset_index().rename(columns={"index": "ligne"})
        cle = ["fichier", "t_debut"] + (["feuille"] if "feuille" in complet else [])
        m = self.ds.meta[cle].merge(complet[cle + ["ligne"]], on=cle, how="left")
        assert m.ligne.notna().all() and len(m) == len(self.ds)
        z = np.load(f"{E.D}/reference_{nom}.npz")
        self.re = z["ref_carte"][m.ligne.values] if "ref_carte" in z else np.full((len(m), 128, 128), np.nan, np.float32)
        self.manque = int((~np.isfinite(self.re).any((1, 2))).sum())   # exemples sans carte extraite

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        x1, y = self.ds[i]                                        # x1 (30, 1, 128, 128) : nadir normalisé au jour 15
        ref = np.nan_to_num((self.re[i] - MOY) / STD, nan=0.).astype(np.float32)
        x = torch.zeros((x1.shape[0], 2) + x1.shape[2:], dtype=x1.dtype)
        x[:, 0] = x1[:, 0]
        x[:, 1] = torch.from_numpy(ref)[None]                     # la même carte sur les 30 jours
        return x, y


tr, va, te = RefNadir(tr0, "pavage"), RefNadir(va0, "feuille23"), RefNadir(te0, "feuille23")
dlv, dlt = [DataLoader(d, batch_size=8, num_workers=4) for d in (va, te)]
print(f"{len(tr)} train, {len(va)} val, {len(te)} test | exemples sans carte de référence : train {tr.manque}, val {va.manque}, "
      f"test {te.manque} | cases sans référence (exemples avec carte, test) {100 * np.isnan(te.re[np.isfinite(te.re).any((1, 2))]).mean():.2f} %", flush=True)


# --- Contrôles avant entraînement ---
# (a) Référence seule, lue aux points KaRIn (ref_cible) : doit redonner 4,39 cm au test.
def ref_seule(r):
    se = n = 0
    for i in range(len(r)):
        _, c, rk = r.brut(i)
        ok = np.isfinite(rk); se += float((rk[ok] ** 2).sum()); n += int(ok.sum())
    return 100 * np.sqrt(se / n)
ref = {"val": ref_seule(va0), "test": ref_seule(te0)}
# (b) Référence lue aux cases 128 x 128 puis interpolée aux points KaRIn comme une sortie du réseau :
#     ce qu'obtiendrait un réseau qui recopierait parfaitement son canal 1 (perte due à la grille de 7,5 km).
class Copie(torch.nn.Module):
    def forward(self, x): return x[:, :, 1:2]
copie = {"val": E.rmse_cm(Copie(), dlv), "test": E.rmse_cm(Copie(), dlt)}
# (c) NeurOST SSH + SST d'origine avec ces entrées (la référence à la place de la SST) : point de départ.
m0 = E.modele("ssh_sst")
avant = {"val": E.rmse_cm(m0, dlv), "test": E.rmse_cm(m0, dlt)}
del m0
print("référence seule :", ref, "| référence recopiée via la grille 128 :", copie, "| NeurOST d'origine avant entraînement :", avant, flush=True)

if VERIF:
    sys.exit()
# Val et test : tout doit être là. Entraînement : 8 exemples (26/07/2023 et 29/06/2025, bords de la période de SST) n'ont
# jamais eu de référence ; ils ne comptaient pas non plus dans experience_anomalies.py (toutes leurs cibles ignorées) : on les retire.
assert va.manque == te.manque == 0, "cartes de référence manquantes : relancer lancer_reference_trainval.sh"
from torch.utils.data import Subset
tr = Subset(tr, np.flatnonzero(np.isfinite(tr.re).any((1, 2))))
print(f"entraînement : {len(tr)} exemples avec carte de référence", flush=True)

# --- Entraînement (protocole d'experience_sst.py) ---
t0 = time.time()
r, poids = E.entrainer("ssh_sst", tr, dlv, dlt, GRAINE)
n = f"ref_nadir_g{GRAINE}"
torch.save(poids, f"{OUT}/poids_{n}.pt")
json.dump(dict(graine=GRAINE, reference_seule=ref, reference_copiee=copie, avant=avant, secondes=time.time() - t0, **r),
          open(f"{OUT}/{n}.json", "w"), indent=1)
print(f"{n} | meilleure val {r['meilleure_val']:.3f} au pas {r['pas_meilleur']} | test {r['test']:.3f} cm "
      f"(référence seule {ref['test']:.3f}) FINI", flush=True)
