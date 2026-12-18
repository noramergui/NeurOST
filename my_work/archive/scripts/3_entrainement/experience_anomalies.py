"""Apprendre les anomalies : entrée = nadir − référence (jour du passage), cible = KaRIn − référence ; prédiction finale = référence + sortie.
SSH seule (modèle NeurOST SSH, poids d'origine epoch45). Gulf Stream, multi patch (pavage) ; validation et test : patch d'évaluation.
Référence : cartes NeurOST SSH + SST 30 j, swon + Sentinel-6 LR (extraire_reference.py -> donnees/reference_{pavage,feuille23}.npz).
Points sans référence (hors de la grille de la référence) : ignorés (mis à 0 = « pas de donnée », comme NeurOST).
Normalisation : anomalie / S_RES, S_RES = écart type de KaRIn − référence sur l'entraînement ; pas de décalage (l'anomalie est centrée).
Protocole d'experience_sst.py : lr 3e-5, batch 4, dropout actif, BatchNorm figées, 3 000 pas, meilleur pas en validation.
RMSE en cm de (référence + anomalie prédite) − KaRIn ; un modèle qui prédit 0 redonne exactement la référence.
Usage (racine) : python -u my_work/scripts/3_entrainement/experience_anomalies.py [graine] [verif]
Sorties : my_work/runs/experience_anomalies/anomalies_g{graine}.json, poids_*.pt

Note : analyse_anomalies.py et les scripts de figures exécutent ce fichier jusqu'à la ligne qui change STD_SSH (voir plus bas),
pour réutiliser exactement les mêmes jeux de données. Ne pas déplacer cette ligne.
"""
# ============================================================================================================
# 0. Imports et options de la ligne de commande
# ============================================================================================================
import json, os, sys, time

# Arguments : un nombre = la graine (0 par défaut) ; "verif" = s'arrêter avant l'entraînement (contrôles seulement).
A = sys.argv[1:]
VERIF = "verif" in A
GRAINE = int(([a for a in A if a.isdigit()] or [0])[0])
# experience_sst.py lit lui aussi sys.argv quand on l'importe (son 2e argument = jours de SST) :
# on vide la liste pour qu'il garde ses valeurs par défaut.
sys.argv = sys.argv[:1]

sys.path += [*["/home/nora/projects/NeurOST/my_work/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader, Dataset

# On réutilise tout le protocole d'experience_sst.py (E) : chemins des données, chargement des modèles NeurOST,
# boucle d'entraînement (E.entrainer), calcul de la RMSE (E.rmse_cm), jour du passage (E.J = 15).
import experience_sst as E

D = E.D                                                        # dossier my_work/donnees
OUT = f"{E.RACINE}/my_work/runs/experience_anomalies"              # dossier des résultats
os.makedirs(OUT, exist_ok=True)


# ============================================================================================================
# 1. Le jeu de données « anomalies » : chaque exemple habituel (nadir -> KaRIn), mais exprimé par rapport à la référence
# ============================================================================================================
class Anomalies(Dataset):
    """Exemples de SwotNadirKarinDataset (SSH seule, mêmes exemples que les expériences SST), en anomalie par rapport à la référence.

    jeu : "train", "val" ou "test" ; nom : "pavage" (multi patch, entraînement) ou "feuille23" (patch d'évaluation).
    ref : inutilisé (gardé pour la compatibilité des appels) ; s : écart type de normalisation de l'anomalie (en m)."""

    def __init__(self, jeu, nom, ref, s=None):
        # (a) Les exemples habituels. use_sst=False : SSH seule. Les options E.F23 / E.PAV contiennent aussi le chemin de la SST :
        #     le jeu ne garde donc que les exemples dont les 30 jours ont de la SST, exactement comme dans les expériences SST.
        #     On compare ainsi sur les MÊMES passages de test que tous les autres modèles.
        self.ds = E.SwotNadirKarinDataset(jeu=jeu, use_sst=False, **(E.F23 if nom == "feuille23" else E.PAV))

        # (b) Retrouver, pour chaque exemple gardé, sa ligne dans le fichier complet (tous les exemples, tous les jeux),
        #     car reference_<nom>.npz est rangé dans l'ordre de ce fichier complet.
        complet = pd.read_csv(f"{D}/exemples_GS_{nom}.csv").reset_index().rename(columns={"index": "ligne"})
        # Un exemple est identifié par son fichier SWOT, son heure de début et (multi patch) son patch.
        cle = ["fichier", "t_debut"] + (["feuille"] if "feuille" in complet else [])
        m = self.ds.meta[cle].merge(complet[cle + ["ligne"]], on=cle, how="left")
        # Sécurité : chaque exemple gardé doit avoir trouvé sa ligne, une et une seule.
        assert m.ligne.notna().all() and len(m) == len(self.ds)

        # (c) Les valeurs de la référence (extraites par extraire_reference.py), dans l'ordre des exemples gardés :
        #     ref_cible  (N, P)        : la référence à chaque point de la cible KaRIn (NaN si hors de la grille de la référence)
        #     ref_entree (N, 128, 128) : la référence au centre de chaque case de l'image (utilisée aux cases nadir)
        r = np.load(f"{D}/reference_{nom}.npz")
        self.rc = r["ref_cible"][m.ligne.values]
        self.re = r["ref_entree"][m.ligne.values]

        # (d) Échelle de normalisation (fixée plus bas pour l'entraînement, puis transmise à la validation et au test).
        self.s = s

    def __len__(self):
        return len(self.ds)

    def brut(self, i):
        """Exemple i en mètres, non normalisé. Renvoie :
        rn : image (128, 128) de l'anomalie nadir = nadir − référence aux cases nadir, 0 ailleurs (NaN si la référence manque) ;
        c  : cible (P, 3) d'origine : x (m), y (m), SSH KaRIn (m), sans les lignes de remplissage ;
        rk : anomalie KaRIn (P,) = KaRIn − référence, NaN là où la référence manque."""
        # L'image d'entrée : SSH nadir moyennée par case de 7,5 km, 0 = case sans mesure.
        e = self.ds.entrees[i].astype(np.float64)
        # La cible : une ligne par case KaRIn remplie ; les lignes de zéros complètent le tableau, on les enlève.
        c = self.ds.cibles[i]
        c = c[(c != 0).any(1)].astype(np.float64)
        # Entrée du réseau : nadir − référence, seulement là où il y a du nadir.
        rn = np.where(e != 0, e - self.re[i], 0.)
        # Cible du réseau : KaRIn − référence, point par point (même ordre que c).
        rk = c[:, 2] - self.rc[i, :len(c)]
        return rn, c, rk

    def __getitem__(self, i):
        """Exemple i au format attendu par NeurOST et par la boucle d'entraînement :
        x (30, 1, 128, 128) : le anomalie nadir normalisée au jour 15, zéros les autres jours ;
        y (30, n_max, 3)    : au jour 15, (x_pixel, y_pixel, anomalie KaRIn normalisée) ; 0 = point ignoré."""
        # On part de l'exemple habituel : il fournit déjà les coordonnées des points KaRIn en pixels (colonnes 0 et 1 de y).
        x, y = self.ds[i]
        rn, c, rk = self.brut(i)

        # Entrée : anomalie nadir / s. Cases nadir sans référence (NaN) -> 0 = « pas de donnée ».
        img = np.nan_to_num(rn / self.s, nan=0.).astype(np.float32)
        x = torch.zeros_like(x)                 # on efface la SSH d'origine (et tous les jours)…
        x[E.J, 0] = torch.from_numpy(img)       # …et on met l'anomalie nadir au jour du passage, canal 0

        # Cible : la SSH KaRIn (colonne 2) est remplacée par l'anomalie KaRIn / s.
        # Les points sans référence deviennent 0 : la loss de NeurOST ignore les points nuls, ils ne comptent donc pas.
        n = len(c)
        v = np.nan_to_num(rk / self.s, nan=0.).astype(np.float32)
        y = y.clone()
        y[E.J, :n, 2] = torch.from_numpy(v)     # 0 = point ignoré (pas de référence)
        return x, y


# ============================================================================================================
# 2. Construction des trois jeux et choix de la normalisation
# ============================================================================================================
# Entraînement : multi patch (pavage). On calcule d'abord l'écart type de l'anomalie KaRIn sur TOUT l'entraînement.
tr = Anomalies("train", "pavage", None)
toutes = np.concatenate([tr.brut(i)[2] for i in range(len(tr))])     # tous les anomalies KaRIn de l'entraînement (m)
S = float(np.nanstd(toutes))                                          # S_RES : l'échelle de normalisation (≈ 3,9 cm)
tr.s = S

# Validation et test : patch d'évaluation, normalisés avec la MÊME échelle (calculée sur l'entraînement seulement).
va, te = Anomalies("val", "feuille23", None, S), Anomalies("test", "feuille23", None, S)
print(f"S_RES = {100 * S:.2f} cm | moyenne de l'anomalie KaRIn {100 * np.nanmean(toutes):.2f} cm | points sans référence (train) {100 * np.isnan(toutes).mean():.1f} % | "
      f"{len(tr)} train, {len(va)} val, {len(te)} test", flush=True)

# E.rmse_cm (experience_sst.py) calcule la RMSE en unités normalisées puis la multiplie par E.STD_SSH pour l'avoir en cm.
# Ici l'unité normalisée vaut S (et non 0,0986 m) : on remplace donc E.STD_SSH par S.
# Comme cible = KaRIn − référence et prédiction = anomalie prédite, l'erreur (anomalie prédite − anomalie KaRIn) est exactement
# (référence + anomalie prédite) − KaRIn : la RMSE affichée est bien celle de la carte corrigée face à KaRIn.
E.STD_SSH = S

# ============================================================================================================
# 3. Contrôles avant entraînement
# ============================================================================================================
dlv, dlt = [DataLoader(d, batch_size=8, num_workers=4) for d in (va, te)]

# (a) « Référence seule » = un modèle qui prédirait une anomalie nulle : sa RMSE est celle de l'anomalie KaRIn lui-même
#     (racine de la moyenne des carrés, sur les points non ignorés). Elle doit redonner l'erreur de la référence (4,39 cm au test).
zero = lambda dl: 100 * S * np.sqrt(sum(float((y[:, E.J, :, 2] ** 2).sum()) for _, y in dl) / sum(float((y[:, E.J, :, 2] != 0).sum()) for _, y in dl))
ref = {"val": zero(dlv), "test": zero(dlt)}

# (b) NeurOST SSH d'origine, sans entraînement, appliqué à ces entrées : point de départ du fine-tuning.
m0 = E.modele("ssh")
avant = {"val": E.rmse_cm(m0, dlv), "test": E.rmse_cm(m0, dlt)}
del m0
print("référence seule (anomalie prédite = 0) :", ref, "| NeurOST SSH d'origine sur l'anomalie, avant entraînement :", avant, flush=True)

if VERIF:                                   # option "verif" : on s'arrête ici, sans entraîner
    sys.exit()

# ============================================================================================================
# 4. Entraînement (protocole d'experience_sst.py) et sauvegarde
# ============================================================================================================
# E.entrainer : part des poids NeurOST SSH d'origine (modèle "ssh"), lr 3e-5, batch 4, dropout actif, BatchNorm figées,
# 3 000 pas, validation tous les 100 pas ; garde les poids du meilleur pas en validation, puis évalue le test une fois.
# La loss est la MSE de NeurOST aux points KaRIn du jour 15 (points nuls ignorés).
t0 = time.time()
r, poids = E.entrainer("ssh", tr, dlv, dlt, GRAINE)

n = f"anomalies_g{GRAINE}"
torch.save(poids, f"{OUT}/poids_{n}.pt")                               # poids du meilleur pas
json.dump(dict(graine=GRAINE, s_res_m=S, reference_seule=ref, avant=avant, secondes=time.time() - t0, **r),
          open(f"{OUT}/{n}.json", "w"), indent=1)                        # loss, validation, meilleur pas, test, contrôles
print(f"{n} | meilleure val {r['meilleure_val']:.3f} au pas {r['pas_meilleur']} | test {r['test']:.3f} cm (référence seule {ref['test']:.3f}) FINI", flush=True)
