"""Ce que les deux expériences ont en commun : régions, jeux de données, modèles NeurOST, RMSE et boucle d'entraînement.

Ne se lance pas : importé par experience_1_nadir.py, experience_2_nadirs.py et les scripts d'analyse.

Pour ajouter une région : fabriquer ses données (scripts/1_donnees/), puis ajouter une entrée à REGIONS.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

# Racine du dépôt NeurOST : le premier dossier parent qui contient src/interp_utils.py.
RACINE = next(p for p in Path(__file__).resolve().parents if (p / "src" / "interp_utils.py").exists())
sys.path += [str(RACINE), str(RACINE / "src"), str(RACINE / "my_work" / "scripts" / "1_donnees")]
from dataset_swot import SwotNadirKarinDataset
from src.pytorch_losses import interpolate_values, torch_tracked_mse_interp
from src.simvp_model import SimVP_Model_no_skip, SimVP_Model_no_skip_sst

DONNEES = RACINE / "my_work" / "donnees"
RUNS = RACINE / "my_work" / "runs"

# Pour chaque région, deux jeux de patchs :
#   « aleatoire » : les patchs d'entraînement, aux centres tirés au hasard dans la zone (1_donnees/tirer_patchs.py) ;
#   « single »    : le patch d'évaluation (validation, test ; entraînement possible, pour comparer).
#   exemples  : donnees/exemples_<exemples>.npz et .csv (construire_dataset.py)
#   sst       : donnees/sst_<sst>_feuilles.npy et _dates.npy ; sst_l3s : idem avec la SST L3S
#   patch_sst : indice du patch dans le fichier SST (None = colonne « feuille » du .csv)
#   nom       : donnees/reference_<nom>.npz et donnees/entrees_2sats_<nom>.npy
REGIONS = {
    "gulf_stream": {
        "aleatoire": dict(exemples="GS_aleatoire", sst="GS_aleatoire", patch_sst=None, nom="GS_aleatoire"),
        "single": dict(exemples="GS_feuille23", sst="GS_feuille23", sst_l3s="GS_l3s_feuille23", patch_sst=0, nom="feuille23"),
    },
    "acores": {
        "aleatoire": dict(exemples="Azo_aleatoire", sst="Azo_aleatoire", patch_sst=None, nom="Azo_aleatoire"),
        "single": dict(exemples="Azo_single", sst="Azo_single", patch_sst=None, nom="Azo_single"),
    },
}

# Poids NeurOST d'origine, point de départ de tous les entraînements.
POIDS = {"ssh": RACINE / "input_data/model_weights/simvp_ssh_ns1000000_global_weights_epoch45",
         "ssh_sst": RACINE / "input_data/model_weights/simvp_ssh_sst_ns1000000global_weights_epoch46"}

# Protocole, le même partout.
N_PAS, VAL_TOUS_LES, LR, BATCH = 3000, 100, 3e-5, 4
J = 15                                             # jour du passage dans la fenêtre de 30 jours
MOY_SSH, STD_SSH = 0.074, 0.0986                   # normalisation de NeurOST (m)
device = "cuda"


# ---------- jeux de données ----------
def exemples(region, patchs, jeu, sst=None):
    """Paires nadir -> KaRIn. patchs : "aleatoire" ou "single" ; jeu : "train", "val" ou "test" ; sst : None, "mur" ou "l3s".
    Avec ou sans SST, on prend les mêmes exemples : ceux dont les 30 jours ont de la SST."""
    r = REGIONS[region][patchs]
    if sst == "l3s" and "sst_l3s" not in r:
        raise ValueError(f"pas de SST L3S pour la région {region}")
    base = DONNEES / f"exemples_{r['exemples']}"
    return SwotNadirKarinDataset(f"{base}.npz", f"{base}.csv", jeu=jeu, use_sst=sst is not None,
                                 sst_prefix=str(DONNEES / f"sst_{r['sst_l3s' if sst == 'l3s' else 'sst']}"),
                                 sst_feuille=r["patch_sst"])


def lignes_completes(ds, region, patchs):
    """Numéro de ligne de chaque exemple de ds dans le .csv complet : la référence et les entrées 2 nadirs sont
    rangées dans l'ordre de ce fichier."""
    complet = pd.read_csv(DONNEES / f"exemples_{REGIONS[region][patchs]['exemples']}.csv")
    cle = ["fichier", "t_debut"] + (["feuille"] if "feuille" in complet else [])
    complet["ligne"] = np.arange(len(complet))
    m = ds.meta[cle].merge(complet[cle + ["ligne"]], on=cle, how="left")
    assert len(m) == len(ds) and m.ligne.notna().all(), "exemple introuvable dans le .csv complet"
    return m.ligne.values.astype(int)


class DeuxNadirs(Dataset):
    """Entrées de la référence, cible KaRIn habituelle.
    x (30, 2, 128, 128) : canal 0 = SSH de SWOT nadir et Sentinel-6 sur 30 jours (construire_entrees_2sats.py), canal 1 = SST.
    sst=False : canal SSH seul, x (30, 1, 128, 128), pour le modèle NeurOST SSH seule."""

    def __init__(self, region, patchs, jeu, sst=True):
        self.ds, self.sst = exemples(region, patchs, jeu, sst="mur"), sst
        self.lignes = lignes_completes(self.ds, region, patchs)
        chemin = DONNEES / f"entrees_2sats_{REGIONS[region][patchs]['nom']}"
        if not os.path.exists(f"{chemin}.npy"):
            sys.exit(f"{chemin}.npy n'existe pas : lancer d'abord  construire_entrees_2sats.py {region}")
        self.X = np.load(f"{chemin}.npy", mmap_mode="r")
        self.disponible = np.load(f"{chemin}_faites.npy")[self.lignes]        # False = entrées non calculées

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        x, y = self.ds[i]
        ssh = np.array(self.X[self.lignes[i]])
        ssh[ssh != 0] = (ssh[ssh != 0] - MOY_SSH) / STD_SSH
        x = x.clone()
        x[:, 0] = torch.from_numpy(ssh)
        return (x if self.sst else x[:, :1]), y


class Anomalies(Dataset):
    """Tout est exprimé en écart à la carte de référence : entrée = nadir - référence, cible = KaRIn - référence.
    La prédiction finale est référence + sortie du réseau : un réseau qui prédit 0 redonne la référence.
    Points sans référence : mis à 0 (« pas de donnée »), donc ignorés par la loss.
    echelle : écart type de KaRIn - référence sur l'entraînement (m), pour normaliser.
    sst : None, "mur" ou "l3s" ; avec SST, elle est ajoutée telle quelle en second canal."""

    def __init__(self, region, patchs, jeu, echelle=None, sst=None):
        self.ds, self.s, self.sst = exemples(region, patchs, jeu, sst), echelle, sst
        lignes = lignes_completes(self.ds, region, patchs)
        r = np.load(DONNEES / f"reference_{REGIONS[region][patchs]['nom']}.npz")
        self.rc = r["ref_cible"][lignes]           # référence aux points KaRIn (NaN = pas de référence)
        self.re = r["ref_entree"][lignes]          # référence au centre des cases de l'image

    def __len__(self):
        return len(self.ds)

    def brut(self, i):
        """En mètres, non normalisé : anomalie nadir (image, 0 = vide), cible d'origine (x, y, SSH), anomalie KaRIn."""
        e = self.ds.entrees[i].astype(np.float64)
        c = self.ds.cibles[i]
        c = c[(c != 0).any(1)].astype(np.float64)
        return np.where(e != 0, e - self.re[i], 0.), c, c[:, 2] - self.rc[i, :len(c)]

    def __getitem__(self, i):
        x, y = self.ds[i]
        nadir, c, karin = self.brut(i)
        x, y = x.clone(), y.clone()
        x[:, 0] = 0                                # le canal SSH ne contient plus que l'anomalie nadir, au jour du passage
        x[J, 0] = torch.from_numpy(np.nan_to_num(nadir / self.s, nan=0.).astype(np.float32))
        y[J, :len(c), 2] = torch.from_numpy(np.nan_to_num(karin / self.s, nan=0.).astype(np.float32))
        return x, y


def jeux_anomalies(region, sst=None, patchs="aleatoire"):
    """(train, val, test, échelle) : train sur patchs ("aleatoire" ou "single"), val et test toujours sur le single patch ; même
    échelle (celle du train) pour les trois."""
    train = Anomalies(region, patchs, "train", sst=sst)
    train.s = float(np.nanstd(np.concatenate([train.brut(i)[2] for i in range(len(train))])))
    return (train, *(Anomalies(region, "single", jeu, train.s, sst) for jeu in ("val", "test")), train.s)


def chargeur(ds):
    """DataLoader pour évaluer (validation, test)."""
    return DataLoader(ds, batch_size=8, num_workers=4)


# ---------- modèle, évaluation, entraînement ----------
def modele(nom, poids=None):
    """NeurOST "ssh" ou "ssh_sst", en mode évaluation. poids : fichier de poids (défaut : NeurOST d'origine)."""
    classe, canaux = (SimVP_Model_no_skip_sst, 2) if nom == "ssh_sst" else (SimVP_Model_no_skip, 1)
    m = classe(in_shape=(30, canaux, 128, 128), model_type="gsta", hid_S=8, hid_T=128, drop=0.2, drop_path=0.15).to(device)
    sd = torch.load(poids or POIDS[nom], map_location=device, weights_only=False)
    m.load_state_dict({k.removeprefix("module."): v for k, v in sd.get("model_state_dict", sd).items()})
    return m.eval()


def rmse_cm(model, dl, echelle=STD_SSH):
    """RMSE (cm) sur tous les points KaRIn du jour du passage. echelle : ce que vaut 1 en unité normalisée (m)."""
    model.eval()
    se, n = 0.0, 0
    with torch.no_grad():
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            c = y[:, J]
            reel = c[..., 2] != 0
            v = interpolate_values(model(x)[:, J], c[..., :2])
            se += (((v - c[..., 2]) ** 2) * reel).sum().item()
            n += reel.sum().item()
    return 100 * echelle * np.sqrt(se / n)


def mode_entrainement(model):
    """Dropout actif, BatchNorm figées."""
    model.train()
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.eval()


def entrainer(nom, train, dl_val, dl_test, graine, echelle=STD_SSH):
    """Part des poids NeurOST d'origine, N_PAS pas, validation tous les VAL_TOUS_LES pas. Garde le meilleur pas en
    validation, puis évalue le test une seule fois. Renvoie (résultats, poids du meilleur pas)."""
    torch.manual_seed(graine)
    model = modele(nom)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    dl = DataLoader(train, batch_size=BATCH, shuffle=True, num_workers=4)
    histo = [rmse_cm(model, dl_val, echelle)]                  # pas 0 = avant entraînement
    meilleure, meilleurs = histo[0], {k: v.clone() for k, v in model.state_dict().items()}
    pas, cumul, loss_train = 0, 0.0, []
    mode_entrainement(model)
    while pas < N_PAS:
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = torch_tracked_mse_interp(model(x)[:, J:J + 1], y[:, J:J + 1])
            loss.backward()
            opt.step()
            cumul += loss.item()
            pas += 1
            if pas % VAL_TOUS_LES == 0:
                loss_train.append(cumul / VAL_TOUS_LES)
                cumul = 0.0
                histo.append(rmse_cm(model, dl_val, echelle))
                print(f"pas {pas:4d} | loss {loss_train[-1]:.4f} | validation {histo[-1]:.3f} cm", flush=True)
                if histo[-1] < meilleure:
                    meilleure, meilleurs = histo[-1], {k: t.clone() for k, t in model.state_dict().items()}
                mode_entrainement(model)
            if pas >= N_PAS:
                break
    model.load_state_dict(meilleurs)
    return {"loss_train": loss_train, "rmse_val": histo, "meilleure_val": meilleure,
            "pas_meilleur": int(np.argmin(histo)) * VAL_TOUS_LES, "test": rmse_cm(model, dl_test, echelle)}, meilleurs
