"""Expérience SST : single patch (A) contre multi patch (B), avec la SST MUR en entrée.

Même protocole que l'expérience 1 (experience1.py), seule l'entrée change :
  - modèle NeurOST SSH + SST (deux encodeurs, poids simvp_ssh_sst_..._epoch46) ;
  - entrée (30, 2, 128, 128) : SSH nadir au jour 15 (canal 0), SST MUR sur les 30 jours (canal 1) ;
  - réglage de base de l'expérience 1 : lr 3e-5, batch 4, dropout actif, BatchNorm figées, tout entraîné ;
  - 3 000 pas, validation tous les 100 pas, arrêt précoce, 3 graines ; loss d'entraînement gardée.
  - val / test = feuille 23 pour les deux jeux. Seuls les exemples dont les 30 jours ont de la SST sont gardés,
    et la référence SSH seule est refaite sur exactement ces exemples (comparaison sur les mêmes points).
Phases :
  final  : A et B, SSH + SST et SSH seule, 3 graines, test. Poids de la graine 0 sauvés (pour les cartes).
  2e argument facultatif : "j15" = SST du jour du passage seulement (sorties dans runs/experience_sst_1j/).
  courbe : B SSH + SST réduit à 10, 25, 50 % de ses passages (le 100 % est dans final), 3 graines, test.
Sorties : my_work/runs/experience_sst/<phase>.json et poids_<modele>_<jeu>.pt
Lancer depuis la racine du projet :
  python -u my_work/scripts/3_entrainement/experience_sst.py final > my_work/runs/logs/log_experience_sst_final.txt
"""
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

RACINE = "/home/nora/projects/NeurOST"
sys.path += [RACINE, f"{RACINE}/src", *[f"{RACINE}/my_work/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
from dataset_swot import SwotNadirKarinDataset
from src.simvp_model import SimVP_Model_no_skip, SimVP_Model_no_skip_sst
from src.pytorch_losses import torch_tracked_mse_interp, interpolate_values

D = f"{RACINE}/my_work/donnees"
# 2e argument facultatif : jours de SST donnés au réseau, "tous" (30 jours, défaut) ou "j15" (jour du passage seulement).
SST_JOURS = sys.argv[2] if len(sys.argv) > 2 else "tous"
SORTIE = f"{RACINE}/my_work/runs/experience_sst" + {"tous": "", "j15": "_1j"}.get(SST_JOURS, f"_{SST_JOURS}")
os.makedirs(SORTIE, exist_ok=True)
POIDS = {"ssh": f"{RACINE}/input_data/model_weights/simvp_ssh_ns1000000_global_weights_epoch45",
         "ssh_sst": f"{RACINE}/input_data/model_weights/simvp_ssh_sst_ns1000000global_weights_epoch46"}
SST = dict(sst_prefix=f"{D}/sst_GS_pavage_f23")             # 9 feuilles : pavage (0-7) + feuille 23 (8)
F23 = dict(npz_path=f"{D}/exemples_GS_feuille23.npz", csv_path=f"{D}/exemples_GS_feuille23.csv", sst_feuille=8, **SST)
PAV = dict(npz_path=f"{D}/exemples_GS_pavage.npz", csv_path=f"{D}/exemples_GS_pavage.csv", **SST)
N_PAS, VAL_TOUS_LES, GRAINES, J, STD_SSH = 3000, 100, [0, 1, 2], 15, 0.0986
LR, BATCH = 3e-5, 4
device = "cuda"


def donnees(sst):
    # Les mêmes exemples pour SSH seule et SSH + SST (le filtre SST vient de sst_prefix) ; seul le canal SST change.
    kw = dict(use_sst=sst, sst_jours=SST_JOURS) if sst else dict(use_sst=False)
    train = {"A": SwotNadirKarinDataset(jeu="train", **F23, **kw), "B": SwotNadirKarinDataset(jeu="train", **PAV, **kw)}
    val = DataLoader(SwotNadirKarinDataset(jeu="val", **F23, **kw), batch_size=8, num_workers=4)
    test = DataLoader(SwotNadirKarinDataset(jeu="test", **F23, **kw), batch_size=8, num_workers=4)
    return train, val, test


def modele(nom):
    sst = nom == "ssh_sst"
    cls, c = (SimVP_Model_no_skip_sst, 2) if sst else (SimVP_Model_no_skip, 1)
    m = cls(in_shape=(30, c, 128, 128), model_type="gsta", hid_S=8, hid_T=128, drop=0.2, drop_path=0.15).to(device)
    sd = torch.load(POIDS[nom], map_location=device, weights_only=False)
    sd = sd.get("model_state_dict", sd)
    m.load_state_dict({k.removeprefix("module."): v for k, v in sd.items()})
    m.eval()
    return m


def rmse_cm(model, dl):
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
    return 100 * STD_SSH * np.sqrt(se / n)


def mode_entrainement(model):
    # BatchNorm figées, dropout actif (réglage de base).
    model.train()
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.eval()


def entrainer(nom, ds_train, dl_val, dl_test, graine):
    torch.manual_seed(graine)
    model = modele(nom)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    dl = DataLoader(ds_train, batch_size=BATCH, shuffle=True, num_workers=4)
    histo = [rmse_cm(model, dl_val)]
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
                v = rmse_cm(model, dl_val)
                histo.append(v)
                if v < meilleure:
                    meilleure, meilleurs = v, {k: t.clone() for k, t in model.state_dict().items()}
                mode_entrainement(model)
            if pas >= N_PAS:
                break
    model.load_state_dict(meilleurs)
    res = {"loss_train": loss_train, "rmse_val": histo, "meilleure_val": meilleure,
           "pas_meilleur": int(np.argmin(histo)) * VAL_TOUS_LES, "test": rmse_cm(model, dl_test)}
    return res, meilleurs


def sauver(nom, obj):
    json.dump(obj, open(f"{SORTIE}/{nom}.json", "w"), indent=1)


if __name__ == "__main__":
    phase = sys.argv[1]
    t0 = time.time()
    if phase == "final":
        out = {"avant": {}, "n": {}, "runs": []}
        # la référence SSH seule ne dépend pas des jours de SST : on ne la refait qu'avec la SST sur 30 jours
        for nom in (["ssh_sst", "ssh"] if SST_JOURS == "tous" else ["ssh_sst"]):
            train, dl_val, dl_test = donnees(nom == "ssh_sst")
            m0 = modele(nom)
            out["avant"][nom] = {"val": rmse_cm(m0, dl_val), "test": rmse_cm(m0, dl_test)}
            out["n"] = {"train_A": len(train["A"]), "train_B": len(train["B"]), "val": len(dl_val.dataset),
                        "test": len(dl_test.dataset)}
            print(f"{nom} d'origine : val {out['avant'][nom]['val']:.2f} test {out['avant'][nom]['test']:.2f} cm | "
                  f"{out['n']}", flush=True)
            for jeu in ["A", "B"]:
                for g in GRAINES:
                    r, poids = entrainer(nom, train[jeu], dl_val, dl_test, g)
                    out["runs"].append({"modele": nom, "jeu": jeu, "graine": g, **r})
                    if g == 0:
                        torch.save(poids, f"{SORTIE}/poids_{nom}_{jeu}.pt")
                    print(f"{nom:7s} {jeu} graine {g} | meilleure val {r['meilleure_val']:.2f} cm au pas "
                          f"{r['pas_meilleur']:4d}, test {r['test']:.2f} cm ({time.time() - t0:.0f} s)", flush=True)
                    sauver("final", out)

    elif phase == "courbe":
        train, dl_val, dl_test = donnees(True)
        passages = train["B"].meta["fichier"].unique()
        ordre = np.random.default_rng(0).permutation(passages)          # mêmes sous-ensembles emboîtés que l'expérience 1
        out = {"runs": []}
        for frac in [0.1, 0.25, 0.5]:
            garde = set(ordre[:max(1, round(frac * len(ordre)))])
            idx = np.flatnonzero(train["B"].meta["fichier"].isin(garde).values)
            for g in GRAINES:
                r, _ = entrainer("ssh_sst", Subset(train["B"], idx), dl_val, dl_test, g)
                out["runs"].append({"fraction": frac, "n_passages": len(garde), "n_exemples": len(idx), "graine": g, **r})
                print(f"B SST {frac:4.0%} ({len(garde)} passages, {len(idx)} ex.) graine {g} | val "
                      f"{r['meilleure_val']:.2f} test {r['test']:.2f} cm ({time.time() - t0:.0f} s)", flush=True)
                sauver("courbe", out)
    print("FINI", flush=True)
