"""Fine-tuning aux Açores : même protocole que le Gulf Stream (experience1.py, experience_sst.py), sur une zone calme.

Données (construites par lancer_azores.sh) :
  single patch : 1 patch de 960 km centré sur la boîte 33°W–24°W, 29°N–37°N  -> train, validation ET test ;
  pavage A     : 38°W–19°W, 25°N–37°N, 2 x 2 patchs                       -> train seulement ;
  pavage B     : 40°W–17°W, 29°N–37°N, 1 rangée de 3 patchs (le patch du milieu = le single patch) -> train seulement ;
  SST MUR : un fichier par jeu (sst_Azo_single, sst_Azo_pavA, sst_Azo_pavB).
Douze configurations, 3 graines chacune, réglage de base (lr 3e-5, batch 4, dropout actif, BatchNorm figées),
3 000 pas, validation tous les 100 pas, arrêt précoce, test une fois :
  entrée  : SSH seule, ou SSH + SST du jour (sst_jours="j15") ;
  jeu     : single patch, pavage A ou pavage B ;
  départ  : poids NeurOST d'origine, ou poids fine-tunés au Gulf Stream (multi patch, graine 0).
Avant tout entraînement, les deux points de départ sont évalués sur la validation et le test des Açores
(c'est aussi l'évaluation « sans réentraînement » des modèles du Gulf Stream), et la loss au pas 0 est mesurée.
Sortie : my_work/runs/experience_azores/resultats.json
Lancer depuis la racine du projet :  python -u my_work/scripts/3_entrainement/experience_azores.py > my_work/runs/logs/log_experience_azores.txt
"""
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

R = "/home/nora/projects/NeurOST"
sys.path += [R, f"{R}/src", *[f"{R}/my_work/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
from dataset_swot import SwotNadirKarinDataset
from src.simvp_model import SimVP_Model_no_skip, SimVP_Model_no_skip_sst
from src.pytorch_losses import torch_tracked_mse_interp, interpolate_values

D = f"{R}/my_work/donnees"
SORTIE = f"{R}/my_work/runs/experience_azores"
os.makedirs(SORTIE, exist_ok=True)
SINGLE = dict(npz_path=f"{D}/exemples_Azo_single.npz", csv_path=f"{D}/exemples_Azo_single.csv", sst_prefix=f"{D}/sst_Azo_single")
PAV_A = dict(npz_path=f"{D}/exemples_Azo_pavA.npz", csv_path=f"{D}/exemples_Azo_pavA.csv", sst_prefix=f"{D}/sst_Azo_pavA")
PAV_B = dict(npz_path=f"{D}/exemples_Azo_pavB.npz", csv_path=f"{D}/exemples_Azo_pavB.csv", sst_prefix=f"{D}/sst_Azo_pavB")
JEUX = ["single", "pavage_A", "pavage_B"]
DEPARTS = {  # (entrée, départ) -> poids
    ("ssh", "origine"): f"{R}/input_data/model_weights/simvp_ssh_ns1000000_global_weights_epoch45",
    ("sst15", "origine"): f"{R}/input_data/model_weights/simvp_ssh_sst_ns1000000global_weights_epoch46",
    ("ssh", "gulf_stream"): f"{R}/my_work/runs/experience1/poids_base_B.pt",
    ("sst15", "gulf_stream"): f"{R}/my_work/runs/experience_sst_1j/poids_ssh_sst_B.pt",
}
N_PAS, VAL_TOUS_LES, GRAINES, J, STD_SSH, LR, BATCH = 3000, 100, [0, 1, 2], 15, 0.0986, 3e-5, 4
device = "cuda"


def donnees(entree):
    kw = dict(use_sst=True, sst_jours="j15") if entree == "sst15" else dict(use_sst=False)
    train = {"single": SwotNadirKarinDataset(jeu="train", **SINGLE, **kw),
             "pavage_A": SwotNadirKarinDataset(jeu="train", **PAV_A, **kw),
             "pavage_B": SwotNadirKarinDataset(jeu="train", **PAV_B, **kw)}
    val = DataLoader(SwotNadirKarinDataset(jeu="val", **SINGLE, **kw), batch_size=8, num_workers=4)
    test = DataLoader(SwotNadirKarinDataset(jeu="test", **SINGLE, **kw), batch_size=8, num_workers=4)
    return train, val, test


def modele(entree, depart):
    cls, c = (SimVP_Model_no_skip_sst, 2) if entree == "sst15" else (SimVP_Model_no_skip, 1)
    m = cls(in_shape=(30, c, 128, 128), model_type="gsta", hid_S=8, hid_T=128, drop=0.2, drop_path=0.15).to(device)
    sd = torch.load(DEPARTS[(entree, depart)], map_location=device, weights_only=False)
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
    model.train()
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.eval()


def loss_pas0(model, ds):
    # loss au départ, dans les conditions de l'entraînement (dropout actif, BatchNorm figées), sur tout le jeu
    mode_entrainement(model)
    torch.manual_seed(0)
    with torch.no_grad():
        pertes = [torch_tracked_mse_interp(model(x.to(device))[:, J:J + 1], y.to(device)[:, J:J + 1]).item()
                  for x, y in DataLoader(ds, batch_size=BATCH, num_workers=4)]
    model.eval()
    return float(np.mean(pertes))


def entrainer(entree, depart, ds_train, dl_val, dl_test, graine):
    torch.manual_seed(graine)
    model = modele(entree, depart)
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


t0 = time.time()
chemin = f"{SORTIE}/resultats.json"
out = json.load(open(chemin)) if os.path.exists(chemin) else {"avant": {}, "loss_pas0": {}, "n": {}, "runs": []}
faits = {(r["entree"], r["depart"], r["jeu"], r["graine"]) for r in out["runs"]}
for entree in ["ssh", "sst15"]:
    train, dl_val, dl_test = donnees(entree)
    out["n"][entree] = {**{f"train_{j}": len(train[j]) for j in JEUX}, "val": len(dl_val.dataset), "test": len(dl_test.dataset)}
    for depart in ["origine", "gulf_stream"]:
        cle = f"{entree}_{depart}"
        if cle not in out["avant"]:
            m0 = modele(entree, depart)
            out["avant"][cle] = {"val": rmse_cm(m0, dl_val), "test": rmse_cm(m0, dl_test)}
            out["loss_pas0"][cle] = {jeu: loss_pas0(m0, train[jeu]) for jeu in JEUX}
            print(f"{cle} sans réentraînement : val {out['avant'][cle]['val']:.2f} test {out['avant'][cle]['test']:.2f} cm | "
                  f"loss pas 0 {out['loss_pas0'][cle]} | {out['n'][entree]}", flush=True)
            json.dump(out, open(chemin, "w"), indent=1)
        for jeu in JEUX:
            for g in GRAINES:
                if (entree, depart, jeu, g) in faits:
                    continue
                r, poids = entrainer(entree, depart, train[jeu], dl_val, dl_test, g)
                out["runs"].append({"entree": entree, "depart": depart, "jeu": jeu, "graine": g, **r})
                if g == 0:
                    torch.save(poids, f"{SORTIE}/poids_{entree}_{depart}_{jeu}.pt")
                print(f"{entree:5s} {depart:11s} {jeu:8s} graine {g} | meilleure val {r['meilleure_val']:.2f} cm au pas "
                      f"{r['pas_meilleur']:4d}, test {r['test']:.2f} cm ({time.time() - t0:.0f} s)", flush=True)
                json.dump(out, open(chemin, "w"), indent=1)
print("FINI", flush=True)
