"""Fine-tuning SSH seule sur le pavage sans chevauchement (8 feuilles, boîte 80°W-40°W, 30°N-45°N).

Question : à passages comparables, des exemples qui ne partagent aucune mesure (pavage) donnent-ils le même modèle
que des exemples très redondants (44 feuilles NeurOST qui se chevauchent) ?
Même réglage que d'habitude (lr 3e-5, batch 4, BatchNorm figées, dropout actif), seuil 75 cases nadir,
3 graines, 2 500 pas avec validation tous les 250 pas (sur la validation du pavage) et arrêt sur la meilleure.
Test des modèles sur LES DEUX jeux de test (pavage et 44 feuilles), pour comparer sur les mêmes exemples :
  NeurOST d'origine, fine-tuné 44 feuilles (runs_toutes_feuilles_poids.pt), fine-tuné pavage (3 graines).
Sorties : my_work/runs/pavage_resultats.json, my_work/runs/pavage_poids_graine<g>.pt
Lancer depuis la racine du projet :
  python -u my_work/scripts/archive/entrainer_pavage.py > my_work/runs/archive/logs_divers/log_entrainement_pavage.txt
"""
import copy
import json
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

RACINE = "/home/nora/projects/NeurOST"
sys.path += [RACINE, f"{RACINE}/src", *[f"{RACINE}/my_work/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
from dataset_swot import SwotNadirKarinDataset
from src.simvp_model import SimVP_Model_no_skip
from src.pytorch_losses import torch_tracked_mse_interp, interpolate_values

D = f"{RACINE}/my_work/donnees"
RUNS = f"{RACINE}/my_work/runs"
JEUX = {"pavage": dict(npz_path=f"{D}/exemples_GS_pavage.npz", csv_path=f"{D}/exemples_GS_pavage.csv"),
        "44 feuilles": dict(npz_path=f"{D}/archive_44_feuilles/exemples_GS_toutes_feuilles.npz", csv_path=f"{D}/archive_44_feuilles/exemples_GS_toutes_feuilles.csv")}
POIDS_NEUROST = f"{RACINE}/input_data/model_weights/simvp_ssh_ns1000000_global_weights_epoch45"
POIDS_44 = f"{RUNS}/archive/44_feuilles/runs_toutes_feuilles_poids.pt"
LR, BATCH, N_PAS, VAL_TOUS_LES, GRAINES = 3e-5, 4, 2500, 250, [0, 1, 2]
J, STD_SSH = 15, 0.0986
device = "cuda"


def charger(chemin):
    sd = torch.load(chemin, map_location=device, weights_only=False)
    sd = sd.get("model_state_dict", sd)
    return {k.removeprefix("module."): v for k, v in sd.items()}


def nouveau_modele(poids):
    m = SimVP_Model_no_skip(in_shape=(30, 1, 128, 128), model_type="gsta", hid_S=8, hid_T=128,
                            drop=0.2, drop_path=0.15).to(device)
    m.load_state_dict(poids)
    m.eval()
    return m


def rmse_cm(model, dl):
    # RMSE (cm) sur tous les points KaRIn du jour 15.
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


ds_train = SwotNadirKarinDataset(jeu="train", **JEUX["pavage"])
dl_val = DataLoader(SwotNadirKarinDataset(jeu="val", **JEUX["pavage"]), batch_size=8, num_workers=4)
tests = {nom: DataLoader(SwotNadirKarinDataset(jeu="test", **kw), batch_size=8, num_workers=4) for nom, kw in JEUX.items()}
for nom, kw in JEUX.items():
    tr = SwotNadirKarinDataset(jeu="train", **kw)
    print(f"{nom:12s} : train {len(tr)} ex. ({tr.meta.fichier.nunique()} passages), "
          f"test {len(tests[nom].dataset)} ex. ({tests[nom].dataset.meta.fichier.nunique()} passages)", flush=True)

POIDS_INIT = charger(POIDS_NEUROST)
resultats = {"origine": {}, "fine-tuné 44 feuilles": {}, "runs_pavage": []}
for nom_modele, poids in [("origine", POIDS_INIT), ("fine-tuné 44 feuilles", charger(POIDS_44))]:
    m = nouveau_modele(poids)
    resultats[nom_modele] = {nom: rmse_cm(m, dl) for nom, dl in tests.items()}
    print(f"TEST {nom_modele:24s} :", {k: round(v, 2) for k, v in resultats[nom_modele].items()}, flush=True)
avant_val = rmse_cm(nouveau_modele(POIDS_INIT), dl_val)
print(f"val pavage avant fine-tuning : {avant_val:.2f} cm", flush=True)

for g in GRAINES:
    t0 = time.time()
    torch.manual_seed(g)
    model = nouveau_modele(POIDS_INIT)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    dl_train = DataLoader(ds_train, batch_size=BATCH, shuffle=True, num_workers=4)
    historique, pas = [{"pas": 0, "rmse_val": avant_val}], 0
    meilleure, meilleurs_poids = avant_val, copy.deepcopy(model.state_dict())
    mode_entrainement(model)
    while pas < N_PAS:
        for x, y in dl_train:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = torch_tracked_mse_interp(model(x)[:, J:J + 1], y[:, J:J + 1])
            loss.backward()
            opt.step()
            pas += 1
            if pas % VAL_TOUS_LES == 0:
                v = rmse_cm(model, dl_val)
                historique.append({"pas": pas, "rmse_val": v})
                if v < meilleure:
                    meilleure, meilleurs_poids = v, copy.deepcopy(model.state_dict())
                mode_entrainement(model)
            if pas >= N_PAS:
                break
    torch.save(meilleurs_poids, f"{RUNS}/archive/pavage_preliminaire/pavage_poids_graine{g}.pt")
    m = nouveau_modele(meilleurs_poids)
    test = {nom: rmse_cm(m, dl) for nom, dl in tests.items()}
    resultats["runs_pavage"].append({"graine": g, "historique": historique, "meilleure_val": meilleure, "test": test})
    print(f"graine {g} : meilleure val {meilleure:.2f} cm | TEST fine-tuné pavage :",
          {k: round(v, 2) for k, v in test.items()}, f"({time.time() - t0:.0f} s)", flush=True)
    json.dump(resultats, open(f"{RUNS}/archive/pavage_preliminaire/pavage_resultats.json", "w"), indent=1)
print("FINI", flush=True)
