"""Expérience 1 : effet de la quantité de données et des hyperparamètres (SSH seule, sans SST).

Deux jeux d'ENTRAÎNEMENT, une seule zone d'ÉVALUATION :
  A = feuille 23 seule (exemples_GS_feuille23) : 250 exemples, 250 passages ;
  B = pavage sans chevauchement 80°W-40°W, 30°N-45°N (exemples_GS_pavage) : 1 603 exemples, 946 passages.
  Validation et test = ceux de la feuille 23 (52 et 96 exemples) pour les deux : on reconstruit la même zone.
  Même découpage temporel partout : aucun passage de validation ou de test n'est dans un entraînement.

Phases (une par appel, dans l'ordre) :
  grille  : pour A et pour B, le réglage de base puis une seule chose changée à la fois, 3 graines.
            Choix sur la VALIDATION seulement (meilleure RMSE val moyenne sur les graines).
  final   : le réglage retenu pour chaque jeu, 3 graines, évalué UNE fois sur le test.
  courbes : réglage retenu (base) sur A et sur B, 3 graines, en gardant aussi la loss d'entraînement
            (moyenne sur chaque tranche de 100 pas) pour tracer loss et validation côte à côte.
  variantes <A|B> : les 5 variantes de la grille rejouées (mêmes graines) en gardant aussi la loss d'entraînement,
            pour les slides « un hyperparamètre = une slide ». Un jeu par appel (A sur un GPU, B sur l'autre).
  poids   : réglage de base, graine 0, sur A et sur B ; sauve les poids du meilleur point (cartes de sortie).
  courbe  : B réduit à 10 %, 25 %, 50 %, 100 % de ses passages, avec le réglage retenu pour B, 3 graines, test.
La durée se compte en PAS (et non en époques) : une époque fait 63 pas sur A et 401 sur B.
Sorties : my_work/runs/experience1/<phase>.json
Lancer depuis la racine du projet :
  python -u my_work/scripts/3_entrainement/experience1.py grille > my_work/runs/logs/log_experience1_grille.txt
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
from src.simvp_model import SimVP_Model_no_skip
from src.pytorch_losses import torch_tracked_mse_interp, interpolate_values

D = f"{RACINE}/my_work/donnees"
SORTIE = f"{RACINE}/my_work/runs/experience1"
os.makedirs(SORTIE, exist_ok=True)
POIDS = f"{RACINE}/input_data/model_weights/simvp_ssh_ns1000000_global_weights_epoch45"
F23 = dict(npz_path=f"{D}/exemples_GS_feuille23.npz", csv_path=f"{D}/exemples_GS_feuille23.csv")
PAV = dict(npz_path=f"{D}/exemples_GS_pavage.npz", csv_path=f"{D}/exemples_GS_pavage.csv")
N_PAS, VAL_TOUS_LES, GRAINES, J, STD_SSH = 3000, 100, [0, 1, 2], 15, 0.0986
device = "cuda"

# Le réglage de base, puis les variantes (une seule chose changée à la fois).
BASE = dict(lr=3e-5, batch=4, dropout=True, gel="")
VARIANTES = {"base (lr 3e-5, batch 4)": {}, "lr 1e-4": dict(lr=1e-4), "lr 1e-5": dict(lr=1e-5),
             "batch 16": dict(batch=16), "sans dropout": dict(dropout=False), "traducteur gelé": dict(gel="hid")}

# ---------- données (chargées une fois) ----------
TRAIN = {"A": SwotNadirKarinDataset(jeu="train", **F23), "B": SwotNadirKarinDataset(jeu="train", **PAV)}
dl_val = DataLoader(SwotNadirKarinDataset(jeu="val", **F23), batch_size=8, num_workers=2)
dl_test = DataLoader(SwotNadirKarinDataset(jeu="test", **F23), batch_size=8, num_workers=2)
sd = torch.load(POIDS, map_location=device, weights_only=False)["model_state_dict"]
POIDS_INIT = {k.removeprefix("module."): v for k, v in sd.items()}


def modele():
    m = SimVP_Model_no_skip(in_shape=(30, 1, 128, 128), model_type="gsta", hid_S=8, hid_T=128,
                            drop=0.2, drop_path=0.15).to(device)
    m.load_state_dict(POIDS_INIT)
    m.eval()
    return m


def rmse_cm(model, dl):
    # RMSE (cm) sur tous les points KaRIn du jour 15, modèle en évaluation.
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


def mode_entrainement(model, dropout):
    # BatchNorm toujours figées ; dropout et drop_path éteints si dropout=False.
    model.train()
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d) or (not dropout and (isinstance(m, torch.nn.Dropout)
                                                                    or type(m).__name__ == "DropPath")):
            m.eval()


def entrainer(ds_train, lr, batch, dropout, gel, graine, tester=False, garder_poids=False):
    """Un run : N_PAS pas, validation tous les VAL_TOUS_LES pas, on garde le meilleur point de validation."""
    torch.manual_seed(graine)
    model = modele()
    if gel:
        for p in getattr(model, gel).parameters():
            p.requires_grad = False
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    dl = DataLoader(ds_train, batch_size=batch, shuffle=True, num_workers=2, drop_last=False)
    histo = [rmse_cm(model, dl_val)]                       # pas 0 = avant fine-tuning
    meilleure, meilleurs = histo[0], {k: v.clone() for k, v in model.state_dict().items()}
    pas, cumul, loss_train = 0, 0.0, []                     # loss moyenne de chaque tranche de 100 pas
    mode_entrainement(model, dropout)
    while pas < N_PAS:
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = torch_tracked_mse_interp(model(x)[:, J:J + 1], y[:, J:J + 1])
            loss.backward()
            opt.step()
            cumul += loss.item()                           # loss normalisée (SSH / 0,0986 m), sur le batch
            pas += 1
            if pas % VAL_TOUS_LES == 0:
                loss_train.append(cumul / VAL_TOUS_LES)
                cumul = 0.0
                v = rmse_cm(model, dl_val)
                histo.append(v)
                if v < meilleure:
                    meilleure, meilleurs = v, {k: t.clone() for k, t in model.state_dict().items()}
                mode_entrainement(model, dropout)
            if pas >= N_PAS:
                break
    res = {"loss_train": loss_train, "rmse_val": histo, "meilleure_val": meilleure, "pas_meilleur": int(np.argmin(histo)) * VAL_TOUS_LES}
    if tester:                                             # le test ne sert qu'aux phases final et courbe
        model.load_state_dict(meilleurs)
        res["test"] = rmse_cm(model, dl_test)
    if garder_poids:
        res["poids"] = meilleurs
    return res


def sauver(nom, obj):
    json.dump(obj, open(f"{SORTIE}/{nom}.json", "w"), indent=1)


def reglage_retenu(jeu):
    """Le réglage de la grille qui a la meilleure validation moyenne pour ce jeu."""
    g = json.load(open(f"{SORTIE}/grille.json"))
    moyennes = {nom: np.mean([r["meilleure_val"] for r in g["runs"] if r["jeu"] == jeu and r["reglage"] == nom])
                for nom in VARIANTES}
    return min(moyennes, key=moyennes.get)


phase = sys.argv[1]
t0 = time.time()
if phase == "grille":
    out = {"avant_val": rmse_cm(modele(), dl_val), "runs": []}
    print(f"val feuille 23 avant fine-tuning : {out['avant_val']:.2f} cm", flush=True)
    for jeu in ["A", "B"]:
        for nom, modif in VARIANTES.items():
            for g in GRAINES:
                r = entrainer(TRAIN[jeu], graine=g, **{**BASE, **modif})
                out["runs"].append({"jeu": jeu, "reglage": nom, "graine": g, **r})
                print(f"{jeu} {nom:24s} graine {g} | meilleure val {r['meilleure_val']:.2f} cm au pas "
                      f"{r['pas_meilleur']:4d}, fin {r['rmse_val'][-1]:.2f} cm ({time.time() - t0:.0f} s)", flush=True)
                sauver("grille", out)
    for jeu in ["A", "B"]:
        print(f"réglage retenu pour {jeu} : {reglage_retenu(jeu)}", flush=True)

elif phase == "final":
    out = {"avant_test": rmse_cm(modele(), dl_test), "runs": []}
    print(f"test feuille 23 avant fine-tuning : {out['avant_test']:.2f} cm", flush=True)
    for jeu in ["A", "B"]:
        # Le réglage retenu de chaque jeu, appliqué aux deux jeux (la comparaison croisée).
        for source in ["A", "B"]:
            nom = reglage_retenu(source)
            for g in GRAINES:
                r = entrainer(TRAIN[jeu], graine=g, tester=True, **{**BASE, **VARIANTES[nom]})
                out["runs"].append({"jeu": jeu, "reglage_de": source, "reglage": nom, "graine": g, **r})
                print(f"entraîné sur {jeu}, réglage de {source} ({nom}) graine {g} | val {r['meilleure_val']:.2f} "
                      f"test {r['test']:.2f} cm ({time.time() - t0:.0f} s)", flush=True)
                sauver("final", out)

elif phase == "courbes":
    out = {"avant_val": rmse_cm(modele(), dl_val), "runs": []}
    for jeu in ["A", "B"]:
        for g in GRAINES:
            r = entrainer(TRAIN[jeu], graine=g, **BASE)
            out["runs"].append({"jeu": jeu, "reglage": "base (lr 3e-5, batch 4)", "graine": g, **r})
            print(f"{jeu} base graine {g} | meilleure val {r['meilleure_val']:.2f} cm au pas {r['pas_meilleur']:4d}, "
                  f"loss train fin {r['loss_train'][-1]:.4f} ({time.time() - t0:.0f} s)", flush=True)
            sauver("courbes", out)

elif phase == "variantes":
    jeu = sys.argv[2]
    chemin = f"{SORTIE}/variantes_{jeu}.json"              # reprise : on garde les runs déjà faits
    out = json.load(open(chemin)) if os.path.exists(chemin) else {"jeu": jeu, "runs": []}
    faits = {(r["reglage"], r["graine"]) for r in out["runs"]}
    for nom, modif in VARIANTES.items():
        if not modif:                                      # la base est déjà dans courbes.json
            continue
        for g in GRAINES:
            if (nom, g) in faits:
                continue
            r = entrainer(TRAIN[jeu], graine=g, **{**BASE, **modif})
            out["runs"].append({"jeu": jeu, "reglage": nom, "graine": g, **r})
            print(f"{jeu} {nom:16s} graine {g} | meilleure val {r['meilleure_val']:.2f} cm au pas "
                  f"{r['pas_meilleur']:4d} ({time.time() - t0:.0f} s)", flush=True)
            sauver(f"variantes_{jeu}", out)

elif phase == "poids":
    for jeu in ["A", "B"]:
        r = entrainer(TRAIN[jeu], graine=0, tester=True, garder_poids=True, **BASE)
        torch.save(r["poids"], f"{SORTIE}/poids_base_{jeu}.pt")
        print(f"{jeu} base graine 0 | meilleure val {r['meilleure_val']:.2f} test {r['test']:.2f} cm", flush=True)

elif phase == "courbe":
    nom = reglage_retenu("B")
    passages = TRAIN["B"].meta["fichier"].unique()
    ordre = np.random.default_rng(0).permutation(passages)          # sous-ensembles emboîtés : 10 % ⊂ 25 % ⊂ ...
    out = {"reglage": nom, "runs": []}
    for frac in [0.1, 0.25, 0.5, 1.0]:
        garde = set(ordre[:max(1, round(frac * len(ordre)))])
        idx = np.flatnonzero(TRAIN["B"].meta["fichier"].isin(garde).values)
        for g in GRAINES:
            r = entrainer(Subset(TRAIN["B"], idx), graine=g, tester=True, **{**BASE, **VARIANTES[nom]})
            out["runs"].append({"fraction": frac, "n_passages": len(garde), "n_exemples": len(idx), "graine": g, **r})
            print(f"B {frac:4.0%} ({len(garde)} passages, {len(idx)} ex.) graine {g} | val {r['meilleure_val']:.2f} "
                  f"test {r['test']:.2f} cm ({time.time() - t0:.0f} s)", flush=True)
            sauver("courbe", out)
print("FINI", flush=True)
