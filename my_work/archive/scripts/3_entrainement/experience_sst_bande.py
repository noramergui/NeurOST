"""Fine-tuning SST 30 j, multi patch, avec des cibles KaRIn limitées à une bande de distance à la trace (construire_dataset_GS_bande.py).
Entraînement et choix du meilleur pas : jeux avec bande. Test : sur la bande ET sur toute la fauchée (jeu d'origine).
Le modèle actuel (experience_sst, poids_ssh_sst_B.pt, graine 0) est réévalué sur la bande pour comparer.
Usage (racine) : python -u my_work/scripts/3_entrainement/experience_sst_bande.py <min_km> <max_km> [graine]
Sortie : my_work/runs/experience_sst_bande/bande{min}_{max}_g{graine}.json et poids_*.pt
"""
import json, os, sys, time
BMIN, BMAX = sys.argv[1], sys.argv[2]; GRAINE = int(sys.argv[3]) if len(sys.argv) > 3 else 0; sys.argv = sys.argv[:1]
sys.path += [*["/home/nora/projects/NeurOST/my_work/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
import torch
import experience_sst as E
OUT = f"{E.RACINE}/my_work/runs/experience_sst_bande"; os.makedirs(OUT, exist_ok=True)
_, _, test_complet = E.donnees(True)                                   # jeux d'origine (toute la fauchée)
for jeu, nom in ((E.F23, "feuille23"), (E.PAV, "pavage")):
    jeu["npz_path"], jeu["csv_path"] = [f"{E.D}/exemples_GS_{nom}_bande{BMIN}_{BMAX}.{x}" for x in ("npz", "csv")]
train, dlv, dlt = E.donnees(True)
assert len(dlt.dataset) == len(test_complet.dataset) and list(dlt.dataset.meta.fichier) == list(test_complet.dataset.meta.fichier)
actuel = E.modele("ssh_sst"); actuel.load_state_dict(torch.load(f"{E.RACINE}/my_work/runs/experience_sst/poids_ssh_sst_B.pt"))
ref = {"test_bande": E.rmse_cm(actuel, dlt), "test_complet": E.rmse_cm(actuel, test_complet), "val_bande": E.rmse_cm(actuel, dlv)}; del actuel
print(f"bande {BMIN}-{BMAX} km | {len(train['B'])} train, {len(dlv.dataset)} val, {len(dlt.dataset)} test | modèle actuel : {ref}", flush=True)
t0 = time.time(); r, poids = E.entrainer("ssh_sst", train["B"], dlv, dlt, GRAINE)
m = E.modele("ssh_sst"); m.load_state_dict(poids); r["test_complet"] = E.rmse_cm(m, test_complet); r["test_bande"] = r.pop("test")
n = f"bande{BMIN}_{BMAX}_g{GRAINE}"; torch.save(poids, f"{OUT}/poids_{n}.pt")
json.dump(dict(bande_km=[BMIN, BMAX], graine=GRAINE, modele_actuel=ref, secondes=time.time() - t0, **r), open(f"{OUT}/{n}.json", "w"), indent=1)
print(f"{n} | meilleure val {r['meilleure_val']:.3f} au pas {r['pas_meilleur']} | test bande {r['test_bande']:.3f} | test complet {r['test_complet']:.3f} cm FINI", flush=True)
