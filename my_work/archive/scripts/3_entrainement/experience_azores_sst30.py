"""Fine-tuning aux Açores, SSH + SST 30 jours, multi patch (A1, A2 : pavage A, 2 x 2 patchs) ou single patch (S1 : patch central). Même protocole qu'experience_sst.py.
  A1, S1 : départ = NeurOST d'origine (epoch46) ; A2 : départ = fine-tuning Gulf Stream SST 30 j multi patch (graine 0).
Validation et test : patch central des Açores (Azo_single). 3 000 pas, meilleur pas en validation gardé.
Usage (racine) : python -u my_work/scripts/3_entrainement/experience_azores_sst30.py <A1|A2|S1> <graine>
Sorties : my_work/runs/experience_azores_sst30/{A1,A2,S1}_g{graine}.json, poids_*.pt, test_*.parquet (une ligne par point KaRIn)
"""
import json, os, sys, time
RUN, GRAINE = sys.argv[1], int(sys.argv[2]); sys.argv = sys.argv[:1]
sys.path += [*["/home/nora/projects/NeurOST/my_work/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
import experience_sst as E
D, J = E.D, E.J
OUT = f"{E.RACINE}/my_work/runs/experience_azores_sst30"; os.makedirs(OUT, exist_ok=True)
DEPART = {"A1": E.POIDS["ssh_sst"], "S1": E.POIDS["ssh_sst"], "A2": f"{E.RACINE}/my_work/runs/experience_sst/poids_ssh_sst_B.pt"}
E.POIDS = {**E.POIDS, "ssh_sst": DEPART[RUN]}                  # lu par E.modele
jeu = lambda n, j: E.SwotNadirKarinDataset(jeu=j, npz_path=f"{D}/exemples_{n}.npz", csv_path=f"{D}/exemples_{n}.csv",
                                           sst_prefix=f"{D}/sst_{n}", use_sst=True, sst_jours="tous")
train, val, te = jeu("Azo_single" if RUN == "S1" else "Azo_pavA", "train"), jeu("Azo_single", "val"), jeu("Azo_single", "test")
dlv, dlt = [DataLoader(d, batch_size=8, num_workers=4) for d in (val, te)]
m0 = E.modele("ssh_sst"); avant = {"val": E.rmse_cm(m0, dlv), "test": E.rmse_cm(m0, dlt)}; del m0
print(RUN, "départ", avant, len(train), len(val), len(te), flush=True)
t0 = time.time(); r, poids = E.entrainer("ssh_sst", train, dlv, dlt, GRAINE)
n = f"{RUN}_g{GRAINE}"; torch.save(poids, f"{OUT}/poids_{n}.pt")
json.dump(dict(run=RUN, graine=GRAINE, avant=avant, n=dict(train=len(train), val=len(val), test=len(te)), secondes=time.time() - t0, **r), open(f"{OUT}/{n}.json", "w"), indent=1)
m = E.modele("ssh_sst"); m.load_state_dict(poids); m.eval(); L = []
with torch.no_grad():
    for i in range(len(te)):
        x, y = te[i]; c = y[J][y[J, :, 2] != 0].cuda(); v = E.interpolate_values(m(x[None].cuda())[:, J], c[None, :, :2])[0]
        L.append(pd.DataFrame(dict(exemple=i + 1, date=te.meta.t_debut.iat[i], fichier=os.path.basename(te.meta.fichier.iat[i]),
                                   swot=c[:, 2].cpu() * E.STD_SSH + .074, pred=v.cpu() * E.STD_SSH + .074)))
pd.concat(L).to_parquet(f"{OUT}/test_{n}.parquet")
print(f"{n} val {r['meilleure_val']:.3f} au pas {r['pas_meilleur']} | test {r['test']:.3f} cm ({time.time() - t0:.0f} s) FINI", flush=True)
