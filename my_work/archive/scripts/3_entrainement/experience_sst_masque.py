"""SST masquée hors d'une bande autour de la trace : Gulf Stream, multi patch, SST 30 jours, graine 0 (même protocole qu'experience_sst.py).
La SST des 30 jours est mise à 0 (« pas de donnée ») dans les cases à plus de LARGEUR km des cases nadir du passage (jour 15).
Même masque en entraînement, validation et test. Bandes testées : 70 km (la fauchée) et 200 km.
Usage (racine) : python -u my_work/scripts/3_entrainement/experience_sst_masque.py <largeur_km> [graine]
Sorties : my_work/runs/experience_sst_masque/bande{largeur}_g{graine}.json et poids_*.pt
"""
import json, os, sys, time
LARGEUR = float(sys.argv[1]); GRAINE = int(sys.argv[2]) if len(sys.argv) > 2 else 0; sys.argv = sys.argv[:1]
sys.path += [*["/home/nora/projects/NeurOST/my_work/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
import numpy as np, torch
from scipy.spatial import cKDTree
from torch.utils.data import DataLoader, Dataset
import experience_sst as E
OUT = f"{E.RACINE}/my_work/runs/experience_sst_masque"; os.makedirs(OUT, exist_ok=True)
CASE = 7.5; I, J_ = np.meshgrid(np.arange(128), np.arange(128), indexing="ij"); CASES = np.c_[I.ravel(), J_.ravel()]


class Masque(Dataset):
    def __init__(self, ds): self.ds = ds
    def __len__(self): return len(self.ds)
    def __getitem__(self, i):
        x, y = self.ds[i]
        nad = np.argwhere(x[E.J, 0].numpy() != 0)
        d = cKDTree(nad).query(CASES)[0].reshape(128, 128) * CASE
        x = x.clone(); x[:, 1] *= torch.from_numpy((d <= LARGEUR).astype(np.float32))
        return x, y


train, dlv, dlt = E.donnees(True)
tr = Masque(train["B"]); dlv, dlt = [DataLoader(Masque(d.dataset), batch_size=8, num_workers=4) for d in (dlv, dlt)]
x, _ = tr[0]; print(f"bande {LARGEUR:.0f} km : {100 * (x[E.J, 1] != 0).float().mean():.1f} % des cases gardent la SST (exemple 0), "
                    f"{len(tr)} entraînement, {len(dlv.dataset)} val, {len(dlt.dataset)} test", flush=True)
m0 = E.modele("ssh_sst"); avant = {"val": E.rmse_cm(m0, dlv), "test": E.rmse_cm(m0, dlt)}; del m0; print("départ", avant, flush=True)
t0 = time.time(); r, poids = E.entrainer("ssh_sst", tr, dlv, dlt, GRAINE)
n = f"bande{LARGEUR:.0f}_g{GRAINE}"; torch.save(poids, f"{OUT}/poids_{n}.pt")
json.dump(dict(largeur_km=LARGEUR, graine=GRAINE, avant=avant, secondes=time.time() - t0, **r), open(f"{OUT}/{n}.json", "w"), indent=1)
print(f"{n} | meilleure val {r['meilleure_val']:.3f} au pas {r['pas_meilleur']} | test {r['test']:.3f} cm FINI", flush=True)
