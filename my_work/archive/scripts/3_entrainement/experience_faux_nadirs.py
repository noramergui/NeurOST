"""Faux nadirs : une bande KaRIn d'une case sert de nadir, le réseau prédit toute la fauchée d'un coup (Gulf Stream, multi patch).

1 fois sur 2 : vrai nadir -> toute la fauchée (= fine-tuning direct). 1 fois sur 2 : faux nadir = cases KaRIn à moins de 3,75 km d'une
ligne à distance d0 (uniforme 10-60 km, côté au hasard) ; vrai nadir retiré ; cible = cases à moins de 70 km de cette ligne, sauf l'entrée.
(Si le faux nadir a moins de 75 cases, on garde le vrai nadir.)  F1 : tel quel ; F2 : + bruit blanc gaussien d'écart type SIGMA (m).
Autres réglages : experience_proche_en_proche.py P1 (lr 3e-5, batch 4, 10 000 pas max, patience 1500, min_delta 0,02 cm).
Val/test : vrai nadir seulement.
Usage (racine) : python -u my_work/scripts/3_entrainement/experience_faux_nadirs.py <F1|F2|bruit> <graine> [sigma_m] [essai]
Sorties : my_work/runs/experience_faux_nadirs/{F}_g{g}.json, poids_..pt, test_..parquet
"""
import json, os, sys, time
A = sys.argv[1:]; ESSAI = "essai" in A; A = [a for a in A if a != "essai"]
MODE, GRAINE, SIGMA = A[0], int(A[1]), float(A[2]) if len(A) > 2 else 0.
sys.argv = ["x", "P1", "0"]
sys.path += [*["/home/nora/projects/NeurOST/my_work/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
import numpy as np, pandas as pd, torch
from multiprocessing import Pool
import experience_proche_en_proche as P
from torch.utils.data import DataLoader, Dataset
E, J, STD, N = P.E, P.J, P.STD, P.N
OUT = f"{P.R}/my_work/runs/experience_faux_nadirs"; os.makedirs(OUT, exist_ok=True)
F0 = 3.75


def signees(a):
    import xarray as xr
    from scipy.spatial import cKDTree
    f, (lon0, lat0), xy = a
    with xr.open_dataset(f) as ds: lo, la, ctd = ds.longitude.values, ds.latitude.values, ds.cross_track_distance.values
    ctd = np.broadcast_to(ctd, la.shape); lo = (lo - lon0 + 180) % 360 - 180
    ok = np.isfinite(la) & (np.abs(la - lat0) < 8) & (np.abs(lo) < 10)
    x, y, _ = P.ll2xyz(la[ok], lo[ok], 0, lat0, 0, 0, P.transformer_ll2xyz)
    d, i = cKDTree(np.c_[x, y]).query(xy)
    return ctd[ok][i], d.max()


class Signe(Dataset):
    def __init__(self, ds, quoi, cache):
        self.ds = ds
        if not os.path.exists(cache):
            t = []
            for i in range(len(ds)):
                c = ds.cibles[i]; c = c[(c != 0).any(axis=1)]
                g = P.GR[quoi][0 if quoi == "f23" else int(ds.meta.feuille.iat[i])][63:65, 63:65]
                t.append((ds.meta.fichier.iat[i], (g[..., 0].mean(), g[..., 1].mean()), c[:, :2]))
            with Pool(16) as p: res = p.map(signees, t, chunksize=8)
            assert max(r[1] for r in res) < 5000
            M = np.full((len(ds), ds.cibles.shape[1]), np.nan, np.float32)
            for i, r in enumerate(res): M[i, :len(r[0])] = r[0]
            np.save(cache, M)
        self.s = np.load(cache); assert len(self.s) == len(ds)
    def __len__(self): return len(self.ds)
    def __getitem__(self, i):
        x, y = self.ds[i]
        return x, y[J], torch.from_numpy(np.nan_to_num(self.s[i], nan=1e6))


def construire(x, c, s, gen=None, sigma=0.):
    """Remplace, pour une moitié des exemples, le nadir par un faux nadir. Renvoie x, masque de cible, indicateur."""
    reel = (c[..., 2] != 0) & (s.abs() < 1e5); cible = reel.clone(); x = x.clone(); faux = torch.zeros(len(x), dtype=torch.bool, device=x.device)
    ic = P.cases(c)
    for i in range(len(x)):
        if torch.rand(1).item() < .5: continue
        d0 = (10 + 50 * torch.rand(1).item()) * (1 if torch.rand(1).item() < .5 else -1)
        e = reel[i] & ((s[i] - d0).abs() < F0)
        if e.sum() < 75: continue
        img = torch.zeros(N * N, device=x.device); v = c[i, e, 2]
        img[ic[i, e]] = v + sigma / STD * torch.randn_like(v)
        x[i, J, 0] = img.reshape(N, N); faux[i] = True
        cible[i] = reel[i] & ((s[i] - d0).abs() < 70) & ~e
    return x, cible, faux


def evaluer(model, dl, detail=False):
    model.eval(); a = [0., 0]; L = []; e0 = 0
    with torch.no_grad():
        for x, c, s in dl:
            x, c, s = x.cuda(), c.cuda(), s.cuda(); ok = c[..., 2] != 0; v = P.predire(model, x, c)
            a[0] += (((v - c[..., 2])**2) * ok).sum().item(); a[1] += ok.sum().item()
            if detail:
                e, p = torch.nonzero(ok, as_tuple=True)
                L.append(pd.DataFrame(dict(exemple=(e + e0 + 1).cpu(), dist=s[e, p].abs().cpu(), swot=c[e, p, 2].cpu() * STD + .074, pred=v[e, p].cpu() * STD + .074)))
            e0 += len(x)
    r = 100 * STD * np.sqrt(a[0] / a[1])
    return (r, pd.concat(L)) if detail else r


def bruit(tr):
    """Rugosité le long de la trace : variance des différences secondes (moyennes par ligne d'image), nadir contre bandes KaRIn."""
    def var2(ic, v):
        lig = ic // N; n = np.bincount(lig, minlength=N); m = np.where(n > 0, np.bincount(lig, v, N) / np.maximum(n, 1), np.nan)
        d = m[2:] - 2 * m[1:-1] + m[:-2]; d = d[np.isfinite(d)]; return (d**2).sum(), len(d)
    R = {}
    for i in range(len(tr)):
        x, c, s = tr[i]; im = x[J, 0].numpy().reshape(-1); k = np.flatnonzero(im)
        L = [("nadir", k, im[k])]; ic = P.cases(c).numpy(); ok = (c[:, 2] != 0).numpy()
        for d0 in (12, 20, 30, 45, -12, -20, -30, -45):
            e = ok & (np.abs(s.numpy() - d0) < F0)
            if e.sum() >= 75: L.append((f"{abs(d0)} km", ic[e], c[e, 2].numpy()))
        if len(L) < 9: continue                                      # mêmes exemples pour toutes les bandes
        for n, k, v in L:
            a, b = var2(k, v * STD); r = R.setdefault(n, []); r.append((a, b))
    t = {n: np.array(v).sum(0) for n, v in R.items()}; V = {n: a / b for n, (a, b) in t.items()}
    med = {n: np.median([a / b for a, b in v if b]) for n, v in R.items()}
    print("exemples", len(R["nadir"])); print("rugosité (cm, racine de la variance des diff. secondes)", {n: round(100 * np.sqrt(v), 2) for n, v in V.items()})
    for nom, W in (("moyenne", V), ("médiane", med)):
        for n in ("12 km", "20 km", "30 km", "45 km"):
            e = (W["nadir"] - W[n]) / 6; print(nom, "bruit supplémentaire du nadir / bande", n, round(100 * np.sign(e) * np.sqrt(abs(e)), 2), "cm")


if __name__ == "__main__":
    train, dlv, dlt = E.donnees(True)
    tr = Signe(train["B"], "pavage", f"{OUT}/signe_train.npy")
    if MODE == "bruit": bruit(tr); sys.exit()
    va, te = Signe(dlv.dataset, "f23", f"{OUT}/signe_val.npy"), Signe(dlt.dataset, "f23", f"{OUT}/signe_test.npy")
    dl = DataLoader(tr, batch_size=4, shuffle=True, num_workers=4); dlv, dlt = [DataLoader(d, batch_size=8, num_workers=4) for d in (va, te)]
    torch.manual_seed(GRAINE); model = E.modele("ssh_sst"); opt = torch.optim.Adam(model.parameters(), lr=E.LR)
    if ESSAI:
        x, c, s = next(iter(dl)); z, cb, f = construire(x, c, s)
        for i in range(4): print("faux" if f[i] else "vrai", "entrée", (z[i, J, 0] != 0).sum().item(), "cases (nadir:", (x[i, J, 0] != 0).sum().item(), ") cible", cb[i].sum().item(),
                                 "fuite (cases d'entrée dans la cible)", (z[i, J, 0].reshape(-1)[P.cases(c)[i][cb[i]]] != 0).sum().item())
    npas, tous = (50, 25) if ESSAI else (10000, 100)
    h = [evaluer(model, dlv)]; best = ref = h[0]; pref = pasb = 0; meill = {k: v.clone() for k, v in model.state_dict().items()}
    print("avant", h, flush=True); t0 = time.time(); pas, cumul, losses, nf, fini = 0, 0., [], 0, False
    E.mode_entrainement(model)
    while not fini:
        for x, c, s in dl:
            x, cible, f = construire(x.cuda(), (c := c.cuda()), s.cuda(), sigma=SIGMA if MODE == "F2" else 0.); nf += f.sum().item()
            opt.zero_grad(); v = P.predire(model, x, c)
            loss = (((v - c[..., 2])**2) * cible).sum() / cible.sum().clamp(min=1); loss.backward(); opt.step(); cumul += loss.item(); pas += 1
            if pas % tous == 0:
                losses.append(cumul / tous); cumul = 0.; r = evaluer(model, dlv); h.append(r)
                print(f"pas {pas} loss {losses[-1]:.3f} val {r:.2f} faux {nf/pas/4:.2f} ({time.time()-t0:.0f} s)", flush=True)
                if r < best: best, pasb = r, pas; meill = {k: w.clone() for k, w in model.state_dict().items()}
                if r < ref - .02: ref, pref = r, pas
                E.mode_entrainement(model)
                if pas >= npas or pas - pref >= 1500: fini = True; break
    model.load_state_dict(meill); rt, det = evaluer(model, dlt, True); print("TEST", rt, "meilleur pas", pasb, "val", best, flush=True)
    if not ESSAI:
        n = f"{MODE}_g{GRAINE}"; torch.save(meill, f"{OUT}/poids_{n}.pt"); det.to_parquet(f"{OUT}/test_{n}.parquet")
        json.dump(dict(loss=losses, val=h, pas_meilleur=pasb, meilleure_val=best, pas_total=pas, test=rt, sigma=SIGMA, secondes=time.time()-t0), open(f"{OUT}/{n}.json", "w"), indent=1)
    print("FINI", flush=True)
