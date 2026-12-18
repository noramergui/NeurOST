"""Prédire la fauchée KaRIn de proche en proche : chaque bande sert de nadir pour prédire la suivante (Gulf Stream, multi patch).

6 paires de bandes selon |distance au nadir| : 0-15, 15-25, 25-35, 35-45, 45-55, 55-70 km. Un seul réseau. Étape k : entrée =
nadir (ssh_corr) + bandes 1..k-1 au jour 15 (cases de 7,5 km ; le nadir garde la priorité) + SST 30 jours ; loss = bande k.
  P1 : bandes précédentes = vraies bandes KaRIn.
  P2 : vraies jusqu'au pas 1000, puis part d'exemples avec bandes PRÉDITES par le réseau croissant de 0 à 100 % au pas 3000.
Reste identique à experience_sst.py (multi patch B) : poids d'origine SSH + SST, lr 3e-5, batch 4, dropout actif, BatchNorm figées.
Arrêt : 10 000 pas au plus, patience 1500 pas sans gain > 0,02 cm sur la val de proche en proche (P2 : pas avant 4500).
Val/test : seul le nadir est réel, toutes les bandes sont prédites (« roulé »). Aussi, pour mesurer l'accumulation : vraies bandes (« guidé »).
Limite : une bande prédite n'est remplie qu'aux cases où KaRIn a une mesure (géométrie seulement, pas les valeurs).
Usage (racine du projet) :  python -u my_work/scripts/3_entrainement/experience_proche_en_proche.py <P1|P2> <graine> [essai]
Sorties : my_work/runs/experience_proche_en_proche/{P}_g{g}.json, poids_{P}_g{g}.pt, test_{P}_g{g}.parquet
"""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd, torch, xarray as xr
from scipy.spatial import cKDTree
from torch.utils.data import DataLoader, Dataset

MODE, GRAINE, ESSAI = sys.argv[1], int(sys.argv[2]), len(sys.argv) > 3
sys.argv = sys.argv[:1]                                       # experience_sst lit sys.argv[2] : SST 30 jours
sys.path += ["/home/nora/projects/NeurOST", *["/home/nora/projects/NeurOST/my_work/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
import experience_sst as E
from src.interp_utils import ll2xyz, transformer_ll2xyz
from src.pytorch_losses import interpolate_values

R, J, N, L, STD = E.RACINE, E.J, 128, 960e3, E.STD_SSH
OUT = f"{R}/my_work/runs/experience_proche_en_proche"; os.makedirs(OUT, exist_ok=True)
BORNES = np.array([0, 15, 25, 35, 45, 55, 70]); NB = len(BORNES) - 1
GR = {"pavage": np.load(f"{E.D}/coord_grids_GS_pavage.npy"), "f23": np.load(f"{R}/input_data/coord_grids_gulfstream.npy")[23:24]}


def distances(a):
    """|cross_track_distance| (km) du pixel L3 le plus proche de chaque point (x, y) du patch."""
    fichier, centre, xy = a
    lon0, lat0 = centre
    with xr.open_dataset(fichier) as ds:
        lo, la, ctd = ds.longitude.values, ds.latitude.values, ds.cross_track_distance.values
    ctd = np.broadcast_to(ctd, la.shape)
    lo = (lo - lon0 + 180) % 360 - 180
    ok = np.isfinite(la) & (np.abs(la - lat0) < 8) & (np.abs(lo) < 10)
    x, y, _ = ll2xyz(la[ok], lo[ok], 0, lat0, 0, 0, transformer_ll2xyz)
    d, i = cKDTree(np.c_[x, y]).query(xy)
    return np.abs(ctd[ok][i]), d.max()


class AvecBandes(Dataset):
    def __init__(self, ds, quoi, cache):
        self.ds = ds
        if not os.path.exists(cache):
            t = []
            for i in range(len(ds)):
                c = ds.cibles[i]; c = c[(c != 0).any(axis=1)]
                r = 0 if quoi == "f23" else int(ds.meta.feuille.iat[i])
                g = GR[quoi][r][63:65, 63:65]
                t.append((ds.meta.fichier.iat[i], (g[..., 0].mean(), g[..., 1].mean()), c[:, :2]))
            with Pool(16) as p: res = p.map(distances, t, chunksize=8)
            assert max(r[1] for r in res) < 5000, "point loin de la fauchée"
            M = np.full((len(ds), ds.cibles.shape[1]), np.nan, np.float32)
            for i, r in enumerate(res): M[i, :len(r[0])] = r[0]
            np.save(cache, M)
        self.dist = np.load(cache); assert len(self.dist) == len(ds)
    def __len__(self): return len(self.ds)
    def __getitem__(self, i):
        x, y = self.ds[i]
        d = self.dist[i]
        b = np.where(np.isfinite(d), np.digitize(np.nan_to_num(d), BORNES), 0)       # bande 1..6, 0 = remplissage
        return x, y[J], torch.from_numpy(np.minimum(b, NB)), torch.from_numpy(d)


def cases(c):
    """Indice plat de la case 128 x 128 de chaque point (pixel fractionnaire (n-1) -> case de 7,5 km)."""
    col = torch.floor(c[..., 0] * N / (N - 1)).long().clamp(0, N - 1)
    lig = torch.floor(c[..., 1] * N / (N - 1)).long().clamp(0, N - 1)
    return lig * N + col


def remplir(x, c, b, masque, val):
    """x (B,30,2,N,N) avec, au jour 15 canal 0, `val` aux cases des points de `masque`, sauf cases nadir."""
    x = x.clone(); img = x[:, J, 0].reshape(len(x), -1).clone(); ic = cases(c)
    e, p = torch.nonzero(masque & (img.gather(1, ic) == 0), as_tuple=True)
    img[e, ic[e, p]] = val[e, p]
    x[:, J, 0] = img.reshape(len(x), N, N)
    return x


def predire(model, x, c): return interpolate_values(model(x)[:, J], c[..., :2])


def roule(model, x, c, b, jusqu_a=NB, guide=False):
    """Valeurs prédites (B, P) bande par bande ; guide=True : bandes précédentes vraies."""
    v = torch.zeros_like(c[..., 2]); reel = (c[..., 2] != 0)
    for k in range(1, jusqu_a + 1):
        src = c[..., 2] if guide else v
        p = predire(model, remplir(x, c, b, reel & (b > 0) & (b < k), src), c)
        v = torch.where(b == k, p, v)
    return v


def evaluer(model, dl, detail=False):
    model.eval(); s = {}; lignes = []; e0 = 0
    with torch.no_grad():
        for x, c, b, d in dl:
            x, c, b = x.cuda(), c.cuda(), b.cuda(); ok = (c[..., 2] != 0) & (b > 0)
            for n, g in (("roule", False), ("guide", True)):
                v = roule(model, x, c, b, guide=g); a = s.setdefault(n, [0., 0]); a[0] += (((v - c[..., 2])**2) * ok).sum().item(); a[1] += ok.sum().item()
                if detail:
                    if n == "roule": vr = v
                    else:
                        e, p = torch.nonzero(ok, as_tuple=True)
                        lignes.append(pd.DataFrame(dict(exemple=(e + e0 + 1).cpu(), xp=c[e, p, 0].cpu(), yp=c[e, p, 1].cpu(), bande=b[e, p].cpu(),
                            dist=d.cuda()[e, p].cpu(), swot=c[e, p, 2].cpu() * STD + .074, roule=vr[e, p].cpu() * STD + .074, guide=v[e, p].cpu() * STD + .074)))
            e0 += len(x)
    r = {n: 100 * STD * np.sqrt(a / k) for n, (a, k) in s.items()}
    return (r, pd.concat(lignes)) if detail else r


if __name__ == "__main__":
    train, dlv, dlt = E.donnees(True)
    t = lambda ds, q, n: AvecBandes(ds, q, f"{OUT}/distances_{n}.npy")
    tr, va, te = t(train["B"], "pavage", "train"), t(dlv.dataset, "f23", "val"), t(dlt.dataset, "f23", "test")
    dl = DataLoader(tr, batch_size=E.BATCH, shuffle=True, num_workers=4)
    dlv, dlt = [DataLoader(d, batch_size=8, num_workers=4) for d in (va, te)]
    print({n: (len(d), np.bincount(np.digitize(d.dist[np.isfinite(d.dist)], BORNES)).tolist()) for n, d in (("train", tr), ("val", va), ("test", te))}, flush=True)
    torch.manual_seed(GRAINE); model = E.modele("ssh_sst"); opt = torch.optim.Adam(model.parameters(), lr=E.LR)
    if ESSAI:                                                  # vérifications : nadir -> case, bandes injectées au bon endroit
        x, c, b, d = next(iter(dl)); z = remplir(x, c, b, (c[..., 2] != 0) & (b > 0), c[..., 2])
        ic = cases(c)
        for i in range(2):
            ok = (c[i, :, 2] != 0) & (b[i] > 0); nad = x[i, J, 0].reshape(-1) != 0
            u = len(torch.unique(ic[i][ok])); img = z[i, J, 0].reshape(-1)
            libre = ok & ~nad[ic[i]]
            print("points", ok.sum().item(), "cases uniques", u, "cases nadir", nad.sum().item(), "cases nadir aussi KaRIn", nad[ic[i][ok]].sum().item(),
                  "injection exacte", torch.equal(img[ic[i][libre]], c[i, libre, 2]), "| nadir intact", torch.equal(img[nad], x[i, J, 0].reshape(-1)[nad]))
    npas, pmin = (50 if ESSAI else 10000), (4500 if MODE == "P2" else 0)
    h = [evaluer(model, dlv)]; best = h[0]["roule"]; meill = {k: v.clone() for k, v in model.state_dict().items()}; ref, pref = best, 0
    print("avant", h[0], flush=True); t0 = time.time(); pas, cumul, losses, pasb = 0, 0., [], 0; fini = False
    E.mode_entrainement(model)
    while not fini:
        for x, c, b, d in dl:
            x, c, b = x.cuda(), c.cuda(), b.cuda(); reel = c[..., 2] != 0
            k = torch.randint(1, NB + 1, (len(x),), device="cuda")
            src = c[..., 2].clone()
            part = np.clip((pas - 1000) / 2000, 0, 1) if MODE == "P2" else 0.
            pr = torch.rand(len(x), device="cuda") < part
            if pr.any() and (k[pr] > 1).any():
                model.eval()
                with torch.no_grad(): vp = roule(model, x[pr], c[pr], b[pr], jusqu_a=int(k[pr].max()) - 1)
                src[pr] = vp; E.mode_entrainement(model)
            xe = remplir(x, c, b, reel & (b > 0) & (b < k[:, None]), src)
            cible = reel & (b == k[:, None])
            opt.zero_grad(); v = predire(model, xe, c)
            loss = (((v - c[..., 2])**2) * cible).sum() / cible.sum().clamp(min=1)
            loss.backward(); opt.step(); cumul += loss.item(); pas += 1
            if pas % (25 if ESSAI else 100) == 0:
                losses.append(cumul / (25 if ESSAI else 100)); cumul = 0.; r = evaluer(model, dlv); h.append(r)
                print(f"pas {pas} part prédite {part:.2f} loss {losses[-1]:.3f} val roulé {r['roule']:.2f} guidé {r['guide']:.2f} ({time.time()-t0:.0f} s)", flush=True)
                if r["roule"] < best: best, pasb = r["roule"], pas; meill = {kk: w.clone() for kk, w in model.state_dict().items()}
                if r["roule"] < ref - .02: ref, pref = r["roule"], pas
                E.mode_entrainement(model)
                if pas >= npas or (pas - pref >= 1500 and pas >= pmin): fini = True; break
    model.load_state_dict(meill); rt, det = evaluer(model, dlt, detail=True)
    print("TEST", rt, "meilleur pas", pasb, flush=True)
    if not ESSAI:
        n = f"{MODE}_g{GRAINE}"; torch.save(meill, f"{OUT}/poids_{n}.pt"); det.to_parquet(f"{OUT}/test_{n}.parquet")
        json.dump(dict(loss=losses, val=h, pas_meilleur=pasb, meilleure_val=best, pas_total=pas, test=rt, secondes=time.time()-t0), open(f"{OUT}/{n}.json", "w"), indent=1)
    print("FINI", flush=True)
