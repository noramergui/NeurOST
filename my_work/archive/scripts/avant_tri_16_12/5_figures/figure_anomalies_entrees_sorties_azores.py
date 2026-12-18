"""AÇORES (copie de figure_anomalies_entrees_sorties.py, -> acores_anomalies_entrees_sorties.png). Origine : Apprendre les anomalies : entrées, sorties et RMSE sous la fauchée sur un passage de test (graine 0)
-> my_work/figures/13_apprentissage_anomalies/anomalies_entrees_sorties.png. Lancer depuis la racine : python ... [n° d'exemple, défaut 51 ; « tous » : tous les passages de test -> sous-dossier tous_*/]"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd, torch
R = "/home/nora/projects/NeurOST"; ARG = sys.argv[1] if len(sys.argv) > 1 else "51"; sys.path.append(f"{R}/my_work/scripts/3_entrainement")
import outils_entrainement as E
_, _, te, S = E.jeux_anomalies("acores")      # exemples de test et échelle de normalisation
m = E.modele("ssh"); m.load_state_dict(torch.load(f"{R}/my_work/runs/experience_anomalies_azores/poids_anomalies_azo_g0.pt")); m.eval()
TOUS = ARG == "tous"; NUMS = range(1, len(te) + 1) if TOUS else [int(ARG)]
import os; DOS = f"{R}/my_work/figures/13_apprentissage_anomalies/tous_acores"; os.makedirs(DOS, exist_ok=True) if TOUS else None
for NUM in NUMS:
    i = NUM - 1
    rn, c, rk = te.brut(i); x, y = te[i]; cp = y[E.J][: len(c)]
    with torch.no_grad(): pred = E.interpolate_values(m(x[None].cuda())[:, E.J], cp[None, :, :2].cuda())[0].cpu().numpy() * S
    ref, karin = te.rc[i, :len(c)], c[:, 2]; px, py = cp[:, 0].numpy(), cp[:, 1].numpy()
    li, co = np.nonzero(te.ds.entrees[i]); v = lambda z: f"{z:.2f}".replace(".", ","); rms = lambda e: 100 * np.sqrt(np.nanmean(e ** 2))
    def img(val, ix, iy):
        I = np.full((128, 128), np.nan); I[np.rint(iy).astype(int), np.rint(ix).astype(int)] = val; return I
    date = str(te.ds.meta.t_debut.iat[i])[:10]; q = .05
    plt.rcParams.update({"font.size": 14, "axes.titleweight": "bold", "axes.titlecolor": "#0B3954"})
    fig, ax = plt.subplots(2, 4, figsize=(19.5, 13.5), layout="constrained"); ax[0, 3].axis("off")
    med = np.nanmedian(karin); qs = np.nanpercentile(np.abs(karin - med), 98)   # SSH : médiane de KaRIn retirée, même échelle pour les trois cartes
    P = [(ax[0, 0], "ENTRÉE : nadir − référence\n(sur la trace)", img(rn[li, co], co, li), "PuOr_r", q, f"RMS {v(rms(rn[li, co]))} cm"),
         (ax[0, 1], "CIBLE : KaRIn − référence\n(ce que la référence rate)", img(rk, px, py), "PuOr_r", q, f"RMS {v(rms(rk))} cm"),
         (ax[0, 2], "SORTIE du réseau :\nanomalie prédite", img(pred, px, py), "PuOr_r", q, f"RMS {v(rms(pred))} cm"),
         (ax[1, 0], "VÉRITÉ : SSH KaRIn\n(ce que le réseau doit retrouver)", img(karin - med, px, py), "RdBu_r", qs, None),
         (ax[1, 1], "SSH de la référence", img(ref - med, px, py), "RdBu_r", qs, f"RMSE {v(rms(ref - karin))} cm"),
         (ax[1, 2], "SSH après fine-tuning\n(référence + anomalie prédite)", img(ref + pred - med, px, py), "RdBu_r", qs, f"RMSE {v(rms(ref + pred - karin))} cm"),
         (ax[1, 3], "Différence d'erreur absolue\n(bleu : correction meilleure)", img(np.abs(ref + pred - karin) - np.abs(ref - karin), px, py), "RdBu_r", .025, None)]
    for a, t, I, cm, lim, txt in P:
        im = a.imshow(I, cmap=cm, vmin=-lim, vmax=lim); a.plot(co, li, ".", color="#333333", ms=1.5)
        a.set_title(t, loc="left", fontsize=14); a.set_xticks([]); a.set_yticks([])
        a.set_xlim(px.min() - 8, px.max() + 8); a.set_ylim(py.max() + 3, py.min() - 3)
        if txt: a.text(.03, .02, txt, transform=a.transAxes, fontsize=16, weight="bold", bbox=dict(fc="white", ec="#9AA7AF"))
        if a in (ax[0, 2], ax[1, 3]): fig.colorbar(im, ax=a, shrink=.75, extend="both", label="m")
        if a is ax[1, 2]: fig.colorbar(im, ax=a, shrink=.75, extend="both", label="SSH (m)")
    fig.suptitle(f"Apprendre les anomalies · Açores · passage du {date} (test n° {NUM}) · points gris : trace nadir · graine 0\nSSH : médiane de KaRIn retirée · RMSE par rapport à KaRIn",
                 x=.01, ha="left", fontsize=14, color="#4F5F6A")
    fig.savefig(f"{DOS}/{NUM:03d}_{date}.png" if TOUS else f"{R}/my_work/figures/13_apprentissage_anomalies/acores_anomalies_entrees_sorties.png", dpi=150); plt.close(fig)
    print(NUM, date, "ref", rms(ref - karin), "corr", rms(ref + pred - karin))
