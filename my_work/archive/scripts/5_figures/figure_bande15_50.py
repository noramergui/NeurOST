"""Récap de l'entraînement sur la bande 15-50 km (experience_sst_bande.py) -> my_work/figures/3_fine_tuning_sst_30j/bande15_50_recap.png
A : points KaRIn gardés / retirés sur un exemple de test. B : erreur de test, toute la fauchée et bande. C : erreur selon la distance au nadir.
Gulf Stream, multi patch, SST 30 j, graine 0, 96 passages de test. Lancer depuis la racine du projet."""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, torch
R = "/home/nora/projects/NeurOST/my_work"; sys.argv = sys.argv[:1]; sys.path += [*[f"{R}/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
import experience_sst as E
v = lambda x: f"{x:.2f}".replace(".", ","); ACT, BAN = "#257de0", "#E07A1F"
plt.rcParams.update({"font.size": 14, "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlecolor": "#0B3954", "axes.axisbelow": True})
_, _, dlt = E.donnees(True); te = dlt.dataset                         # test complet
dist = np.load(f"{R}/runs/experience_proche_en_proche/distances_test.npy"); assert len(dist) == len(te)
B = [8, 15, 25, 35, 50, 64]; LAB = ["8–15", "15–25", "25–35", "35–50", "50–64"]
m = E.modele("ssh_sst"); P = {}
for n, f in (("actuel", f"{R}/runs/experience_sst/poids_ssh_sst_B.pt"), ("bande", f"{R}/runs/experience_sst_bande/poids_bande15_50_g0.pt")):
    m.load_state_dict(torch.load(f)); m.eval(); e2, dd = [], []
    with torch.no_grad():
        for i in range(len(te)):
            x, y = te[i]; c = y[E.J][y[E.J, :, 2] != 0].cuda(); w = E.interpolate_values(m(x[None].cuda())[:, E.J], c[None, :, :2])[0]
            e2.append(((w - c[:, 2]) * E.STD_SSH * 100).cpu().numpy() ** 2); dd.append(dist[i, :len(c)])
    P[n] = (np.concatenate(e2), np.concatenate(dd))
e, d = P["actuel"]; assert np.isfinite(d).all()
fig = plt.figure(figsize=(18, 6.2), layout="constrained"); g = fig.add_gridspec(1, 3, width_ratios=[.8, 1, 1.25])
# A : un exemple
a = fig.add_subplot(g[0]); x, y = te[48]; c = y[E.J][y[E.J, :, 2] != 0].numpy(); k = (dist[48, :len(c)] > 15) & (dist[48, :len(c)] <= 50)
a.scatter(c[~k, 0], c[~k, 1], s=3, color="#C9CFD4", label="retirés (29,5 % des points)"); a.scatter(c[k, 0], c[k, 1], s=3, color=BAN, label="gardés : 15–50 km")
nad = np.argwhere(x[E.J, 0].numpy() != 0); a.plot(nad[:, 1], nad[:, 0], "k.", ms=2, label="trace nadir (entrée)")
a.set_xlim(0, 127); a.set_ylim(127, 0); a.set_aspect(1); a.set_xticks([]); a.set_yticks([]); a.set_title("Cible KaRIn d'un passage", loc="left"); a.legend(loc="lower left", fontsize=11, markerscale=4, frameon=True)
# B : erreur de test
b = fig.add_subplot(g[1]); r = json.load(open(f"{R}/runs/experience_sst_bande/bande15_50_g0.json")); q = r["modele_actuel"]
for j, (t, k0, k1) in enumerate((("Toute la fauchée", "test_complet", "test_complet"), ("Bande 15–50 km", "test_bande", "test_bande"))):
    for o, (val, col, lab) in enumerate(((q[k0], ACT, "Modèle actuel (toute la fauchée)"), (r[k1], BAN, "Entraîné sur la bande 15–50 km"))):
        b.bar(j + (o - .5) * .38, val, .36, color=col, label=lab if j == 0 else None); b.text(j + (o - .5) * .38, val + .08, v(val), ha="center", fontsize=14, weight="bold")
b.set_xticks([0, 1], ["Erreur sur\ntoute la fauchée", "Erreur sur\nla bande 15–50 km"]); b.set_ylim(0, 8.3); b.set_ylabel("Erreur sur le test (cm)"); b.legend(frameon=False, fontsize=12, loc="upper right"); b.set_title("Erreur sur le test", loc="left"); b.grid(axis="y", color="#E4E9EC")
# C : selon la distance
c3 = fig.add_subplot(g[2]); c3.axvspan(.5, 3.5, color=BAN, alpha=.08)
for n, col, lab in (("actuel", ACT, "Modèle actuel"), ("bande", BAN, "Entraîné sur 15–50 km")):
    e2, dd = P[n]; i = np.digitize(dd, B) - 1; y_ = [np.sqrt(e2[i == j].mean()) for j in range(5)]; c3.plot(range(5), y_, "-o", color=col, lw=2.5, ms=8, label=lab); print(n, np.round(y_, 2))
c3.text(2, 3.4, "bande d'entraînement", ha="center", color=BAN, fontsize=12); c3.set_xticks(range(5), LAB); c3.set_xlabel("Distance à la trace nadir (km)"); c3.set_ylabel("RMSE (cm)"); c3.set_ylim(3); c3.legend(frameon=False); c3.set_title("Erreur selon la distance", loc="left"); c3.grid(axis="y", color="#E4E9EC")
fig.suptitle("Retirer les bords de la fauchée à l'entraînement · Gulf Stream, multi patch, SST 30 j, graine 0, 96 passages de test", x=.01, ha="left", fontsize=14, color="#4F5F6A")
fig.savefig(f"{R}/figures/3_fine_tuning_sst_30j/bande15_50_recap.png", dpi=170)
