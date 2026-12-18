"""Graphiques des deux decks en images PNG (Keynote n'affiche pas les graphiques natifs générés par pptxgenjs).

Lancer depuis la racine du projet :  python my_work/presentations/make_charts.py
Chaque image est dessinée à la taille de son emplacement dans la slide (pouces × 200 dpi).
"""
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

P = "/home/nora/projects/NeurOST/my_work/presentations"
E = f"{P}/entrainement"
TEAL, NAVY, ORANGE, REF, GREY, INK = "#087E8B", "#0B3954", "#E07A1F", "#8AA3B5", "#5C6B73", "#1B2631"
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY, "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY,
                     "axes.titlecolor": NAVY, "axes.titlesize": 14, "axes.titleweight": "bold",
                     "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#DDE4E9", "grid.linewidth": 0.6,
                     "legend.frameon": False, "legend.fontsize": 11, "axes.axisbelow": True})
fr = lambda v: f"{v:.2f}".replace(".", ",")


def sauver(fig, nom):
    fig.savefig(nom, dpi=200)
    plt.close(fig)
    print("écrit", nom)


def lire_run(f):
    txt = open(f"{E}/runs/{f}").read()
    ep = re.findall(r"époque\s+(\d+)\s+loss train ([\d.]+)\s+RMSE val ([\d.]+)", txt)
    best = re.search(r"meilleure époque : (\d+), RMSE val ([\d.]+) cm \(avant : ([\d.]+) cm\)", txt)
    return dict(loss=[float(e[1]) for e in ep], val=[float(e[2]) for e in ep],
                best_ep=int(best[1]), best=float(best[2]), avant=float(best[3]))


def ligne_ref(ax, v, txt, x):
    ax.axhline(v, color=REF, ls="--", lw=1.2)
    ax.text(x, v, f"  {txt} : {fr(v)} cm", va="bottom", ha="left", fontsize=11, color=GREY)


# ---------- deck 2 : fine-tuning ----------
run2, run1 = lire_run("run2_avec_dropout.txt"), lire_run("run1_sans_dropout.txt")
ep = np.arange(1, len(run2["val"]) + 1)

# ---------- étude des hyperparamètres (my_work/scripts/tester_hyperparametres.py, 3 graines) ----------
HP = json.load(open(f"{E}/runs/hyperparametres.json"))
COULEURS = [TEAL, ORANGE, NAVY]


def graph_hp(groupe, titre, nom_fichier, ylim, taille=(6.6, 4.9)):
    # Une courbe par réglage : moyenne des 3 graines, bande = min-max des graines. Le réglage retenu en teal.
    noms = list(dict.fromkeys(r["nom"] for r in HP if r["groupe"] == groupe))
    noms.sort(key=lambda s: "retenu" not in s)                       # le réglage retenu en premier (teal)
    fig, ax = plt.subplots(figsize=taille, constrained_layout=True)
    for nom, col in zip(noms, COULEURS):
        v = np.array([r["rmse_val"] for r in HP if r["groupe"] == groupe and r["nom"] == nom])
        e = np.arange(v.shape[1])
        ax.fill_between(e, v.min(0), v.max(0), color=col, alpha=0.18, lw=0)
        ax.plot(e, v.mean(0), "-", color=col, lw=2.4 if "retenu" in nom else 1.8, label=nom)
    ligne_ref(ax, HP[0]["rmse_val"][0], "avant", 0.5)
    ax.set(title=titre, xlabel="époque", ylim=ylim, xlim=(0, 30))
    ax.legend(loc="upper right")
    sauver(fig, f"{E}/figures/{nom_fichier}")


graph_hp("batchnorm", "RMSE validation (cm), 3 graines", "graph_batchnorm.png", (11.5, 18.5))
graph_hp("lr", "RMSE validation (cm), 3 graines", "graph_hp_lr.png", (11.5, 14.5))
graph_hp("batch", "RMSE validation (cm), 3 graines", "graph_hp_batch.png", (11.5, 14.5))
graph_hp("dropout", "RMSE validation (cm), 3 graines", "graph_hp_dropout.png", (11.5, 14.5))
graph_hp("gel", "RMSE validation (cm), 3 graines", "graph_hp_gel.png", (11.5, 14.5))

# courbes du run principal : loss train + RMSE val
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.1, 4.3), constrained_layout=True)
a1.plot(ep, run2["loss"], "o-", color=NAVY, ms=4)
a1.set(title="Loss d'entraînement (normalisée)", xlabel="époque")
a2.plot(ep, run2["val"], "o-", color=TEAL, ms=4, lw=2)
ligne_ref(a2, run2["avant"], "avant", 1)
a2.plot(run2["best_ep"], run2["best"], "o", ms=11, mfc="none", mec=TEAL, mew=2)
a2.annotate(f"meilleure : {fr(run2['best'])} cm (ép. {run2['best_ep']})", (run2["best_ep"], run2["best"]),
            xytext=(8, -22), textcoords="offset points", fontsize=11, color=INK, weight="bold")
a2.set(title="RMSE validation (cm)", xlabel="époque", ylim=(11.6, 13.6))
sauver(fig, f"{E}/figures/graph_courbes.png")

# avec / sans dropout
fig, ax = plt.subplots(figsize=(7.4, 4.9), constrained_layout=True)
ax.plot(ep, run1["val"], "o-", color=ORANGE, ms=4, label="sans dropout (run 1)")
ax.plot(ep, run2["val"], "o-", color=TEAL, ms=4, lw=2.2, label="avec dropout (run 2)")
ligne_ref(ax, run2["avant"], "avant", 1)
ax.set(title="RMSE validation (cm)", xlabel="époque", ylim=(11.6, 14.8))
ax.legend(loc="upper left")
sauver(fig, f"{E}/figures/graph_dropout.png")

# 44 feuilles : RMSE val en fonction des pas
hist = json.load(open(f"{E}/runs/runs_toutes_feuilles_historique.json"))
log = open(f"{E}/runs/log_entrainement_toutes_feuilles.txt").read()
avant_tf = float(re.search(r"RMSE val avant fine-tuning : ([\d.]+)", log)[1])
pas = [0] + [h["pas"] for h in hist]
val = [avant_tf] + [h["rmse_val"] for h in hist]
fig, ax = plt.subplots(figsize=(7.4, 4.9), constrained_layout=True)
ax.plot(pas, val, "o-", color=TEAL, ms=4, lw=2)
ligne_ref(ax, avant_tf, "avant", 0)
for k in range(1, 5):
    ax.axvline(k * 2590, color="#DDE4E9", lw=1)
ax.text(2590, 9.15, " fin époque 1", fontsize=10, color=GREY)
ax.set(title="RMSE validation, 44 feuilles (cm)", xlabel="pas d'apprentissage", ylim=(9.0, 11.0))
sauver(fig, f"{E}/figures/graph_toutes_feuilles.png")

# test : trois modèles
tests = re.findall(r"TEST (.+?)\s+: toutes feuilles ([\d.]+) cm \| feuille 23 \((\d+) ex\.\) ([\d.]+) cm", log)
noms = [t[0].replace("fine-tuné ", "fine-tuné\n") for t in tests]
tout, f23 = [float(t[1]) for t in tests], [float(t[3]) for t in tests]
x = np.arange(len(tests))
fig, ax = plt.subplots(figsize=(7.4, 4.9), constrained_layout=True)
b1 = ax.bar(x - 0.19, tout, 0.36, color=TEAL, label="test, 44 feuilles")
b2 = ax.bar(x + 0.19, f23, 0.36, color=NAVY, label="test, feuille 23 (96 ex.)")
for b in list(b1) + list(b2):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.15, fr(b.get_height()), ha="center", fontsize=11, color=INK)
ax.set(title="RMSE de test (cm)", xticks=x, xticklabels=noms, ylim=(0, 14.5))
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
sauver(fig, f"{E}/figures/graph_test.png")

# ---------- deck 1 : paires ----------
mois = ["07/23", "08/23", "09/23", "10/23", "11/23", "12/23", "01/24", "02/24", "03/24", "04/24", "05/24", "06/24",
        "07/24", "08/24", "09/24", "10/24", "11/24", "12/24", "01/25", "02/25", "03/25", "04/25", "05/25", "06/25"]
nb = [8, 33, 30, 34, 30, 32, 29, 31, 32, 32, 26, 31, 34, 32, 34, 34, 32, 33, 32, 27, 34, 27, 33, 34]
fig, ax = plt.subplots(figsize=(8.5, 4.4), constrained_layout=True)
ax.bar(mois, nb, color=TEAL, width=0.7)
ax.set(title="Passages par mois (boîte Gulf Stream)")
ax.tick_params(axis="x", rotation=90, labelsize=10)
sauver(fig, f"{P}/figures/graph_passages_mois.png")

bornes = [f"{b}–{b + 15}" for b in range(0, 135, 15)]
ecartes, gardes = [16, 16, 34, 29, 28, 0, 0, 0, 0], [0, 0, 0, 0, 0, 16, 49, 48, 435]
fig, ax = plt.subplots(figsize=(5.2, 4.9), constrained_layout=True)
ax.bar(bornes, ecartes, color=REF, label="écartés (< 75)")
ax.bar(bornes, gardes, color=TEAL, label="gardés (≥ 75)")
ax.set(title="Exemples par nb de cases nadir", xlabel="cases nadir sur la feuille 23")
ax.tick_params(axis="x", rotation=90, labelsize=10)
ax.legend(loc="upper left")
sauver(fig, f"{P}/figures/graph_hist_nadir.png")

# ---------- seuil de cases nadir (my_work/scripts/tester_seuil_nadir.py, 44 feuilles, 3 graines) ----------
SN = json.load(open(f"{E}/runs/seuil_nadir.json"))
seuils = sorted({r["seuil"] for r in SN["runs"]})
fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.9), constrained_layout=True, sharex=True)
for ax, cle, titre, col in [(axes[0], "longues", "traces longues (≥ 75 cases)", TEAL),
                            (axes[1], "courtes", "traces courtes (< 75 cases)", ORANGE)]:
    v = np.array([[r["meilleur"][cle] for r in SN["runs"] if r["seuil"] == s] for s in seuils])
    m = v.mean(1)
    ax.errorbar(seuils, m, yerr=[m - v.min(1), v.max(1) - m], fmt="o-", color=col, lw=2, capsize=4)
    ax.axvline(75, color=REF, ls="--", lw=1)
    ax.set(title=titre, xticks=[1, 30, 60, 75, 105, 120])
    ax.tick_params(axis="x", labelsize=10)
    ax.set_ylim(m.mean() - 0.25, m.mean() + 0.25)
    ax.title.set_fontsize(12)
axes[0].set_ylabel("RMSE val (cm)")
fig.supxlabel("seuil de cases nadir pour l'entraînement", fontsize=12, color=GREY)
axes[0].text(76, axes[0].get_ylim()[1] - 0.03, " actuel", color=GREY, fontsize=10, va="top")
sauver(fig, f"{E}/figures/graph_seuil_nadir.png")

# ---------- SSH + SST (my_work/scripts/entrainer_sst.py, 3 modes, même test de 4 048 exemples) ----------
MODES = [("tous", "30 jours"), ("passe", "jours 0 à 15"), ("j15", "jour 15 seul")]
tests_sst, hist_sst, avant_sst = {}, {}, {}
for m, _ in MODES:
    log = open(f"{E}/runs/log_entrainement_sst_{m}.txt").read()
    tests_sst[m] = {t[0].strip(): float(t[1]) for t in re.findall(r"TEST (.+?)\s+: \d+ ex\. ([\d.]+) cm", log)}
    hist_sst[m] = json.load(open(f"{E}/runs/runs_sst_{m}_historique.json"))
    avant_sst[m] = float(re.search(r"RMSE val avant fine-tuning : ([\d.]+)", log)[1])
ssh_orig, ssh_ft = tests_sst["tous"]["SSH seule, NeurOST d'origine"], tests_sst["tous"]["SSH seule, fine-tuné 44 feuilles"]

# Test : par mode de SST, NeurOST d'origine et fine-tuné ; lignes de référence SSH seule.
fig, ax = plt.subplots(figsize=(7.4, 4.9), constrained_layout=True)
x = np.arange(len(MODES))
orig = [tests_sst[m][f"SSH + SST {m}, NeurOST d'origine"] for m, _ in MODES]
ft = [tests_sst[m][f"SSH + SST {m}, fine-tuné"] for m, _ in MODES]
b1 = ax.bar(x - 0.19, orig, 0.36, color=REF, label="SSH + SST, NeurOST d'origine")
b2 = ax.bar(x + 0.19, ft, 0.36, color=TEAL, label="SSH + SST, fine-tuné")
for b in list(b1) + list(b2):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.15, fr(b.get_height()), ha="center", fontsize=11, color=INK)
ax.axhline(ssh_ft, color=ORANGE, ls="--", lw=1.4)
ax.text(2.62, ssh_ft, f"SSH seule fine-tunée\n{fr(ssh_ft)} cm", color=ORANGE, fontsize=10, va="center", ha="left")
ax.set(title="RMSE de test, 44 feuilles (cm)", xticks=x, xticklabels=[f"SST {m}\n({d})" for m, d in MODES],
       ylim=(0, 14), xlim=(-0.6, 3.3))
ax.legend(loc="upper left")
sauver(fig, f"{E}/figures/graph_sst_test.png")

# Courbes de validation des 3 modes.
fig, ax = plt.subplots(figsize=(7.4, 4.9), constrained_layout=True)
for (m, d), col in zip(MODES, [TEAL, NAVY, ORANGE]):
    pas_m = [0] + [h["pas"] for h in hist_sst[m]]
    ax.plot(pas_m, [avant_sst[m]] + [h["rmse_val"] for h in hist_sst[m]], "-", color=col, lw=2, label=f"SST {m} ({d})")
# Référence : meilleure validation du fine-tuning SSH seule sur 44 feuilles (même validation).
val_ssh_ft = float(re.search(r"meilleur pas : \d+ \(époque [\d.]+\), RMSE val ([\d.]+)",
                             open(f"{E}/runs/log_entrainement_toutes_feuilles.txt").read())[1])
ax.axhline(val_ssh_ft, color=REF, ls="--", lw=1.2)
ax.text(2500, val_ssh_ft + 0.1, f"SSH seule fine-tunée : {fr(val_ssh_ft)} cm", color=GREY, fontsize=10)
ax.set(title="RMSE validation, 44 feuilles (cm)", xlabel="pas d'apprentissage", ylim=(4.5, 13))
ax.legend(loc="upper right")
sauver(fig, f"{E}/figures/graph_sst_courbes.png")

# ---------- expérience 1 (my_work/scripts/3_entrainement/experience1.py) : A feuille 23 contre B pavage, val/test feuille 23 ----------
X1 = f"{E}/runs/experience1"
G1, F1, C1 = (json.load(open(f"{X1}/{n}.json")) for n in ("grille", "final", "courbe"))
COL_JEU = {"A": TEAL, "B": ORANGE}
REGLAGES = list(dict.fromkeys(r["reglage"] for r in G1["runs"]))

# 1) Grille : meilleure validation (gauche) et validation à la fin des 3 000 pas (droite), moyenne et min-max des graines.
fig, axes = plt.subplots(1, 2, figsize=(12.1, 3.9), constrained_layout=True, sharey=True)
for ax, cle, titre in zip(axes, ("meilleure_val", "fin"), ("Meilleur point de validation (arrêt précoce)", "Validation à la fin (pas 3 000)")):
    for k, jeu in enumerate("AB"):
        for i, nom in enumerate(REGLAGES):
            rs = [r for r in G1["runs"] if r["jeu"] == jeu and r["reglage"] == nom]
            v = np.array([r["meilleure_val"] if cle == "meilleure_val" else r["rmse_val"][-1] for r in rs])
            y = i + (-0.17 if jeu == "A" else 0.17)
            ax.plot([v.min(), v.max()], [y, y], color=COL_JEU[jeu], lw=2, solid_capstyle="round")
            ax.plot(v.mean(), y, "o", ms=8, color=COL_JEU[jeu], mec="white", mew=1.5,
                    label=(f"jeu {jeu}" if i == 0 else None))
    if cle == "fin":                                             # 13,24 cm hors du cadre de gauche
        ax.axvline(G1["avant_val"], color=REF, ls="--", lw=1.2)
        ax.text(G1["avant_val"], 5.45, f" avant fine-tuning : {fr(G1['avant_val'])}", fontsize=10, color=GREY, ha="left", va="bottom")
    ax.set_title(titre, loc="left"); ax.set_xlabel("RMSE validation feuille 23 (cm)")
    ax.grid(axis="x", color="#DDE4E9", lw=0.6); ax.grid(axis="y", visible=False)
axes[0].set_yticks(range(len(REGLAGES)), [n.replace(" (lr 3e-5, batch 4)", "\n(lr 3e-5, batch 4)") for n in REGLAGES], fontsize=11)
axes[0].invert_yaxis(); axes[0].set_xlim(11.9, 12.4); axes[1].set_xlim(11.9, 15.0)
axes[0].legend(loc="lower right")
sauver(fig, f"{E}/figures/graph_exp1_grille.png")

# 2) Validation au fil des pas, réglage de base : A sur-apprend, B non.
fig, ax = plt.subplots(figsize=(6.4, 4.4), constrained_layout=True)
for jeu in "AB":
    v = np.array([r["rmse_val"] for r in G1["runs"] if r["jeu"] == jeu and r["reglage"] == REGLAGES[0]])
    pas = np.arange(v.shape[1]) * 100
    ax.fill_between(pas, v.min(0), v.max(0), color=COL_JEU[jeu], alpha=0.18, lw=0)
    ax.plot(pas, v.mean(0), color=COL_JEU[jeu], lw=2)
    ax.text(pas[-1], v.mean(0)[-1], f" {jeu}", color=INK, fontsize=12, va="center", fontweight="bold")
ax.set_ylim(11.8, 13.6); ax.set_xlabel("pas d'apprentissage (batch 4)"); ax.set_ylabel("RMSE validation (cm)")
ax.set_title("Réglage de base, 3 graines", loc="left")
ax.text(1500, 13.0, "A : 250 exemples vus\nen boucle (48 époques)", fontsize=11, color=GREY)
ax.text(1500, 11.86, "B : 1 603 exemples (7,5 époques)", fontsize=11, color=GREY)
sauver(fig, f"{E}/figures/graph_exp1_courbes.png")

# 3) Courbe d'apprentissage : test feuille 23 en fonction du nombre de passages d'entraînement.
fig, ax = plt.subplots(figsize=(6.4, 4.4), constrained_layout=True)
n = sorted({r["n_passages"] for r in C1["runs"]})
t = np.array([[r["test"] for r in C1["runs"] if r["n_passages"] == k] for k in n])
ax.fill_between(n, t.min(1), t.max(1), color=ORANGE, alpha=0.18, lw=0)
ax.plot(n, t.mean(1), "-o", color=ORANGE, lw=2, ms=8, mec="white", mew=1.5, label="B réduit (réglage de B)")
tA = np.array([r["test"] for r in F1["runs"] if r["jeu"] == "A" and r["reglage_de"] == "A"])
ax.plot([250, 250], [tA.min(), tA.max()], color=TEAL, lw=2)
ax.plot(250, tA.mean(), "o", color=TEAL, ms=8, mec="white", mew=1.5, label="A : feuille 23 seule")
ax.axhline(F1["avant_test"], color=REF, ls="--", lw=1.2)
ax.text(n[0], F1["avant_test"], f" NeurOST d'origine : {fr(F1['avant_test'])} cm", va="bottom", fontsize=11, color=GREY)
ax.annotate("A : 250 passages", (250, tA.mean()), xytext=(250, 11.5), fontsize=11, color=GREY, ha="center",
            arrowprops=dict(arrowstyle="-", color=REF, lw=1))
ax.set_xscale("log"); ax.set_xticks(n, [str(k) for k in n]); ax.minorticks_off()
ax.set_ylim(11.4, 12.7); ax.set_xlabel("passages d'entraînement (échelle log)"); ax.set_ylabel("RMSE test feuille 23 (cm)")
ax.set_title("Test feuille 23, 3 graines", loc="left"); ax.legend(loc="center right")
sauver(fig, f"{E}/figures/graph_exp1_donnees.png")

# 4) Loss d'entraînement et validation, un graphique par jeu (phase « courbes » : réglage de base, 3 graines).
#    Mêmes échelles pour A et B, pour pouvoir comparer les deux slides.
import os
if os.path.exists(f"{X1}/courbes.json"):
    K1 = json.load(open(f"{X1}/courbes.json"))
    NOM_JEU = {"A": "Single patch (feuille 23)", "B": "Multi patch (pavage)"}
    for jeu in "AB":
        rs = [r for r in K1["runs"] if r["jeu"] == jeu]
        lt, vv = np.array([r["loss_train"] for r in rs]), np.array([r["rmse_val"] for r in rs])
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.1, 4.6), constrained_layout=True)
        p_t = np.arange(1, lt.shape[1] + 1) * 100
        a1.fill_between(p_t, lt.min(0), lt.max(0), color=COL_JEU[jeu], alpha=0.18, lw=0)
        a1.plot(p_t, lt.mean(0), color=COL_JEU[jeu], lw=2)
        a1.set_ylim(0.6, 1.8); a1.set_title("Loss d'entraînement (MSE normalisée)", loc="left")
        a1.set_xlabel("pas d'apprentissage"); a1.set_ylabel("moyenne sur 100 pas")
        p_v = np.arange(vv.shape[1]) * 100
        a2.fill_between(p_v, vv.min(0), vv.max(0), color=COL_JEU[jeu], alpha=0.18, lw=0)
        a2.plot(p_v, vv.mean(0), color=COL_JEU[jeu], lw=2)
        i = int(np.argmin(vv.mean(0)))
        a2.plot(p_v[i], vv.mean(0)[i], "o", ms=9, color=COL_JEU[jeu], mec="white", mew=1.5)
        a2.annotate(f"meilleur : {fr(vv.mean(0)[i])} cm (pas {p_v[i]})", (p_v[i], vv.mean(0)[i]), xytext=(p_v[i] + 250, 11.85),
                    fontsize=11, color=INK, arrowprops=dict(arrowstyle="-", color=REF, lw=1))
        a2.axhline(K1["avant_val"], color=REF, ls="--", lw=1.2)
        a2.text(900, K1["avant_val"], f"avant fine-tuning : {fr(K1['avant_val'])} cm", ha="left", va="bottom", fontsize=11, color=GREY)
        a2.set_ylim(11.7, 13.8); a2.set_title("RMSE de validation, feuille 23 (cm)", loc="left")
        a2.set_xlabel("pas d'apprentissage")
        for a in (a1, a2):
            a.set_xlim(0, 3000)
        sauver(fig, f"{E}/figures/graph_exp1_loss_{jeu}.png")
