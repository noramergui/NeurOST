"""Génère les deux notebooks de figures à partir des scripts (une cellule de préparation, puis une cellule par figure).

  my_work/notebooks/figures_fine_tuning.ipynb  <- my_work/presentations/figures_encadrants.py + figure_single_multi.py
  my_work/notebooks/figures_analyses.ipynb     <- my_work/scripts/4_analyses/analyses_une_fauchee.py (+ analyses_neurost_swot.py)
Option --test : écrit aussi chaque notebook en script .py (toutes les cellules à la suite) pour vérifier qu'il tourne.
Lancer depuis la racine du projet :  python my_work/scripts/generer_notebooks_figures.py [--test]
"""
import json
import re
import sys
import textwrap

R = "/home/nora/projects/NeurOST/my_work"
P = f"{R}/presentations"
S = f"{R}/scripts"


def lignes(f):
    return open(f).read().split("\n")


def bloc(src, debut, fin=None, indent=0):
    """Lignes de src entre la première ligne qui commence par `debut` (exclue) et celle qui commence par `fin` (exclue)."""
    i = next(k for k, l in enumerate(src) if l.startswith(debut)) + 1
    j = len(src) if fin is None else next(k for k, l in enumerate(src[i:], i) if l.startswith(fin))
    txt = "\n".join(src[i:j]).rstrip()
    return textwrap.dedent(txt) if indent else txt


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n")}


def code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n")}


def ecrire(cells, nom, test):
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    for c in nb["cells"]:                                       # format ipynb : une liste de lignes
        c["source"] = [l + "\n" for l in c["source"].split("\n")]
        c["source"][-1] = c["source"][-1].rstrip("\n")
    json.dump(nb, open(f"{R}/notebooks/{nom}.ipynb", "w"), ensure_ascii=False, indent=1)
    print("écrit", nom + ".ipynb", len(cells), "cellules")
    if test:
        with open(f"/tmp/claude-1005/test_{nom}.py", "w") as f:
            f.write("import matplotlib\nmatplotlib.use('Agg')\n")
            for c in nb["cells"]:
                if c["cell_type"] == "code":
                    f.write("".join(c["source"]).replace("%matplotlib inline", "") + "\n\n")


# ======================================================================== fine-tuning
fe, fsm = lignes(f"{P}/figures_encadrants.py"), lignes(f"{P}/figure_single_multi.py")
prep = "\n".join(l for l in bloc(fe, "(sans argument", "def sauver").split("\n")
                 if not l.startswith(("QUOI", "matplotlib.use", '"""')))
prep = "%matplotlib inline\n" + prep.strip() + '''
XS = f"{R}/my_work/runs/experience_sst"
sys.path += [R, f"{R}/src", *[f"{R}/my_work/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]


def sauver(fig, nom):
    # enregistre dans OUT et affiche la figure dans le notebook
    fig.savefig(f"{OUT}/{nom}", dpi=200)
    print("écrit", f"{OUT}/{nom}")
    plt.show()


def contour(c):
    # le tour d'une grille 128 x 128 : 1re ligne, dernière colonne, dernière ligne à l'envers, 1re colonne à l'envers
    e = np.concatenate([c[0, :], c[:, -1], c[-1, ::-1], c[::-1, 0]])
    return e[:, 0], e[:, 1]'''

sm = bloc(fsm, 'PC = ccrs.PlateCarree()').replace(
    'for f in ["figures/carte_single_multi.png", "encadrants/figures/carte_single_multi.png"]:\n    fig.savefig(f"{RACINE}/my_work/presentations/{f}", dpi=200)',
    'sauver(fig, "carte_single_multi.png")')
sm_tete = '''pavage = np.load(f"{D}/coord_grids_GS_pavage.npy")                     # (8, 128, 128, 2)
f23 = G23                                                                # le patch d'évaluation (feuille 23)
ex = pd.read_csv(f"{D}/exemples_GS_pavage.csv")
n_train = ex[ex.garde & (ex.jeu == "train")].groupby("feuille").size()  # exemples d'entraînement par patch
'''
sm = sm_tete + "\n".join(l for l in sm.split("\n") if not l.startswith(("def contour", "    # Le tour", "    e = np", "    return e[")))
sm = sm.replace("print(\"écrit carte_single_multi.png\")", "")

hp_fig = bloc(fe, 'if "hp" in QUOI and all(', '# BatchNorm', indent=1)
hp_fig = hp_fig.replace('for fichier, (titre, variantes) in HP.items():', 'def figure_hp(fichier):\n    titre, variantes = HP[fichier]')
hp_fig = hp_fig.replace('; continue', '; return')
hp_aide = bloc(fe, "# ---------- 6.", 'if "hp" in QUOI and all(') + "\n\n\n" + hp_fig

sst = bloc(fe, 'if "sst" in QUOI', indent=1)
sst_a = sst.split("    # (b)")[0] if "    # (b)" in sst else sst.split("# (b)")[0]
sst_b = "# (b)" + sst.split("# (b)")[1].split("# (c)")[0]
sst_c = "# (c)" + sst.split("# (c)")[1]
sst_b = textwrap.dedent("\n".join(sst_b.split("\n")[1:]).replace("if os.path.exists", "if True or os.path.exists"))
sst_c = textwrap.dedent("\n".join(sst_c.split("\n")[1:]))
sst_c = "F = json.load(open(f\"{XS}/final.json\"))\n" + sst_c

FT = [
    md("""# Figures du fine-tuning (présentation aux encadrants)

Une cellule par figure. **Lancer d'abord la cellule de préparation**, puis n'importe quelle figure.
Chaque figure est affichée ici et enregistrée dans `my_work/presentations/encadrants/figures/`.

Les données lues viennent de `my_work/donnees/` (jeux de données) et `my_work/runs/` (résultats des entraînements).
Aucune image ne mentionne la « feuille 23 » : on parle du patch Gulf Stream (single patch) et de la zone d'évaluation.
Couleurs : single patch en teal, multi patch en orange.

*Notebook généré par `my_work/scripts/generer_notebooks_figures.py` à partir des scripts de figures.*"""),
    md("## Préparation"), code(prep),
    md("## 1. Projection et maillage\nUn passage SWOT (10/02/2024) sur le patch Gulf Stream : la grille de 960 km, un zoom sur les mesures brutes à 2 km et les cases de 7,5 km, puis la moyenne par case."),
    code(bloc(fe, 'if "maillage" in QUOI', "# ---------- 2.", indent=1)),
    md("## 2. Calendrier train / validation / test\nMotif de 231 jours ; chaque exemple gardé est placé à sa date."),
    code(bloc(fe, 'if "calendrier" in QUOI', "# ---------- 3.", indent=1)),
    md("## 3. Les deux jeux d'entraînement (cartes)\nSingle patch à gauche ; multi patch (pavage) à droite, avec le nombre d'exemples d'entraînement par patch et la zone de validation / test en tirets."),
    code(sm),
    md("## 4. Le pavage et la partition d'un passage"),
    code(bloc(fe, 'if "pavage" in QUOI', "# ---------- 5.", indent=1)),
    md("## 5. Single patch contre multi patch : loss (gauche) et validation (droite)\nRéglage de base, 3 graines (courbe = moyenne, bande = min-max)."),
    code(bloc(fe, 'if "courbes" in QUOI', "# ---------- 4.", indent=1)),
    md("## 6. Cartes de sortie sur un passage de test\nFonction commune aux versions SSH seule et SSH + SST : entrée, vérité KaRIn, puis la fauchée reconstruite et l'erreur pour chaque modèle (cadrage sur la fauchée)."),
    code(bloc(fe, "# ---------- 5.", 'if "sorties" in QUOI')),
    md("### 6a. SSH seule : NeurOST d'origine, fine-tuning single patch, fine-tuning multi patch"),
    code('''cartes_sorties([f"{R}/input_data/model_weights/simvp_ssh_ns1000000_global_weights_epoch45",
                f"{X1}/poids_base_A.pt", f"{X1}/poids_base_B.pt"],
               ["NeurOST d'origine", "Fine-tuning\\nsingle patch", "Fine-tuning\\nmulti patch"], "sorties.png")'''),
    md("## 7. Hyperparamètres : une figure par paramètre\nBase contre variante(s), single patch en haut, multi patch en bas ; loss à gauche, validation à droite. Cellule de préparation commune, puis une cellule par paramètre."),
    code(hp_aide),
    md("### 7a. Taux d'apprentissage"), code('figure_hp("hp_lr.png")'),
    md("### 7b. Taille du batch"), code('figure_hp("hp_batch.png")'),
    md("### 7c. Dropout"), code('figure_hp("hp_dropout.png")'),
    md("### 7d. Partie entraînée (traducteur gelé)"), code('figure_hp("hp_gel.png")'),
    md("### 7e. BatchNorm figées ou libres (étude préliminaire, single patch)"),
    code(bloc(fe, '# BatchNorm', '# ---------- 7.', indent=0).replace('if "hp" in QUOI:\n', '').replace("\n    ", "\n").lstrip()),
    md("## 8. Expérience SST (SST sur 30 jours)\n### 8a. Loss et validation : SSH + SST contre SSH seule"),
    code("F = json.load(open(f\"{XS}/final.json\"))\n" + textwrap.dedent("\n".join(sst_a.split("\n")[1:]))),
    md("### 8b. Cartes de sortie SSH + SST"), code(sst_b),
    md("### 8c. Quantité de données : SSH seule contre SSH + SST"), code(sst_c),
]

# ======================================================================== analyses
au = lignes(f"{S}/analyses_une_fauchee.py")
fig_au = bloc(au, "def figures", 'if __name__', indent=1)
tete, reste = fig_au.split("# 1) RMSE par passage\n")
p1, reste = reste.split("# 2) PSD (sans les spectres d'erreur) et score spectral\n")
p2, p3 = reste.split("# 3) visualisations Gulf Stream : 4 passages (un par trimestre, le plus de points KaRIn)\n")
p2_aide, p2_boucle = p2.split("for zone in ZONES:")
p3_aide, p3_boucle = p3.split("for nomf in choix:")
prep_a = '''%matplotlib inline
import sys
sys.path += [*["/home/nora/projects/NeurOST/my_work/scripts" + d for d in ("", "/1_donnees", "/2_reference", "/3_entrainement", "/4_analyses", "/5_figures")]]
# Constantes et fonctions de l'analyse (zones, chemins, projection, ssh_corr...) : my_work/scripts/4_analyses/analyses_une_fauchee.py
from analyses_une_fauchee import *
''' + tete.replace('matplotlib.use("Agg")\n', "") + '''

def sauver(fig, nom):
    # enregistre dans my_work/notebooks/analyses/figures/ et affiche la figure dans le notebook
    fig.savefig(f"{FIG}/{nom}", dpi=150)
    print("écrit", f"{FIG}/{nom}")
    plt.show()'''
p1 = p1.replace('fig.savefig(f"{FIG}/une_fauchee_rmse_2024.png", dpi=150); plt.close(fig)', 'sauver(fig, "une_fauchee_rmse_2024.png")')
psd_fn = "def psd_zone(zone):\n" + textwrap.indent(textwrap.dedent(p2_boucle).strip("\n").replace(
    'fig.savefig(f"{FIG}/une_fauchee_psd_{zone}_2024.png", dpi=150); plt.close(fig)', 'sauver(fig, f"une_fauchee_psd_{zone}_2024.png")'), "    ")
p3_boucle = textwrap.dedent(p3_boucle)
fauchee_fn = "def fauchee_gs(nomf):\n    i = fich.index(nomf)\n" + "\n".join(
    "    " + l if l else l for l in p3_boucle.split("\n")[1:]).replace(
    'fig.savefig(f"{FIG}/une_fauchee_GS_{d}.png", dpi=150); plt.close(fig)', 'sauver(fig, f"une_fauchee_GS_{d}.png")').replace(
    'print("écrit une_fauchee_GS_" + d, flush=True)', "")
# le premier `i = fich.index(nomf)` du script est déjà en tête de la fonction
fauchee_fn = fauchee_fn.replace("    i = fich.index(nomf)\n    i = fich.index(nomf)\n", "    i = fich.index(nomf)\n")

AN = [
    md("""# Figures des analyses NeurOST / SWOT (2024)

Une cellule par figure. **Lancer d'abord la cellule de préparation**, puis n'importe quelle figure.
Figures affichées ici et enregistrées dans `my_work/notebooks/analyses/figures/`.

**Ce qui est comparé.** Pour chaque passage SWOT qui traverse la boîte (Gulf Stream 65°W–55°W, 34°N–42°N ;
Açores 33°W–24°W, 29°N–37°N), NeurOST reçoit **le nadir swon de ce seul passage** (sla_unfiltered, au jour 15)
et, pour SSH + SST, **la SST MUR du jour du passage seulement**. Un seul patch de 960 km centré sur la boîte.
La prédiction est comparée à SWOT KaRIn `ssh_corr` (ssha_unfiltered − LongWavelenghtError_cnst − _lin)
sur la fauchée de ce même passage.

**Les données** viennent de `my_work/scripts/4_analyses/analyses_une_fauchee.py calcul` (long : relit tous les passages 2024),
enregistrées dans `my_work/donnees/analyses/une_fauchee/`. Ce notebook ne fait que les figures.

*Notebook généré par `my_work/scripts/generer_notebooks_figures.py`.*"""),
    md("## Préparation"), code(prep_a),
    md("## 1. RMSE par passage, Gulf Stream et Açores"), code(textwrap.dedent(p1)),
    md("## 2. PSD le long de la fauchée et score spectral\nSpectres SWOT et NeurOST (sans les spectres d'erreur) ; à droite, score = 1 − PSD(erreur) / PSD(SWOT), et résolution effective (score = 0,5)."),
    code(textwrap.dedent(p2_aide) + "\n\n" + psd_fn),
    md("### 2a. Gulf Stream"), code('psd_zone("GS")'),
    md("### 2b. Açores"), code('psd_zone("Azo")'),
    md("## 3. Visualisations sur le Gulf Stream : une fauchée à la fois\nSWOT KaRIn, entrée nadir, NeurOST SSH seule et SSH + SST sur la fauchée (fond : carte complète), et les erreurs. Préparation commune (les 4 passages : un par trimestre, celui qui a le plus de points KaRIn), puis une cellule par passage."),
    code(textwrap.dedent(p3_aide) + "\nprint(choix)\n\n\n" + fauchee_fn),
    md("### 3a. Premier trimestre"), code("fauchee_gs(choix[0])"),
    md("### 3b. Deuxième trimestre"), code("fauchee_gs(choix[1])"),
    md("### 3c. Troisième trimestre"), code("fauchee_gs(choix[2])"),
    md("### 3d. Quatrième trimestre"), code("fauchee_gs(choix[3])"),
    md("## 4. Contrôle : SST du jour contre SST sur 30 jours\nMêmes passages, même nadir unique ; seule la SST donnée au modèle SSH + SST change. Données : `my_work/scripts/4_analyses/controle_sst_30j.py`."),
    code('''fig, axs = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
for ax, zone in zip(axs, ZONES):
    d = pd.read_csv(f"{OUT}/{zone}_sst30j.csv")
    cols = ["SSH seule", "SSH + SST", "SSH + SST 30 j"]
    noms = ["SSH seule", "SSH + SST\\n(SST du jour)", "SSH + SST\\n(SST 30 jours)"]
    couleurs = [COUL["SSH seule"], COUL["SSH + SST"], "#087E8B"]
    vals = [100 * d[c] for c in cols]
    b = ax.boxplot(vals, tick_labels=noms, showfliers=False, patch_artist=True, widths=0.5)
    for p, c in zip(b["boxes"], couleurs):
        p.set_facecolor(c); p.set_alpha(0.35)
    for k, v in enumerate(vals):
        ax.text(k + 1, v.median(), f" {fr(v.mean())}", va="center", fontsize=11)
    ax.set_title(f"{NOMS[zone]} : RMSE par passage ({len(d)} passages)", loc="left"); ax.set_ylabel("RMSE (cm)")
    ax.grid(alpha=0.3, axis="y")
sauver(fig, "une_fauchee_sst_1j_30j.png")'''),
]

test = "--test" in sys.argv
ecrire(FT, "figures_fine_tuning", test)
ecrire(AN, "figures_analyses", test)
