"""ÉTAPE 3 du jeu B : construit les paires (nadir -> KaRIn) pour un ensemble de feuilles (par défaut le pavage).

Même logique que le notebook 02 (extraire_passage, projeter, faire_exemple), mais :
- chaque fichier SWOT est ouvert UNE fois, puis découpé pour chaque feuille ;
- les passages sont traités en parallèle.

Entrée  : donnees/passages_GS_pavage.csv (lister_passages_feuilles.py)
Sorties : donnees/exemples_GS_pavage.npz  (entrees (N,128,128), cibles (N,P,3) en mètres, complétées par des zéros)
          donnees/exemples_GS_pavage.csv  (une ligne par exemple : fichier, cycle, passe, t_debut, feuille,
                                           n_nadir, n_cible, jeu, garde)
Lancer depuis la racine du projet :  python my_work/scripts/1_donnees/construire_dataset_GS_bande.py > my_work/runs/logs/log_dataset_pavage_bande.txt

VERSION « BANDE » (copie de archive/construire_dataset_GS_seuil75.py) : la cible KaRIn ne garde que les pixels dont la distance à la trace
|cross_track_distance| est dans ]DIST_MIN, DIST_MAX] km. Le nadir (l'entrée) est gardé en entier. Sorties : préfixe *_bande{min}_{max}. Bande par défaut 10-60 km, sinon --bande=15,50.

Partition (par défaut) : chaque mesure SWOT n'est donnée qu'à UNE feuille (celle dont elle est le plus près
du centre, parmi celles qui la contiennent). Aucun exemple ne partage donc de mesure avec un autre.
Autres feuilles :  python construire_dataset_GS_bande.py <grilles.npy> <passages.csv> <préfixe de sortie> [--chevauchement]
  --chevauchement : pas de partition, chaque feuille garde toutes ses mesures (ce qu'on faisait avec les
                    44 feuilles NeurOST, archivé : les exemples y étaient très redondants).
"""
import sys
from multiprocessing import Pool         # traiter plusieurs passages en même temps

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats                  # binned_statistic_2d : moyenne par case de la grille

# Pour pouvoir importer le code de NeurOST (dossier src/).
sys.path.append("/home/nora/projects/NeurOST/")
from src.interp_utils import ll2xyz, transformer_ll2xyz   # lon/lat -> x, y en mètres sur le plan tangent

L, N = 960e3, 128                                  # côté d'une feuille (m) et nombre de cases par côté
SEUIL_NADIR = 75                                   # comme le notebook 02 : garde = n_nadir >= 75
_B = [a.split("=")[1] for a in sys.argv if a.startswith("--bande=")]
DIST_MIN, DIST_MAX = map(float, _B[0].split(",")) if _B else (10, 60)   # --bande=15,50 ; bande gardée pour KaRIn : DIST_MIN < |distance à la trace| <= DIST_MAX (km)
# Arguments facultatifs (sinon : les 44 feuilles de NeurOST, comme avant).
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
PARTITION = "--chevauchement" not in sys.argv
GRILLES = ARGS[0] if len(ARGS) > 0 else "/home/nora/projects/NeurOST/my_work/donnees/coord_grids_GS_pavage.npy"
PASSAGES = ARGS[1] if len(ARGS) > 1 else "/home/nora/projects/NeurOST/my_work/donnees/passages_GS_pavage.csv"
SORTIE = ARGS[2] if len(ARGS) > 2 else f"/home/nora/projects/NeurOST/my_work/donnees/exemples_GS_pavage_bande{DIST_MIN:g}_{DIST_MAX:g}"
coord_grids = np.load(GRILLES)                     # (n_feuilles, 128, 128, 2)
N_FEUILLES = coord_grids.shape[0]


# ---------- fonctions du notebook 02 ----------
def boite_feuille(r):
    """Rectangle lon/lat qui entoure la feuille r (avec 0.1° de marge, comme NeurOST)."""
    lon_f, lat_f = coord_grids[r, :, :, 0], coord_grids[r, :, :, 1]
    return (lon_f.min() - 0.1, lon_f.max() + 0.1, lat_f.min() - 0.1, lat_f.max() + 0.1)


def centre_patch(r):
    """lon0, lat0 du patch r : moyenne des 4 cases centrales, comme get_ssh_h5."""
    mid = N // 2                                                   # 64
    c = coord_grids[r, mid - 1:mid + 1, mid - 1:mid + 1]           # les cases (63,63), (63,64), (64,63), (64,64)
    return c[..., 0].mean(), c[..., 1].mean()


def projeter(lon, lat, lon0, lat0):
    """(lon, lat) -> (x, y) en mètres sur la feuille centrée en (lon0, lat0), + masque des points dedans."""
    # Longitudes recentrées autour de lon0 (entre -180 et 180), comme NeurOST.
    lon_decale = (lon - lon0 + 180) % 360 - 180
    # Position sur le plan tangent au centre de la feuille : x vers l'est, y vers le nord, z vers le haut.
    x, y, z = ll2xyz(lat, lon_decale, 0, lat0, 0, 0, transformer_ll2xyz)
    # Dans le carré de 960 km ; z > -1e6 écarte les points de l'autre côté de la Terre (même test que NeurOST).
    dedans = (z > -1e6) & (np.abs(x) < L / 2) & (np.abs(y) < L / 2)
    return x, y, dedans


# Le découpage temporel du notebook 02 : un motif de 231 jours répété depuis le 26/07/2023.
DEBUT = pd.Timestamp("2023-07-26")
MOTIF = [("train", 105), ("trou", 21), ("val", 21), ("trou", 21), ("test", 42), ("trou", 21)]
LONGUEUR_MOTIF = sum(d for _, d in MOTIF)          # 231 jours


def quel_jeu(date):
    """Jeu (train / val / test / trou) d'une date, comme le notebook 02."""
    # Position de la date dans le motif : nombre de jours depuis DEBUT, modulo 231.
    position = (date - DEBUT).days % LONGUEUR_MOTIF
    # On avance bloc par bloc jusqu'à tomber dans le bon.
    for nom, duree in MOTIF:
        if position < duree:
            return nom
        position -= duree


# Calculés une seule fois : la boîte lon/lat et le centre de chaque feuille.
BOITES = [boite_feuille(r) for r in range(N_FEUILLES)]
CENTRES = [centre_patch(r) for r in range(N_FEUILLES)]
# La boîte qui contient toutes les feuilles.
EMPRISE = (min(b[0] for b in BOITES), max(b[1] for b in BOITES),
           min(b[2] for b in BOITES), max(b[3] for b in BOITES))


# ---------- un passage -> un exemple par feuille traversée ----------
def exemples_du_passage(fichier):
    """Liste de (feuille, image_entree, cible, n_nadir, n_cible) pour un fichier SWOT."""
    # Lecture du fichier, une seule fois, comme extraire_passage dans le notebook 02.
    ds = xr.open_dataset(fichier)
    lon = (ds["longitude"].values + 180) % 360 - 180
    lat = ds["latitude"].values
    ssh = (ds["ssha_unfiltered"].values
           - ds["LongWavelenghtError_cnst_swot_karin"].values
           - ds["LongWavelenghtError_lin_swot_karin"].values)
    est_nadir = np.zeros(ssh.shape, dtype=bool)
    est_nadir[ds["i_num_line"].values, ds["i_num_pixel"].values] = True
    # distance à la trace (km), une valeur par colonne -> grille 2D comme ssh
    distance = np.abs(ds["cross_track_distance"].values) * np.ones_like(ssh)
    dans_bande = (distance > DIST_MIN) & (distance <= DIST_MAX)
    garder = est_nadir | dans_bande                # tout le nadir (l'entrée), KaRIn seulement dans la bande
    ds.close()

    # on ne garde qu'une fois les points valides de l'emprise : chaque feuille pioche dedans
    e = EMPRISE
    ok = (lon > e[0]) & (lon < e[1]) & (lat > e[2]) & (lat < e[3]) & np.isfinite(ssh) & garder
    # Après ce filtre, les tableaux 2D deviennent des listes 1D de points (plus rapide pour la suite).
    lon, lat, ssh, est_nadir = lon[ok], lat[ok], ssh[ok], est_nadir[ok]

    # --partition : on attribue chaque point à une seule feuille. Parmi les feuilles qui le contiennent,
    # celle dont il est le plus près du centre (distance max(|x|, |y|), adaptée à des carrés).
    if PARTITION:
        proprietaire = np.full(lon.shape, -1)                      # -1 = dans aucune feuille
        meilleure = np.full(lon.shape, np.inf)
        for r in range(N_FEUILLES):
            x, y, dedans = projeter(lon, lat, *CENTRES[r])
            dist = np.maximum(np.abs(x), np.abs(y))
            mieux = dedans & (dist < meilleure)
            proprietaire[mieux], meilleure[mieux] = r, dist[mieux]

    resultats = []
    for r in range(N_FEUILLES):
        # Points dans le rectangle lon/lat de la feuille r.
        b = BOITES[r]
        dans_boite = (lon > b[0]) & (lon < b[1]) & (lat > b[2]) & (lat < b[3])
        if PARTITION:
            dans_boite &= proprietaire == r                         # seulement les points attribués à r
        nadir_ok, karin_ok = dans_boite & est_nadir, dans_boite & ~est_nadir
        # Il faut du nadir (l'entrée) ET du KaRIn (la cible) ; sinon la feuille n'a pas d'exemple pour ce passage.
        if nadir_ok.sum() == 0 or karin_ok.sum() == 0:
            continue

        # Projection sur la feuille r (en mètres), séparément pour le nadir et pour KaRIn.
        lon0, lat0 = CENTRES[r]
        xn, yn, dn = projeter(lon[nadir_ok], lat[nadir_ok], lon0, lat0)
        xk, yk, dk = projeter(lon[karin_ok], lat[karin_ok], lon0, lat0)
        # Dans le rectangle lon/lat mais hors du carré de 960 km : rien à garder.
        if dn.sum() == 0 or dk.sum() == 0:
            continue

        # Entrée : moyenne de la SSH nadir par case de 7,5 km sur la grille 128 x 128.
        moy_nadir, x_bords, y_bords, _ = stats.binned_statistic_2d(
            xn[dn], yn[dn], ssh[nadir_ok][dn], statistic="mean", bins=N, range=[[-L / 2, L / 2], [-L / 2, L / 2]])
        # binned_statistic_2d range en [x, y] ; rot90 donne une image [ligne, colonne] avec le nord en haut.
        image_entree = np.rot90(moy_nadir)
        # Cases sans mesure : NaN -> 0, la convention « vide » de NeurOST.
        image_entree[np.isnan(image_entree)] = 0

        # Cible : moyenne de la SSH KaRIn par case, sur la même grille.
        moy_karin, _, _, _ = stats.binned_statistic_2d(
            xk[dk], yk[dk], ssh[karin_ok][dk], statistic="mean", bins=N, range=[[-L / 2, L / 2], [-L / 2, L / 2]])
        # Centre de chaque case, en mètres (milieu de ses deux bords).
        x_centres = (x_bords[:-1] + x_bords[1:]) / 2
        y_centres = (y_bords[:-1] + y_bords[1:]) / 2
        # Grille des centres, rangée comme moy_karin ([x, y], d'où indexing="ij").
        X, Y = np.meshgrid(x_centres, y_centres, indexing="ij")
        # On ne garde que les cases où KaRIn a mesuré quelque chose.
        remplie = np.isfinite(moy_karin)
        # Liste de points : une ligne par case remplie, colonnes (x, y, SSH).
        cible = np.column_stack((X[remplie], Y[remplie], moy_karin[remplie]))

        # Comptes finaux ; double sécurité si tout a été filtré.
        n_nadir, n_cible = int((image_entree != 0).sum()), cible.shape[0]
        if n_nadir == 0 or n_cible == 0:
            continue
        # float32 : deux fois moins de place que float64, et c'est ce que PyTorch utilise.
        resultats.append((r, image_entree.astype(np.float32), cible.astype(np.float32), n_nadir, n_cible))
    return resultats


def traiter(ligne):
    # Enveloppe pour le parallélisme : une erreur sur un fichier ne doit pas arrêter tout le calcul.
    try:
        return ligne, exemples_du_passage(ligne["fichier"]), None
    except Exception as e:
        return ligne, [], str(e)


if __name__ == "__main__":
    # La liste des passages faite par lister_passages_feuilles.py.
    passages = pd.read_csv(PASSAGES, parse_dates=["t_debut", "t_fin"])
    print(len(passages), "passages,", N_FEUILLES, "feuilles, partition" if PARTITION else "", "emprise",
          tuple(round(float(v), 2) for v in EMPRISE), flush=True)

    entrees, cibles, infos = [], [], []
    # 16 processus en parallèle, 4 passages à la fois par processus.
    with Pool(16) as pool:
        for k, (ligne, res, err) in enumerate(pool.imap(traiter, passages.to_dict("records"), chunksize=4)):
            if err:
                print("ERREUR", ligne["fichier"], err[:200], flush=True)
            # Un passage donne un exemple par feuille traversée : on les ajoute tous.
            for r, image, cible, n_nadir, n_cible in res:
                entrees.append(image)
                cibles.append(cible)
                infos.append({"fichier": ligne["fichier"], "cycle": ligne["cycle"], "passe": ligne["passe"],
                              "t_debut": ligne["t_debut"], "feuille": r, "n_nadir": n_nadir, "n_cible": n_cible})
            if k % 100 == 0:
                print(k, "/", len(passages), "passages ->", len(entrees), "exemples", flush=True)

    # Métadonnées : on ajoute le jeu (selon la date) et garde (assez de cases nadir).
    infos = pd.DataFrame(infos)
    infos["jeu"] = infos["t_debut"].apply(quel_jeu)
    infos["garde"] = infos["n_nadir"] >= SEUIL_NADIR

    # Les cibles n'ont pas toutes le même nombre de points : on les met dans un seul tableau,
    # à la taille de la plus grande, en complétant par des zéros.
    n_max = max(c.shape[0] for c in cibles)
    cibles_tab = np.zeros((len(cibles), n_max, 3), dtype=np.float32)
    for k, c in enumerate(cibles):
        cibles_tab[k, :c.shape[0]] = c
    # Sauvegarde compressée : les images d'entrée sont presque entièrement nulles, elles se compressent très bien.
    np.savez_compressed(SORTIE + ".npz", entrees=np.stack(entrees), cibles=cibles_tab)
    infos.to_csv(SORTIE + ".csv", index=False)

    print("FINI :", len(infos), "exemples, cible max", n_max, "points", flush=True)
    print(infos[infos["garde"]].groupby("jeu").size().to_string(), flush=True)
