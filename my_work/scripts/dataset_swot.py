"""Dataset PyTorch des paires (nadir SWOT -> KaRIn) au format attendu par NeurOST.

Chaque exemple reproduit la sortie de src/dataloaders.NeurOST_dataset :
    entree : (N_t, 1, n, n)    SSH nadir normalisée au jour N_t//2, zéros ailleurs
             (N_t, 2, n, n)    avec use_sst=True : canal 1 = SST normalisée sur les N_t jours
    cible  : (N_t, n_max, 3)   (x_pixel, y_pixel, SSH normalisée) au jour N_t//2, zéros ailleurs
Les zéros signifient « pas de donnée », comme dans NeurOST (la loss les ignore).
"""
import numpy as np                      # calcul sur tableaux
import pandas as pd                     # lecture du .csv de métadonnées (une ligne par exemple)
import torch                            # pour rendre des tenseurs PyTorch
from torch.utils.data import Dataset    # la classe de base qu'un Dataset PyTorch doit hériter


# Un Dataset PyTorch, c'est un objet qui sait dire combien il a d'exemples (__len__)
# et rendre l'exemple numéro i (__getitem__). Le DataLoader s'en sert pour faire les batchs.
class SwotNadirKarinDataset(Dataset):
    def __init__(self, npz_path, csv_path, jeu="train",
                 N_t=30, n=128, L=960e3,                # 30 jours, grille 128 x 128, feuille de 960 km (en m)
                 mean_ssh=0.074, std_ssh=0.0986,   # constantes globales de NeurOST (predict_ssh.py)
                 n_max=None,
                 sst_prefix=None, use_sst=False, sst_jours="tous",
                 mean_sst=293.307, std_sst=8.726,   # constantes SST de NeurOST (predict_ssh.py)
                 n_nadir_min=None, sst_feuille=None):
        """
        npz_path : fichier avec `entrees` (N, n, n) et `cibles` (N, P, 3) en mètres, complétés par des zéros
        csv_path : métadonnées, une ligne par exemple, colonnes `jeu` et `garde`
        jeu      : "train", "val", "test" (ou "trou") ; on ne garde que les lignes garde == True
        n_max    : nb de points de la cible ; None = tous. Si plus petit, sous-échantillonnage aléatoire
                   (reproductible) plutôt que de tronquer, car les points sont rangés par x.
        sst_feuille : indice de la feuille dans le fichier SST, pour un .csv sans colonne `feuille`
                   (jeu A : la feuille 23 est l'indice 8 de sst_GS_pavage_f23). Sinon, colonne `feuille` du .csv.
        n_nadir_min : seuil de cases nadir ; None = colonne garde du .csv (seuil 75). 1 = tous les exemples.
        sst_prefix : préfixe des fichiers de precalculer_sst_feuilles.py (…/sst_GS). S'il est donné, on ne garde
                   que les exemples dont la fenêtre de N_t jours a de la SST, même avec use_sst=False : SSH seule
                   et SSH + SST se comparent alors sur exactement les mêmes exemples.
        use_sst  : ajoute la SST en 2e canal (nécessite sst_prefix).
        sst_jours : quels jours de SST on donne au réseau (les autres restent à 0 = « pas de donnée ») :
                   "tous"  = les 30 jours, comme NeurOST d'origine ;
                   "j15"   = seulement le jour du passage ;
                   "passe" = les jours 0 à 15, sans aucun jour postérieur au passage (comme en temps réel).
        """
        # On ne peut pas ajouter la SST sans savoir où la lire : on arrête tout de suite avec un message clair.
        if use_sst and sst_prefix is None:
            raise ValueError("use_sst=True demande sst_prefix")
        # Une faute de frappe dans sst_jours donnerait silencieusement « tous » : on la refuse.
        if sst_jours not in ("tous", "j15", "passe"):
            raise ValueError(f"sst_jours doit valoir 'tous', 'j15' ou 'passe', pas {sst_jours!r}")
        # Le .csv : une ligne par exemple (fichier SWOT, date, feuille, nb de cases, jeu, garde...).
        meta = pd.read_csv(csv_path)
        # Masque des exemples à garder : ceux du jeu demandé (train/val/test) ET marqués garde == True
        # (au moins 75 cases nadir). `.values` transforme la colonne pandas en tableau numpy de booléens.
        # n_nadir_min, s'il est donné, remplace la colonne garde : on garde les exemples avec au moins
        # n_nadir_min cases nadir (garde == True correspond à n_nadir_min = 75).
        if n_nadir_min is None:
            garde = (meta["jeu"] == jeu).values & meta["garde"].astype(bool).values
        else:
            garde = (meta["jeu"] == jeu).values & (meta["n_nadir"] >= n_nadir_min).values
        # Si on a précalculé la SST, on ne garde en plus que les exemples dont les 30 jours ont de la SST.
        if sst_prefix is not None:
            # Les dates des jours de SST disponibles, dans l'ordre (une par jour, sans trou).
            self.sst_dates = np.load(sst_prefix + "_dates.npy")
            # Le jour (sans l'heure) de chaque passage, au même format que les dates SST.
            jours = pd.to_datetime(meta["t_debut"]).dt.normalize().values.astype("datetime64[D]")
            k = (jours - self.sst_dates[0]).astype(int)            # indice du jour du passage dans la SST
            debut, fin = k - N_t // 2, k - N_t // 2 + N_t            # fenêtre [t-15, t+15[, nadir au jour 15
            # La fenêtre doit tomber entièrement dans la période de SST : ni avant le 1er jour, ni après le dernier.
            garde &= (debut >= 0) & (fin <= len(self.sst_dates))
            # On note l'indice du jour de chaque exemple dans une nouvelle colonne, pour __getitem__.
            meta = meta.assign(jour_sst=k)
            # Jeu A (une seule feuille, pas de colonne feuille) : on écrit l'indice de sa SST dans la colonne.
            if sst_feuille is not None:
                meta = meta.assign(feuille=sst_feuille)
        # Les numéros de ligne des exemples gardés.
        idx = np.flatnonzero(garde)
        # Aucun exemple : sûrement une faute de frappe dans `jeu`, on préfère s'arrêter.
        if len(idx) == 0:
            raise ValueError(f"aucun exemple pour jeu={jeu!r}")

        # Le .npz contient tous les exemples ; on n'en garde en mémoire que ceux du jeu demandé.
        d = np.load(npz_path)
        self.entrees = d["entrees"][idx]         # images nadir (nb_exemples, 128, 128), SSH en m, 0 = vide
        self.cibles = d["cibles"][idx]           # points KaRIn (nb_exemples, P, 3) : x, y en m, SSH en m
        self.meta = meta.iloc[idx].reset_index(drop=True)   # les lignes du .csv correspondantes, renumérotées 0, 1, 2...

        # On range les réglages dans l'objet pour s'en servir dans __getitem__.
        self.N_t, self.n, self.L = N_t, n, L
        self.mean_ssh, self.std_ssh = mean_ssh, std_ssh
        # Nombre de points de la cible : par défaut, la taille du tableau (le plus grand exemple).
        self.n_max = n_max or self.cibles.shape[1]
        self.t_nadir = N_t // 2          # jour 15 : centre de la fenêtre, comme get_ssh_h5
        self.use_sst, self.mean_sst, self.std_sst = use_sst, mean_sst, std_sst
        self.sst_jours = sst_jours
        self.sst_prefix, self.sst = sst_prefix, None                  # ouvert à la 1re lecture (un par worker)
        if "feuille" not in self.meta:                                # ancien jeu : feuille 23 seule
            self.meta["feuille"] = 23

    def __len__(self):
        # Le nombre d'exemples : PyTorch s'en sert pour savoir combien de batchs fait une époque.
        return len(self.entrees)

    def __getitem__(self, i):
        # Rend l'exemple n° i : (entrée, cible), au format exact de NeurOST.
        N_t, n, L = self.N_t, self.n, self.L

        # --- entrée : (N_t, 1, n, n), nadir au jour 15 ---
        # Copie en float32 (on va la modifier : il ne faut pas toucher au tableau d'origine).
        image = self.entrees[i].astype(np.float32).copy()
        # Les cases qui ont une mesure (0 = pas de mesure).
        rempli = image != 0
        # Normalisation, seulement sur les cases remplies : les zéros doivent rester zéro (= « vide »).
        image[rempli] = (image[rempli] - self.mean_ssh) / self.std_ssh
        # Tableau vide de 30 jours x (1 ou 2 canaux) x 128 x 128.
        entree = np.zeros((N_t, 2 if self.use_sst else 1, n, n), dtype=np.float32)
        # On place l'image nadir au jour 15, canal 0 (SSH). Les 29 autres jours restent à zéro.
        entree[self.t_nadir, 0] = image

        # --- SST : les N_t jours autour du passage, comme grid_sst_hr dans NeurOST_dataset ---
        if self.use_sst:
            # Le gros fichier SST n'est ouvert qu'à la première lecture. mmap_mode="r" : il n'est pas chargé
            # en mémoire, on lit seulement les morceaux demandés (sinon chaque worker en copierait 1 Go).
            if self.sst is None:
                self.sst = np.load(self.sst_prefix + "_feuilles.npy", mmap_mode="r")
            # Premier jour de la fenêtre : 15 jours avant le passage.
            k = int(self.meta["jour_sst"].iat[i]) - N_t // 2
            # Les 30 cartes de SST de la bonne feuille, du jour k au jour k + 29 (en kelvins, 0 = terre).
            sst = np.array(self.sst[int(self.meta["feuille"].iat[i]), k:k + N_t], dtype=np.float32)
            # Même normalisation que la SSH : seulement là où il y a une valeur.
            rempli = sst != 0
            sst[rempli] = (sst[rempli] - self.mean_sst) / self.std_sst
            # On efface les jours qu'on ne veut pas donner au réseau (0 = « pas de donnée » pour NeurOST).
            if self.sst_jours == "j15":
                garder = np.arange(N_t) == self.t_nadir          # seulement le jour 15
                sst[~garder] = 0
            elif self.sst_jours == "passe":
                sst[self.t_nadir + 1:] = 0                       # on efface les jours 16 à 29 (après le passage)
            # Canal 1 = SST, sur les jours choisis (par défaut les 30 jours, alors que la SSH n'est qu'au jour 15).
            entree[:, 1] = sst

        # --- cible : mètres -> pixels, SSH normalisée ---
        c = self.cibles[i]
        c = c[(c != 0).any(axis=1)]                       # enlève le remplissage
        # Si on a demandé moins de points que l'exemple n'en a, on en tire au hasard (graine = i : toujours les mêmes).
        if len(c) > self.n_max:
            rng = np.random.default_rng(i)
            c = c[np.sort(rng.choice(len(c), self.n_max, replace=False))]
        x_pix = (c[:, 0] + 0.5 * L) * (n - 1) / L        # même formule que NeurOST_dataset
        y_pix = (0.5 * L - c[:, 1]) * (n - 1) / L        # y vers le bas, comme l'image après rot90
        # La SSH KaRIn est normalisée comme l'entrée, pour être comparée à la sortie du réseau.
        ssh = (c[:, 2] - self.mean_ssh) / self.std_ssh

        # Tableau vide de 30 jours x n_max points x 3 ; on ne remplit que le jour 15, le reste = 0 = ignoré par la loss.
        cible = np.zeros((N_t, self.n_max, 3), dtype=np.float32)
        cible[self.t_nadir, :len(c)] = np.column_stack((x_pix, y_pix, ssh))

        # PyTorch travaille avec des tenseurs : conversion sans copie.
        return torch.from_numpy(entree), torch.from_numpy(cible)
