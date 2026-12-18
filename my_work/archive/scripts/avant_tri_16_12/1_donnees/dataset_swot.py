"""Dataset PyTorch des paires (trace nadir SWOT -> fauchée KaRIn), au format attendu par NeurOST.

Lit les exemples fabriqués par construire_dataset.py. Chaque exemple a la même forme qu'une sortie de
NeurOST_dataset (src/dataloaders.py), avec N_t = 30 jours et n = 128 cases par côté :
  entrée : (N_t, 1, n, n)   SSH nadir normalisée, au jour du passage (indice N_t // 2 = 15)
           (N_t, 2, n, n)   avec use_sst=True : le canal 1 est la SST normalisée
  cible  : (N_t, P, 3)      points KaRIn (colonne, ligne, SSH normalisée), au jour du passage
Partout, 0 veut dire « pas de donnée » : la loss de NeurOST ignore ces points.

Utilisation :
    from torch.utils.data import DataLoader
    from dataset_swot import SwotNadirKarinDataset

    train = SwotNadirKarinDataset("exemples.npz", "exemples.csv", jeu="train")
    for entree, cible in DataLoader(train, batch_size=4, shuffle=True):
        ...

Avec la SST : ajouter sst_prefix="sst_zone", use_sst=True. Il faut alors deux fichiers, pour les mêmes patchs :
  sst_zone_feuilles.npy  (n_patchs, n_jours, 128, 128), en kelvins, 0 = terre ou pas de donnée
  sst_zone_dates.npy     (n_jours,), dates datetime64[D], un jour après l'autre, sans trou
"""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

JOURS_SST = ("tous", "j15", "passe")


def normaliser(image, moyenne, ecart_type):
    """Copie normalisée de l'image ; les cases vides (0) restent à 0."""
    image = np.array(image, dtype=np.float32)
    rempli = image != 0
    image[rempli] = (image[rempli] - moyenne) / ecart_type
    return image


class SwotNadirKarinDataset(Dataset):
    """Paires (nadir -> KaRIn) d'un jeu : train, val, test ou trou.

    npz_path, csv_path : fichiers de construire_dataset.py (exemples ; une ligne de description par exemple)
    jeu         : "train", "val", "test" ou "trou" (colonne `jeu` du .csv)
    N_t, n, L   : jours de la fenêtre, cases par côté, côté du patch (m) ; imposés par NeurOST
    mean_ssh, std_ssh, mean_sst, std_sst : constantes de normalisation de NeurOST (predict_ssh.py), en m et en K
    n_max       : nombre maximal de points KaRIn par exemple (None = tous) ; au-delà, tirage au hasard reproductible
    n_nadir_min : nombre minimal de cases nadir. None = tous les exemples, sauf si le .csv a une colonne `garde`
                  (anciens jeux) : on ne prend alors que les lignes garde == True
    sst_prefix  : début du nom des deux fichiers SST (voir en haut du fichier). Dès qu'il est donné, même avec
                  use_sst=False, on ne prend que les exemples dont toute la fenêtre a de la SST : les modèles avec
                  et sans SST se comparent ainsi sur les mêmes exemples
    use_sst     : ajoute la SST en second canal
    sst_jours   : jours de SST montrés au réseau (les autres sont à 0) : "tous" = les N_t jours, comme NeurOST ;
                  "j15" = le jour du passage ; "passe" = jusqu'au jour du passage, comme en temps réel
    sst_feuille : indice du patch dans le fichier SST, le même pour tous les exemples. None = colonne `feuille` du .csv
    """

    def __init__(self, npz_path, csv_path, jeu="train", N_t=30, n=128, L=960e3, mean_ssh=0.074, std_ssh=0.0986,
                 n_max=None, sst_prefix=None, use_sst=False, sst_jours="tous", mean_sst=293.307, std_sst=8.726,
                 n_nadir_min=None, sst_feuille=None):
        if use_sst and sst_prefix is None:
            raise ValueError("use_sst=True demande sst_prefix")
        if sst_jours not in JOURS_SST:
            raise ValueError(f"sst_jours doit être dans {JOURS_SST}, pas {sst_jours!r}")
        self.N_t, self.n, self.L = N_t, n, L
        self.t_nadir = N_t // 2                                # jour du passage dans la fenêtre
        self.mean_ssh, self.std_ssh = mean_ssh, std_ssh
        self.mean_sst, self.std_sst = mean_sst, std_sst
        self.use_sst, self.sst_jours, self.sst_prefix = use_sst, sst_jours, sst_prefix
        self.sst = None                                        # ouvert à la première lecture, dans chaque worker

        # Choix des exemples.
        meta = pd.read_csv(csv_path)
        choisis = (meta["jeu"] == jeu).values
        if n_nadir_min is not None:
            choisis &= (meta["n_nadir"] >= n_nadir_min).values
        elif "garde" in meta:
            choisis &= meta["garde"].astype(bool).values
        if sst_prefix is not None:
            self.sst_dates = np.load(f"{sst_prefix}_dates.npy")
            jours = pd.to_datetime(meta["t_debut"], format="ISO8601").dt.normalize().values.astype("datetime64[D]")
            meta["jour_sst"] = (jours - self.sst_dates[0]).astype(int)   # indice du jour du passage dans la SST
            debut = meta["jour_sst"].values - self.t_nadir
            choisis &= (debut >= 0) & (debut + N_t <= len(self.sst_dates))
            if sst_feuille is not None:
                meta["feuille"] = sst_feuille
            elif "feuille" not in meta:
                raise ValueError(f"{csv_path} n'a pas de colonne `feuille` : donner sst_feuille")
        indices = np.flatnonzero(choisis)
        if len(indices) == 0:
            raise ValueError(f"aucun exemple pour jeu={jeu!r} dans {csv_path}")

        # On ne garde en mémoire que les exemples choisis.
        self.meta = meta.iloc[indices].reset_index(drop=True)
        with np.load(npz_path) as d:
            self.entrees = d["entrees"][indices]               # images nadir (m), 0 = vide
            self.cibles = d["cibles"][indices]                 # points KaRIn (x, y, SSH) en m, complétés par des 0
        self.n_max = n_max or self.cibles.shape[1]

    def __len__(self):
        return len(self.entrees)

    def __getitem__(self, i):
        entree = np.zeros((self.N_t, 2 if self.use_sst else 1, self.n, self.n), dtype=np.float32)
        entree[self.t_nadir, 0] = normaliser(self.entrees[i], self.mean_ssh, self.std_ssh)
        if self.use_sst:
            entree[:, 1] = self._sst(i)
        return torch.from_numpy(entree), torch.from_numpy(self._cible(i))

    def _sst(self, i):
        """SST normalisée (N_t, n, n) autour du passage i, limitée aux jours demandés."""
        if self.sst is None:
            # mmap : on ne lit sur le disque que les jours demandés, sans charger tout le fichier.
            self.sst = np.load(f"{self.sst_prefix}_feuilles.npy", mmap_mode="r")
        debut = int(self.meta["jour_sst"].iat[i]) - self.t_nadir
        sst = normaliser(self.sst[int(self.meta["feuille"].iat[i]), debut:debut + self.N_t], self.mean_sst, self.std_sst)
        if self.sst_jours in ("j15", "passe"):
            sst[self.t_nadir + 1:] = 0
        if self.sst_jours == "j15":
            sst[:self.t_nadir] = 0
        return sst

    def _cible(self, i):
        """Points KaRIn du passage i : (N_t, n_max, 3), en pixels et SSH normalisée."""
        points = self.cibles[i]
        points = points[(points != 0).any(axis=1)]             # enlève les zéros ajoutés pour compléter
        if len(points) > self.n_max:
            tirage = np.random.default_rng(i).choice(len(points), self.n_max, replace=False)
            points = points[np.sort(tirage)]
        # Mètres -> pixels, même formule que NeurOST ; la ligne 0 est au nord.
        colonne = (points[:, 0] + 0.5 * self.L) * (self.n - 1) / self.L
        ligne = (0.5 * self.L - points[:, 1]) * (self.n - 1) / self.L
        ssh = (points[:, 2] - self.mean_ssh) / self.std_ssh
        cible = np.zeros((self.N_t, self.n_max, 3), dtype=np.float32)
        cible[self.t_nadir, :len(points)] = np.column_stack((colonne, ligne, ssh))
        return cible
