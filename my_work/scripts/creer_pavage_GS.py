"""ÉTAPE 1 du jeu B : pave la boîte Gulf Stream (80°W-40°W, 30°N-45°N) en feuilles NeurOST qui ne se chevauchent pas.

Une feuille NeurOST fait toujours 960 km x 960 km (128 cases de 7,5 km) : c'est l'échelle apprise par le réseau.
- 2 rangées de feuilles, espacées de 960 km du sud au nord, centrées sur la boîte en latitude ;
- dans chaque rangée, des feuilles espacées de 960 km d'ouest en est (l'écart en degrés grandit vers le nord),
  centrées sur la boîte en longitude, assez nombreuses pour couvrir les 40° de longitude.
Les feuilles sont carrées sur leur propre plan tangent : sur la sphère, deux voisines se touchent presque
sans se recouvrir. Le petit recouvrement qui reste est supprimé par construire_dataset_GS.py --partition
(chaque mesure n'est donnée qu'à une seule feuille).
Sortie : my_work/donnees/coord_grids_GS_pavage.npy, même format que input_data/coord_grids_gulfstream.npy :
(n_feuilles, 128, 128, 2), dernier axe = (lon, lat) du centre de chaque case, ligne 0 au nord.
Lancer depuis la racine du projet :  python my_work/scripts/creer_pavage_GS.py
"""
import sys

import numpy as np

# Pour importer le code de NeurOST (dossier src/).
sys.path.append("/home/nora/projects/NeurOST")
# xyz2ll : l'inverse de ll2xyz. Il prend un point (x, y) du plan tangent (en mètres) et rend sa lon/lat.
# Les deux « transformer » sont les convertisseurs pyproj lon/lat <-> coordonnées 3D de la Terre que NeurOST utilise.
from src.interp_utils import xyz2ll, transformer_ll2xyz, transformer_xyz2ll

# La boîte demandée, en degrés (longitudes négatives = ouest).
LON_MIN, LON_MAX, LAT_MIN, LAT_MAX = -80, -40, 30, 45
# Autre boîte (facultatif) :  python creer_pavage_GS.py <lon_min> <lon_max> <lat_min> <lat_max> <sortie.npy>
if len(sys.argv) > 5:
    LON_MIN, LON_MAX, LAT_MIN, LAT_MAX = (float(v) for v in sys.argv[1:5])
# Côté d'une feuille (m) et nombre de cases par côté : imposés par NeurOST, on n'y touche pas.
L, N = 960e3, 128
DX = L / N                                        # taille d'une case : 7 500 m
# Un degré de latitude vaut ~111,2 km partout. Un degré de longitude vaut 111,2 km × cos(latitude) :
# les méridiens se rapprochent vers le pôle.
KM_PAR_DEGRE = 111.2
SORTIE = sys.argv[5] if len(sys.argv) > 5 else "/home/nora/projects/NeurOST/my_work/donnees/coord_grids_GS_pavage.npy"

# ---------- 1. La grille d'une feuille sur son plan tangent (la même pour toutes les feuilles) ----------
# Centres des cases en mètres, le (0, 0) étant le centre de la feuille.
# Colonnes : de l'ouest (-476 250 m) vers l'est (+476 250 m), comme NeurOST.
x_cases = -L / 2 + DX / 2 + DX * np.arange(N)
# Lignes : du nord (+476 250 m) vers le sud, car dans NeurOST la ligne 0 est en haut (convention rot90).
y_cases = L / 2 - DX / 2 - DX * np.arange(N)
# Tableaux 128 x 128 : X[i, j] = x de la colonne j, Y[i, j] = y de la ligne i.
X, Y = np.meshgrid(x_cases, y_cases)


def grille(lon0, lat0):
    """(128, 128, 2) : lon, lat de chaque case de la feuille centrée en (lon0, lat0)."""
    # On pose la grille sur le plan tangent à la Terre au point (longitude 0, latitude lat0),
    # et xyz2ll rend la lon/lat de chacune des 16 384 cases (ravel = mise à plat en une liste).
    lat, lon = xyz2ll(X.ravel(), Y.ravel(), 0, lat0, 0, 0, transformer_ll2xyz, transformer_xyz2ll)
    # Décaler en longitude ne change pas la forme de la feuille : on construit à lon 0 puis on ajoute lon0.
    # C'est ce que fait projeter() dans l'autre sens, en recentrant les longitudes autour de lon0.
    # (+180) % 360 - 180 ramène le résultat entre -180 et 180.
    lon = (lon + lon0 + 180) % 360 - 180
    # On remet en 128 x 128 et on empile (lon, lat) sur un dernier axe, comme les grilles de NeurOST.
    return np.stack([lon.reshape(N, N), lat.reshape(N, N)], axis=-1)


# ---------- 2. Les rangées (du sud au nord) ----------
# Deux rangées voisines doivent être espacées de 960 km : en latitude, c'est 960 / 111,2 = 8,63°.
pas_lat = L / 1e3 / KM_PAR_DEGRE
# Combien de rangées pour couvrir les 15° de la boîte : 15 / 8,63 = 1,7, arrondi au-dessus -> 2.
n_rangees = int(np.ceil((LAT_MAX - LAT_MIN) / pas_lat))
# Latitudes des centres des rangées, placées symétriquement autour du milieu de la boîte (37,5°N) :
# (np.arange(2) - 0,5) = [-0,5, +0,5] -> 37,5 ∓ 4,32 = 33,18°N et 41,82°N.
# Les 2 rangées couvrent 17,3°, un peu plus que les 15° de la boîte : le surplus déborde de ~1° au nord et au sud.
lat_centres = (LAT_MIN + LAT_MAX) / 2 + pas_lat * (np.arange(n_rangees) - (n_rangees - 1) / 2)

# ---------- 3. Les feuilles de chaque rangée (d'ouest en est) ----------
grilles, centres = [], []
for lat0 in lat_centres:
    # À cette latitude, 960 km d'ouest en est valent plus de degrés de longitude qu'à l'équateur :
    # 960 / (111,2 × cos 33,18°) = 10,3° pour la rangée sud, 960 / (111,2 × cos 41,82°) = 11,6° pour la rangée nord.
    pas_lon = L / 1e3 / (KM_PAR_DEGRE * np.cos(np.radians(lat0)))
    # Combien de feuilles pour couvrir les 40° de longitude : 40 / 10,3 = 3,9 -> 4 ; 40 / 11,6 = 3,5 -> 4.
    n_col = int(np.ceil((LON_MAX - LON_MIN) / pas_lon))
    # Longitudes des centres, symétriques autour du milieu de la boîte (60°W), même logique que les rangées.
    for lon0 in (LON_MIN + LON_MAX) / 2 + pas_lon * (np.arange(n_col) - (n_col - 1) / 2):
        grilles.append(grille(lon0, lat0))       # la grille lon/lat de cette feuille
        centres.append((lon0, lat0))
        print(f"feuille {len(grilles) - 1} : centre {lon0:7.2f}° lon {lat0:6.2f}° lat", flush=True)

# ---------- 4. Sauvegarde, au format des grilles de NeurOST ----------
grilles = np.array(grilles, dtype=np.float32)    # (8, 128, 128, 2)
np.save(SORTIE, grilles)
print("écrit", SORTIE, grilles.shape)
# L'emprise réelle couverte : un peu plus grande que la boîte, puisque les feuilles débordent.
print(f"emprise : lon {grilles[..., 0].min():.1f} à {grilles[..., 0].max():.1f}, "
      f"lat {grilles[..., 1].min():.1f} à {grilles[..., 1].max():.1f}")
