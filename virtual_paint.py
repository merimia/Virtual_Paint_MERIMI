"""
R516 - Applications graphiques - TP4 Mini-projet
Thématique 8 : Virtual Paint sur flux vidéo avec détection d'un objet marqueur.

Principe (comme la figure 8 du sujet) : l'application connaît plusieurs
couleurs de marqueurs (bleu, vert, jaune, rouge, rose). Dans chaque image du
flux vidéo, elle cherche ces couleurs dans l'espace HSV ; dès qu'un marqueur
apparaît il est détecté (pas de calibration), on prend son bout et on dessine
sa trajectoire avec la couleur du marqueur, par-dessus la vidéo.

Chaîne de traitement appliquée à chaque image :
    1. Miroir horizontal (plus naturel pour dessiner face à la caméra)
    2. Flou gaussien (réduction du bruit)
    3. Conversion BGR -> HSV
    4. Pour chaque couleur de marqueur : seuillage dans l'intervalle
       [MIN, MAX] (cv.inRange) -> masque binaire (TP2 - détection par la couleur)
    5. Morphologie : ouverture 3x3 (enlève les points isolés) puis
       fermeture 5x5 (recolle les morceaux du marqueur)
    6. Contours (cv.findContours) : on garde le plus grand
    7. Point extrême du contour (le bout du marqueur)
    8. Tracé d'un segment entre la position précédente et la position
       actuelle sur un calque, puis fusion du calque avec la vidéo

Pourquoi HSV ?
    La teinte (H) est séparée de la luminosité (V) : une même couleur garde à
    peu près le même H à l'ombre ou en pleine lumière, alors qu'en BGR les
    trois canaux changent. La saturation (S) minimale élimine les zones
    grises / blanches / noires du décor.

Utilisation :
    python virtual_paint.py            -> caméra 0
    python virtual_paint.py 1          -> caméra 1
    python virtual_paint.py video.mp4  -> fichier vidéo

Touches :
    q : quitter                  c : effacer le dessin
    espace : lever / poser le crayon
    g : pinceau / gomme          o : changer le bout utilisé (haut/bas/gauche/droite)
    1 à 5 : choisir la couleur réglée par les trackbars HSV
    s : sauvegarder le dessin (PNG)
    clic gauche : régler la couleur choisie sur le marqueur cliqué
"""

import sys
import time

import cv2 as cv
import numpy as np

# ---------------------------------------------------------------------------
# Paramètres
# ---------------------------------------------------------------------------
FENETRE_REGLAGES = "Reglages"
FENETRE_MASQUE = "Masque"
FENETRE_DETECTION = "Detection"
FENETRE_DESSIN = "Dessin"

# Couleurs de marqueurs connues.
# Dans OpenCV : H va de 0 à 179, S et V de 0 à 255.
# "trait" est la couleur (BGR) utilisée pour dessiner.
# Le rouge est à cheval sur 0 et 179 : on l'indique avec H min > H max.
COULEURS = [
    {"nom": "bleu",  "min": [90, 80, 50],   "max": [130, 255, 255], "trait": (255, 50, 0)},
    {"nom": "vert",  "min": [40, 70, 50],   "max": [85, 255, 255],  "trait": (0, 200, 0)},
    {"nom": "jaune", "min": [20, 110, 110], "max": [35, 255, 255],  "trait": (0, 230, 255)},
    {"nom": "rouge", "min": [170, 150, 70], "max": [8, 255, 255],   "trait": (0, 0, 255)},
    {"nom": "rose",  "min": [135, 80, 60],  "max": [169, 255, 255], "trait": (200, 0, 220)},
]

NB_POINTS_LISSAGE = 3        # moyenne des dernières positions (trait moins tremblant)
SAUT_MAX = 150               # au-delà de cette distance (px) on ne relie pas les points
MARGE_H, MARGE_S, MARGE_V = 10, 70, 70   # marges utilisées par le réglage par clic

NOYAU_OUVERTURE = np.ones((3, 3), np.uint8)
NOYAU_FERMETURE = np.ones((5, 5), np.uint8)

DIRECTIONS = ["haut", "bas", "gauche", "droite"]


def rien(x):
    """Callback vide pour les trackbars (comme dans le TD1)."""
    pass


