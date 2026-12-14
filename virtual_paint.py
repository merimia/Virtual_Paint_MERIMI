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


# ---------------------------------------------------------------------------
# Interface : trackbars
# ---------------------------------------------------------------------------
def creer_reglages():
    """Crée la fenêtre de réglages avec les trackbars."""
    cv.namedWindow(FENETRE_REGLAGES, cv.WINDOW_NORMAL)
    cv.resizeWindow(FENETRE_REGLAGES, 400, 420)
    # 6 trackbars HSV (TP2) : elles règlent la couleur choisie avec 1 à 5
    cv.createTrackbar("H min", FENETRE_REGLAGES, 0, 179, rien)
    cv.createTrackbar("H max", FENETRE_REGLAGES, 179, 179, rien)
    cv.createTrackbar("S min", FENETRE_REGLAGES, 0, 255, rien)
    cv.createTrackbar("S max", FENETRE_REGLAGES, 255, 255, rien)
    cv.createTrackbar("V min", FENETRE_REGLAGES, 0, 255, rien)
    cv.createTrackbar("V max", FENETRE_REGLAGES, 255, 255, rien)
    cv.createTrackbar("Aire min", FENETRE_REGLAGES, 150, 2000, rien)
    cv.createTrackbar("Rayon", FENETRE_REGLAGES, 5, 40, rien)
    # Trackbar utilisée comme interrupteur (TD1 - 3.2)
    cv.createTrackbar("Dessin ON/OFF", FENETRE_REGLAGES, 1, 1, rien)


def afficher_couleur_dans_reglages(c):
    """Place les 6 trackbars HSV sur les valeurs de la couleur c."""
    for i, canal in enumerate("HSV"):
        cv.setTrackbarPos(canal + " min", FENETRE_REGLAGES, int(c["min"][i]))
        cv.setTrackbarPos(canal + " max", FENETRE_REGLAGES, int(c["max"][i]))


def lire_reglages(c):
    """Lit les trackbars ; les valeurs HSV sont recopiées dans la couleur c."""
    t = lambda nom: cv.getTrackbarPos(nom, FENETRE_REGLAGES)
    c["min"] = [t("H min"), t("S min"), t("V min")]
    c["max"] = [t("H max"), t("S max"), t("V max")]
    return {
        "aire_min": t("Aire min"),
        "rayon": max(1, t("Rayon")),
        "actif": t("Dessin ON/OFF") == 1,
    }


# ---------------------------------------------------------------------------
# Traitement d'image
# ---------------------------------------------------------------------------
def convertir_hsv(frame):
    """Étapes 2 et 3 : flou gaussien puis passage en HSV."""
    flou = cv.GaussianBlur(frame, (5, 5), 0)
    return cv.cvtColor(flou, cv.COLOR_BGR2HSV)


def calculer_masque(hsv, c):
    """Étapes 4 et 5 : seuillage HSV de la couleur c puis morphologie."""
    hmin, smin, vmin = c["min"]
    hmax, smax, vmax = c["max"]
    if hmin <= hmax:
        masque = cv.inRange(hsv, np.array([hmin, smin, vmin]), np.array([hmax, smax, vmax]))
    else:
        # Teinte à cheval sur 0 (rouge) : [hmin, 179] OU [0, hmax]
        m1 = cv.inRange(hsv, np.array([hmin, smin, vmin]), np.array([179, smax, vmax]))
        m2 = cv.inRange(hsv, np.array([0, smin, vmin]), np.array([hmax, smax, vmax]))
        masque = cv.bitwise_or(m1, m2)
    # Ouverture (érosion puis dilatation) : supprime les petits points isolés.
    # Noyau 3x3 seulement, sinon un stylo fin serait effacé.
    masque = cv.morphologyEx(masque, cv.MORPH_OPEN, NOYAU_OUVERTURE)
    # Fermeture (dilatation puis érosion) : recolle les morceaux du stylo
    masque = cv.morphologyEx(masque, cv.MORPH_CLOSE, NOYAU_FERMETURE)
    return masque


def detecter_bout(masque, aire_min, direction):
    """Étapes 6 et 7 : renvoie (bout, contour) du plus grand objet ou (None, None).

    Le bout est le point extrême du contour dans la direction choisie,
    par ex. pour "haut" : le point du contour dont le y est le plus petit.
    """
    contours, _ = cv.findContours(masque, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    if len(contours) == 0:
        return None, None

    plus_grand = max(contours, key=cv.contourArea)
    if cv.contourArea(plus_grand) < aire_min:
        return None, None

    pts = plus_grand[:, 0, :]          # tableau (N, 2) des points (x, y)
    if direction == "haut":
        i = pts[:, 1].argmin()
    elif direction == "bas":
        i = pts[:, 1].argmax()
    elif direction == "gauche":
        i = pts[:, 0].argmin()
    else:
        i = pts[:, 0].argmax()
    bout = (int(pts[i, 0]), int(pts[i, 1]))
    return bout, plus_grand


def fusionner(frame, calque):
    """Étape 8 : superpose le calque de dessin sur la vidéo.

    Les pixels non noirs du calque remplacent ceux de la vidéo.
    """
    gris = cv.cvtColor(calque, cv.COLOR_BGR2GRAY)
    _, masque_dessin = cv.threshold(gris, 0, 255, cv.THRESH_BINARY)
    masque_inv = cv.bitwise_not(masque_dessin)
    fond = cv.bitwise_and(frame, frame, mask=masque_inv)     # vidéo sans les traits
    traits = cv.bitwise_and(calque, calque, mask=masque_dessin)
    return cv.add(fond, traits)


# ---------------------------------------------------------------------------
# Réglage par clic (facultatif, TD1 - gestion des événements souris)
# ---------------------------------------------------------------------------
def clic_reglage(event, x, y, flags, etat):
    """Clic gauche : règle la couleur choisie autour de la couleur cliquée."""
    if event != cv.EVENT_LBUTTONDOWN or etat["frame"] is None:
        return
    hsv = convertir_hsv(etat["frame"])
    h_img, w_img = hsv.shape[:2]
    zone = hsv[max(0, y - 4):min(h_img, y + 5), max(0, x - 4):min(w_img, x + 5)]
    h, s, v = [int(c) for c in np.median(zone.reshape(-1, 3), axis=0)]

    c = COULEURS[etat["choisie"]]
    c["min"] = [(h - MARGE_H) % 180, max(0, s - MARGE_S), max(0, v - MARGE_V)]
    c["max"] = [(h + MARGE_H) % 180, 255, 255]     # le modulo gère le rouge (H proche de 0)
    afficher_couleur_dans_reglages(c)
    print(f"Couleur '{c['nom']}' réglée sur le clic : HSV = ({h}, {s}, {v}) "
          f"-> MIN {c['min']} MAX {c['max']}")


# ---------------------------------------------------------------------------
# Affichage
# ---------------------------------------------------------------------------
def ecrire(image, texte, y, taille=0.6):
    """Texte blanc avec contour noir, lisible sur tous les fonds."""
    cv.putText(image, texte, (10, y), cv.FONT_HERSHEY_SIMPLEX, taille, (0, 0, 0), 3)
    cv.putText(image, texte, (10, y), cv.FONT_HERSHEY_SIMPLEX, taille, (255, 255, 255), 1)


def afficher_infos(image, r, gomme, crayon_leve, direction, choisie, fps):
    """Écrit l'état de l'application et la palette des couleurs détectables."""
    outil = "GOMME" if gomme else "PINCEAU"
    etat = "LEVE" if (crayon_leve or not r["actif"]) else "POSE"
    ecrire(image, f"{outil} | crayon {etat} | bout : {direction} | {fps:.0f} fps", 22)

    # Palette : un rond par couleur, la couleur réglée par les trackbars est entourée
    for i, c in enumerate(COULEURS):
        centre = (image.shape[1] - 25 - 30 * (len(COULEURS) - 1 - i), 18)
        cv.circle(image, centre, 11, c["trait"], -1)
        epaisseur = 3 if i == choisie else 1
        cv.circle(image, centre, 12, (255, 255, 255), epaisseur)
    ecrire(image, f"reglage HSV : {COULEURS[choisie]['nom']} (touches 1-5)", 45, 0.5)

    ecrire(image, "q:quitter c:effacer espace:crayon g:gomme o:bout s:sauver",
           image.shape[0] - 10, 0.45)


# ---------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------
def main():
    # Source : caméra (nombre) ou fichier vidéo (chemin)
    source = 0
    if len(sys.argv) > 1:
        source = int(sys.argv[1]) if sys.argv[1].isdigit() else sys.argv[1]

    cap = cv.VideoCapture(source)
    if not cap.isOpened():
        print("Impossible d'ouvrir la source vidéo :", source)
        sys.exit(1)

    ret, frame = cap.read()
    if not ret:
        print("Impossible de lire une image.")
        sys.exit(1)

    calque = np.zeros_like(frame)          # calque de dessin noir

    etat = {"frame": None, "choisie": 0}
    creer_reglages()
    afficher_couleur_dans_reglages(COULEURS[0])
    cv.namedWindow(FENETRE_MASQUE)
    cv.namedWindow(FENETRE_DETECTION)
    cv.namedWindow(FENETRE_DESSIN)
    cv.setMouseCallback(FENETRE_DETECTION, clic_reglage, etat)
    cv.setMouseCallback(FENETRE_DESSIN, clic_reglage, etat)

    # Pour chaque couleur : dernière position tracée et historique (lissage).
    # Plusieurs marqueurs de couleurs différentes peuvent dessiner en même temps.
    point_prec = [None] * len(COULEURS)
    historique = [[] for _ in COULEURS]
    gomme = False
    crayon_leve = False
    direction = "haut"
    t_prec = time.time()
    fps = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Fin du flux vidéo.")
            break

        frame = cv.flip(frame, 1)                 # 1. effet miroir
        etat["frame"] = frame
        r = lire_reglages(COULEURS[etat["choisie"]])
        touche = cv.waitKey(1) & 0xFF

        hsv = convertir_hsv(frame)                                   # 2 et 3
        detection = frame.copy()
        masque_total = np.zeros(frame.shape[:2], np.uint8)
        points = []                                                  # curseurs à afficher

        for k, c in enumerate(COULEURS):
            masque = calculer_masque(hsv, c)                         # 4 et 5
            masque_total = cv.bitwise_or(masque_total, masque)
            bout, contour = detecter_bout(masque, r["aire_min"], direction)   # 6 et 7

            if bout is None:
                # Marqueur absent : on ne relie pas au prochain point détecté
                point_prec[k] = None
                historique[k] = []
                continue

            # Lissage : moyenne des dernières positions
            historique[k].append(bout)
            historique[k] = historique[k][-NB_POINTS_LISSAGE:]
            point = (int(np.mean([p[0] for p in historique[k]])),
                     int(np.mean([p[1] for p in historique[k]])))
            points.append(point)

            # Affichage de la détection (comme la figure 8 du sujet)
            x, y, w, h = cv.boundingRect(contour)
            cv.rectangle(detection, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv.drawContours(detection, [contour], -1, c["trait"], 1)
            cv.circle(detection, point, 6, (0, 0, 255), -1)
            cv.putText(detection, c["nom"], (x, max(15, y - 6)),
                       cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            # 8. Tracé sur le calque, avec la couleur du marqueur
            if r["actif"] and not crayon_leve:
                if gomme:
                    trait_couleur, epaisseur = (0, 0, 0), r["rayon"] * 4
                else:
                    trait_couleur, epaisseur = c["trait"], r["rayon"] * 2
                pp = point_prec[k]
                if pp is not None and np.hypot(point[0] - pp[0], point[1] - pp[1]) < SAUT_MAX:
                    cv.line(calque, pp, point, trait_couleur, epaisseur)
                else:
                    cv.circle(calque, point, epaisseur // 2, trait_couleur, -1)
                point_prec[k] = point
            else:
                point_prec[k] = None

        dessin = fusionner(frame, calque)
        for point in points:
            cv.circle(dessin, point, r["rayon"] * (2 if gomme else 1) + 3, (255, 255, 255), 1)

        t = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(t - t_prec, 1e-6))
        t_prec = t
        afficher_infos(dessin, r, gomme, crayon_leve, direction, etat["choisie"], fps)

        cv.imshow(FENETRE_MASQUE, masque_total)
        cv.imshow(FENETRE_DETECTION, detection)
        cv.imshow(FENETRE_DESSIN, dessin)

        if touche == ord("q"):
            break
        elif touche == ord("c"):
            calque[:] = 0
            point_prec = [None] * len(COULEURS)
        elif touche == ord(" "):
            crayon_leve = not crayon_leve
            point_prec = [None] * len(COULEURS)
        elif touche == ord("g"):
            gomme = not gomme
        elif touche == ord("o"):
            direction = DIRECTIONS[(DIRECTIONS.index(direction) + 1) % len(DIRECTIONS)]
            historique = [[] for _ in COULEURS]
            point_prec = [None] * len(COULEURS)
        elif ord("1") <= touche < ord("1") + len(COULEURS):
            etat["choisie"] = touche - ord("1")
            afficher_couleur_dans_reglages(COULEURS[etat["choisie"]])
            print("Réglage de la couleur :", COULEURS[etat["choisie"]]["nom"])
        elif touche == ord("s"):
            nom = time.strftime("dessin_%Y%m%d_%H%M%S")
            cv.imwrite(nom + ".png", dessin)          # dessin + vidéo
            cv.imwrite(nom + "_seul.png", calque)     # dessin seul
            print("Dessin sauvegardé :", nom + ".png")

    cap.release()
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()