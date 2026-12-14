<p align="center"><img src="assets/banner.svg" alt="Virtual Paint : dessiner dans l'air avec Python et OpenCV" width="100%"></p>

# Virtual Paint

Dessiner dans l'air devant sa webcam avec un objet de couleur (un stylo, un bouchon, un post-it…).
L'application repère l'objet dans chaque image du flux vidéo et trace sa trajectoire par-dessus la vidéo, dans la couleur de l'objet.

Mini-projet du module **R5.16 Applications graphiques**, BUT Informatique, Université de Lorraine.
Réalisé par **Ayat Merimi** et **Lana Schmitt**.

<p>
<img src="https://img.shields.io/badge/Python-3-1B1722?style=flat&logo=python&logoColor=white">
<img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=flat&logo=opencv&logoColor=white">
<img src="https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white">
</p>

## Fonctionnalités

- Détection automatique de 5 couleurs de marqueurs : bleu, vert, jaune, rouge, rose
- Plusieurs marqueurs peuvent dessiner en même temps, chacun dans sa couleur
- Pinceau ou gomme, crayon levé ou posé
- Choix du bout de l'objet qui dessine (haut, bas, gauche, droite)
- Réglage des couleurs avec des curseurs HSV ou d'un simple clic sur l'objet
- Sauvegarde du dessin en PNG (avec et sans la vidéo)

## Comment ça marche

Pour chaque image de la vidéo :

1. Miroir horizontal, pour dessiner naturellement face à la caméra
2. Flou gaussien pour réduire le bruit
3. Passage de BGR en **HSV** : la teinte reste à peu près la même à l'ombre ou en pleine lumière
4. Seuillage de chaque couleur (`cv.inRange`), avec un cas particulier pour le rouge, à cheval sur 0 et 179
5. Morphologie : ouverture 3×3 puis fermeture 5×5 pour nettoyer le masque
6. Plus grand contour (`cv.findContours`), puis son point extrême : le bout de l'objet
7. Lissage sur les 3 dernières positions pour un trait moins tremblant
8. Tracé du segment sur un calque, fusionné avec la vidéo

## Installation

```bash
pip install -r requirements.txt
```

## Utilisation

```bash
python virtual_paint.py            # caméra 0
python virtual_paint.py 1          # caméra 1
python virtual_paint.py video.mp4  # fichier vidéo
```

| Touche | Action |
|---|---|
| `espace` | lever / poser le crayon |
| `g` | pinceau / gomme |
| `o` | changer le bout utilisé |
| `1` à `5` | choisir la couleur à régler avec les curseurs |
| clic gauche | régler la couleur choisie sur l'objet cliqué |
| `c` | effacer le dessin |
| `s` | sauvegarder le dessin |
| `q` | quitter |

Trois fenêtres s'ouvrent : **Dessin** (le résultat), **Detection** (les objets repérés) et **Masque** (ce que voit l'algorithme), plus une fenêtre **Reglages** avec les curseurs.

## Technologies

Python · OpenCV · NumPy
