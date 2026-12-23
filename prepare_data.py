"""Transforme les données DeepDarts en dataset YOLO.

Entrée :
    data/labels.pkl                 les annotations (une ligne = une photo)
    data/800/<session>/<photo>.JPG  les photos déjà découpées en 800 x 800

Sortie :
    data/yolo/images/<lot>/         les photos
    data/yolo/labels/<lot>/         un .txt par photo
    data/yolo/dart.yaml             le fichier que lira YOLO
    verification/                   quelques photos avec les points dessinés

Lancer depuis DART_project :
    uv run python prepare_data.py
"""

import os
import shutil
from collections import Counter
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

# --- Réglages ---------------------------------------------------------------

LABELS = Path("data/labels.pkl")
PHOTOS = Path("data/800")
SORTIE = Path("data/yolo")
VERIFICATION = Path("verification")

TAILLE_BOX = 0.025  # 2,5 % de l'image, soit 20 px sur 800
CLASSE_POINTE = 4   # les classes 0 à 3 sont les 4 repères

# Sessions officielles de DeepDarts (dataloader.py). Le reste va dans train.
VAL = {
    "d1_02_06_2020", "d1_02_16_2020", "d1_02_22_2020",
    "d2_02_03_2021", "d2_02_05_2021",
}
TEST = {
    "d1_03_03_2020", "d1_03_19_2020", "d1_03_23_2020", "d1_03_27_2020",
    "d1_03_28_2020", "d1_03_30_2020", "d1_03_31_2020",
    "d2_03_03_2020", "d2_02_10_2021", "d2_02_03_2021_2",
}

ATTENDU = {
    "d1_train": 12000, "d1_val": 1000, "d1_test": 2000,
    "d2_train": 830, "d2_val": 70, "d2_test": 150,
}

YAML = """\
train: [images/d1_train, images/d2_train]
val: [images/d1_val, images/d2_val]
test: [images/d1_test, images/d2_test]

names:
  0: repere_5_20
  1: repere_17_3
  2: repere_8_11
  3: repere_13_6
  4: pointe
"""


# --- Les étapes, une fonction chacune ---------------------------------------

def trouver_lot(session):
    """'d1_02_06_2020' -> 'd1_val'"""
    dataset = session[:2]  # 'd1' ou 'd2'
    if session in VAL:
        return f"{dataset}_val"
    if session in TEST:
        return f"{dataset}_test"
    return f"{dataset}_train"


def touche_le_bord(x, y): # SI sors de la photo 
    """Vrai si la box de 20 px dépasse de l'image."""
    demi = TAILLE_BOX / 2
    return x < demi or x > 1 - demi or y < demi or y > 1 - demi


def lignes_yolo(points):
    """Points d'une photo -> lignes 'classe x y largeur hauteur'."""
    lignes = []
    for i, (x, y) in enumerate(points):
        classe = i if i < 4 else CLASSE_POINTE
        if classe == CLASSE_POINTE and touche_le_bord(x, y):
            continue  # fléchette hors cible : elle vaut 0 point
        lignes.append(f"{classe} {x:.6f} {y:.6f} {TAILLE_BOX} {TAILLE_BOX}")
    return lignes


def placer(source, destination):
    """Met la photo dans le dataset sans la recopier (lien), sinon la copie."""
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy(source, destination)


def dessiner(image, label, destination):
    """Relit le .txt et dessine ses points, pour vérifier ce que YOLO verra."""
    photo = Image.open(image).convert("RGB")
    crayon = ImageDraw.Draw(photo)
    largeur, hauteur = photo.size
    for ligne in label.read_text().splitlines():
        classe, x, y, l, h = ligne.split()
        cx, cy = float(x) * largeur, float(y) * hauteur
        dx, dy = float(l) * largeur / 2, float(h) * hauteur / 2
        couleur = "cyan" if int(classe) == CLASSE_POINTE else "yellow"
        crayon.rectangle([cx - dx, cy - dy, cx + dx, cy + dy], outline=couleur, width=2)
        crayon.text((cx + dx + 3, cy - dy), classe, fill=couleur)
    photo.save(destination)


# --- Programme principal ----------------------------------------------------

def main():
    df = pd.read_pickle(LABELS)
    print(f"{len(df)} photos annotées")

    # On repart de zéro à chaque lancement. Les originaux de data/800 restent.
    for dossier in (SORTIE, VERIFICATION):
        shutil.rmtree(dossier, ignore_errors=True)
    for lot in ATTENDU:
        (SORTIE / "images" / lot).mkdir(parents=True)
        (SORTIE / "labels" / lot).mkdir(parents=True)
    VERIFICATION.mkdir()

    photos_par_lot = Counter()
    points_retires = 0
    absentes = []
    sessions_dessinees = set()

    for ligne in df.itertuples():
        session, nom, points = ligne.img_folder, ligne.img_name, ligne.xy

        source = PHOTOS / session / nom
        if not source.exists():
            absentes.append(source)
            continue

        # La session est dans le nom : plusieurs sessions ont une IMG_1081.JPG.
        lot = trouver_lot(session)
        nouveau_nom = f"{session}_{nom}"
        image = SORTIE / "images" / lot / nouveau_nom
        label = (SORTIE / "labels" / lot / nouveau_nom).with_suffix(".txt")

        lignes = lignes_yolo(points)
        points_retires += len(points) - len(lignes)

        placer(source, image)
        label.write_text("\n".join(lignes) + "\n")
        photos_par_lot[lot] += 1

        # Une photo dessinée par session, la première qui a 3 fléchettes.
        if session not in sessions_dessinees and len(points) == 7:
            dessiner(image, label, VERIFICATION / f"{lot}_{nouveau_nom}")
            sessions_dessinees.add(session)

    (SORTIE / "dart.yaml").write_text(YAML)

    print()
    for lot, attendu in ATTENDU.items():
        trouve = photos_par_lot[lot]
        print(f"{lot:9} {trouve:6}  {'ok' if trouve == attendu else f'PROBLÈME, attendu {attendu}'}")
    print(f"\nPointes retirées (trop près du bord) : {points_retires}")
    print(f"Photos dessinées dans {VERIFICATION}/ : {len(sessions_dessinees)}")
    if absentes:
        print(f"\n{len(absentes)} photos introuvables, par exemple : {absentes[0]}")


if __name__ == "__main__":
    main()