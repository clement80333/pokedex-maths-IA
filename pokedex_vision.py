"""Niveaux 2 et 3 : description d'une image et modèles entraînés dessus.

Les méthodes sont celles du cours (Fondements maths de l'IA, partie Samet) :
pas de réseau de neurones, des caractéristiques calculées à la main, puis
StandardScaler, ACP, KPPV, régression logistique et forêt aléatoire.

Caractéristiques extraites de chaque image (redimensionnée en 96 x 96) :
- histogramme teinte x saturation des pixels hors fond (la couleur porte
  beaucoup d'information sur le type : Feu = rouge/orange, Plante = vert...) ;
- histogramme de luminosité, moyennes et écarts-types RVB, part de l'image
  occupée par le Pokémon ;
- histogramme de couleur de la zone centrale (là où se trouve le Pokémon) ;
- histogrammes d'orientation des contours (forme / silhouette), sur une
  grille 4 x 4 puis 8 x 8.
"""

from pathlib import Path

import numpy as np
from PIL import Image

TAILLE = 96
EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp"}
# Certains dossiers du dataset Kaggle n'ont pas le même nom que dans le CSV.
ALIAS_DOSSIERS = {"MrMime": "Mr. Mime", "Farfetchd": "Farfetch'd"}
# Un fichier par modèle (chaque fichier reste sous la limite de 100 Mo de GitHub).
DOSSIER_MODELES = Path(__file__).with_name("modeles_images")
FICHIERS_MODELES = ("identification", "type1", "type2", "infos")


def ouvrir_image(source):
    """Ouvre une image (chemin ou PIL) en RVB, la transparence devient blanche."""
    image = source if isinstance(source, Image.Image) else Image.open(source)
    if getattr(image, "is_animated", False):
        image.seek(0)
    if image.mode in ("RGBA", "LA", "P"):
        image = image.convert("RGBA")
        fond = Image.new("RGBA", image.size, (255, 255, 255, 255))
        fond.alpha_composite(image)
        image = fond
    return image.convert("RGB")


def _histogramme_orientations(gris, cellules, nombre_classes=9):
    """Histogramme des orientations du gradient, pondéré par sa norme."""
    gx = np.zeros_like(gris)
    gy = np.zeros_like(gris)
    gx[:, 1:-1] = gris[:, 2:] - gris[:, :-2]
    gy[1:-1] = gris[2:] - gris[:-2]
    norme = np.hypot(gx, gy)
    orientation = (np.arctan2(gy, gx) % np.pi) / np.pi
    pas = gris.shape[0] // cellules
    resultat = []
    for i in range(cellules):
        for j in range(cellules):
            zone = (slice(i * pas, (i + 1) * pas), slice(j * pas, (j + 1) * pas))
            histo = np.histogram(
                orientation[zone].ravel(), bins=nombre_classes, range=(0, 1),
                weights=norme[zone].ravel(),
            )[0]
            resultat.append(histo / (np.linalg.norm(histo) + 1e-6))
    return np.concatenate(resultat)


def extraire_caracteristiques(source):
    """Transforme une image en un vecteur de 855 caractéristiques numériques."""
    image = ouvrir_image(source).resize((TAILLE, TAILLE))
    rvb = np.asarray(image, dtype=np.float32) / 255
    tsv = np.asarray(image.convert("HSV"), dtype=np.float32) / 255
    teinte, saturation, valeur = tsv[..., 0], tsv[..., 1], tsv[..., 2]

    # Masque grossier du Pokémon : on retire le fond blanc / très clair.
    masque = ~((saturation < 0.12) & (valeur > 0.88))
    if masque.sum() < 100:
        masque[:] = True

    morceaux = []
    histo = np.histogram2d(
        teinte[masque], saturation[masque], bins=[24, 4],
        range=[[0, 1], [0, 1]],
    )[0].ravel()
    morceaux.append(histo / histo.sum())
    histo = np.histogram(valeur[masque], bins=8, range=(0, 1))[0]
    morceaux.append(histo / histo.sum())

    centre = slice(TAILLE // 4, 3 * TAILLE // 4)
    masque_centre = masque[centre, centre]
    histo = np.histogram2d(
        teinte[centre, centre][masque_centre],
        saturation[centre, centre][masque_centre],
        bins=[12, 2], range=[[0, 1], [0, 1]],
    )[0].ravel()
    morceaux.append(histo / max(histo.sum(), 1))

    pixels = rvb[masque]
    morceaux.append(pixels.mean(axis=0))
    morceaux.append(pixels.std(axis=0))
    morceaux.append([masque.mean()])

    gris = rvb.mean(axis=2)
    morceaux.append(_histogramme_orientations(gris, 4))
    morceaux.append(_histogramme_orientations(gris, 8) * 0.5)
    return np.concatenate([np.ravel(m) for m in morceaux]).astype(np.float32)


def lister_images(dossier):
    """Retourne (chemins, noms de Pokémon) pour un dossier « un Pokémon = un dossier »."""
    chemins, noms = [], []
    for sous_dossier in sorted(Path(dossier).iterdir()):
        if not sous_dossier.is_dir():
            continue
        nom = ALIAS_DOSSIERS.get(sous_dossier.name, sous_dossier.name)
        for fichier in sorted(sous_dossier.iterdir()):
            if fichier.suffix.lower() in EXTENSIONS:
                chemins.append(fichier)
                noms.append(nom)
    return chemins, noms


def signature_doublon(source):
    """Miniature très grossière : deux images identiques ont la même signature."""
    image = ouvrir_image(source).resize((24, 24))
    return (np.asarray(image, dtype=np.float32) / 255 * 16).astype(np.uint8).tobytes()


class ModelesImages:
    """Charge les modèles entraînés par entrainer_modeles_images.py et prédit."""

    def __init__(self, dossier=DOSSIER_MODELES):
        import joblib

        dossier = Path(dossier)
        self.identification = joblib.load(dossier / "identification.joblib")
        self.type1 = joblib.load(dossier / "type1.joblib")
        self.type2 = joblib.load(dossier / "type2.joblib")
        infos = joblib.load(dossier / "infos.joblib")
        self.types_par_pokemon = infos["types_par_pokemon"]
        self.resultats = infos.get("resultats", {})

    @staticmethod
    def disponible(dossier=DOSSIER_MODELES):
        return all(
            (Path(dossier) / f"{nom}.joblib").is_file() for nom in FICHIERS_MODELES
        )

    @staticmethod
    def _classement(modele, x):
        probas = modele.predict_proba(x)[0]
        ordre = np.argsort(probas)[::-1]
        return [(str(modele.classes_[i]), float(probas[i])) for i in ordre]

    def analyser(self, source, nombre_propositions=3):
        """Identifie le Pokémon (niveau 3) et estime ses types (niveau 2)."""
        x = extraire_caracteristiques(source).reshape(1, -1)
        propositions = self._classement(self.identification, x)
        scores_type1 = self._classement(self.type1, x)
        scores_type2 = self._classement(self.type2, x)

        types_predits = [scores_type1[0][0]]
        type2 = scores_type2[0][0]
        if type2 not in ("Aucun", types_predits[0]):
            types_predits.append(type2)
        return {
            "propositions": propositions[:nombre_propositions],
            "scores_types": scores_type1,
            "scores_type2": scores_type2,
            "types_predits": types_predits,
        }
