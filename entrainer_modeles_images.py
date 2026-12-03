"""Niveaux 2 et 3 : comparaison des modèles sur les images, puis entraînement final.

Utilisation (depuis le dossier du projet) :
    python entrainer_modeles_images.py "chemin/vers/données/pokemon"
    python entrainer_modeles_images.py "chemin/vers/données/pokemon" --sans-comparaison

Le dossier contient un sous-dossier par Pokémon (dataset Kaggle « Pokemon
Images First Generation »). Le script :
1. calcule les caractéristiques de chaque image (pokedex_vision.py) ;
2. retire les doublons (même image enregistrée en .jpg et en .png...),
   sinon une même image pourrait être à la fois en entraînement et en test ;
3. compare KPPV, régression logistique et forêt aléatoire selon deux
   protocoles (images inédites / Pokémon inédits) ;
4. entraîne les modèles retenus sur toutes les images et les enregistre dans
   le dossier modeles_images/, lu par l'application.

Toutes les fonctions sont aussi utilisées par le notebook niveaux_2_3.ipynb.
"""

import argparse
import csv
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pokedex_vision import (
    DOSSIER_MODELES,
    extraire_caracteristiques,
    lister_images,
    signature_doublon,
)

GRAINE = 42
CSV = Path(__file__).with_name("pokemon.csv")
CACHE = Path(__file__).with_name("caracteristiques_images.npz")


# --------------------------------------------------------------- données
def _decrire(chemin):
    try:
        return extraire_caracteristiques(chemin), signature_doublon(chemin)
    except Exception:  # image illisible / corrompue : ignorée
        return None, None


def charger_caracteristiques(dossier, cache=CACHE):
    """Retourne X (caractéristiques), noms, après suppression des doublons."""
    if cache and Path(cache).is_file():
        donnees = np.load(cache, allow_pickle=False)
        return donnees["X"], donnees["noms"]

    chemins, noms = lister_images(dossier)
    print(f"{len(chemins)} images trouvées, calcul des caractéristiques…")
    debut = time.time()
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        sorties = list(pool.map(_decrire, chemins, chunksize=64))

    vus, X, etiquettes = set(), [], []
    ignorees = doublons = 0
    for (vecteur, signature), nom in zip(sorties, noms):
        if vecteur is None:
            ignorees += 1
            continue
        if signature in vus:
            doublons += 1
            continue
        vus.add(signature)
        X.append(vecteur)
        etiquettes.append(nom)
    X = np.stack(X)
    etiquettes = np.array(etiquettes)
    print(
        f"  {len(etiquettes)} images gardées, {doublons} doublons retirés, "
        f"{ignorees} illisibles ({time.time() - debut:.0f} s)"
    )
    if cache:
        np.savez_compressed(cache, X=X, noms=etiquettes)
    return X, etiquettes


def types_par_pokemon(chemin_csv=CSV):
    with open(chemin_csv, encoding="utf-8-sig", newline="") as fichier:
        return {
            ligne["Name"]: (ligne["Type 1"], ligne["Type 2"] or None)
            for ligne in csv.DictReader(fichier)
        }


# --------------------------------------------------------------- modèles
def modeles_candidats():
    """Les trois familles du cours. Le KPPV et la RegLog ont besoin de
    StandardScaler (distances / pénalisation) ; l'ACP réduit les 855
    caractéristiques à quelques dizaines d'axes. La forêt n'en a pas besoin."""
    return {
        "KPPV": make_pipeline(
            StandardScaler(), PCA(80, random_state=0),
            KNeighborsClassifier(n_neighbors=10, weights="distance"),
        ),
        "Régression logistique": make_pipeline(
            StandardScaler(), PCA(150, random_state=0),
            LogisticRegression(max_iter=1000, C=0.1, class_weight="balanced"),
        ),
        "Forêt aléatoire": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", min_samples_leaf=2,
            n_jobs=-1, random_state=0,
        ),
    }


def foret_finale():
    return RandomForestClassifier(
        n_estimators=200, class_weight="balanced", min_samples_leaf=2,
        n_jobs=-1, random_state=0,
    )


# -------------------------------------------------------------- métriques
def metriques_types(noms_reels, types_predits, table_types):
    """types_predits : liste de tuples (type1, type2 ou None)."""
    vrais_t1 = [table_types[n][0] for n in noms_reels]
    pred_t1 = [t[0] for t in types_predits]
    vrais_ensembles = [set(filter(None, table_types[n])) for n in noms_reels]
    pred_ensembles = [set(filter(None, t)) for t in types_predits]
    un_type_ok = np.array(
        [p[0] in v for p, v in zip(types_predits, vrais_ensembles)]
    )
    par_pokemon = defaultdict(list)
    for nom, ok in zip(noms_reels, un_type_ok):
        par_pokemon[nom].append(ok)
    return {
        "exactitude_type1": accuracy_score(vrais_t1, pred_t1),
        "f1_macro_type1": f1_score(vrais_t1, pred_t1, average="macro"),
        "un_type_correct": float(un_type_ok.mean()),
        "types_exacts": float(np.mean(
            [p == v for p, v in zip(pred_ensembles, vrais_ensembles)]
        )),
        # Couverture : part des Pokémon dont au moins la moitié des images
        # reçoivent un type correct (exigence « grand nombre de Pokémon »).
        "couverture": float(np.mean(
            [np.mean(v) >= 0.5 for v in par_pokemon.values()]
        )),
        "pire_pokemon": sorted(
            (float(np.mean(v)), n) for n, v in par_pokemon.items()
        )[:10],
    }


def metriques_identification(noms_reels, noms_predits):
    par_pokemon = defaultdict(list)
    for reel, predit in zip(noms_reels, noms_predits):
        par_pokemon[reel].append(reel == predit)
    return {
        "exactitude": accuracy_score(noms_reels, noms_predits),
        "f1_macro": f1_score(noms_reels, noms_predits, average="macro"),
        "couverture": float(np.mean(
            [np.mean(v) >= 0.5 for v in par_pokemon.values()]
        )),
    }


# ---------------------------------------------------------- méthodes types
def predire_types_direct(modele_t1, modele_t2, X):
    """Approche A (niveau 2) : un classifieur pour Type 1, un pour Type 2."""
    t1 = modele_t1.predict(X)
    t2 = modele_t2.predict(X)
    return [(a, None if b in ("Aucun", a) else b) for a, b in zip(t1, t2)]


def predire_types_via_identification(modele_id, X, table_types):
    """Approche B : on reconnaît le Pokémon puis on lit ses types dans le CSV."""
    return [table_types[n] for n in modele_id.predict(X)]


def entrainer_types_direct(modele, X, noms, table_types):
    from sklearn.base import clone

    t1 = np.array([table_types[n][0] for n in noms])
    t2 = np.array([table_types[n][1] or "Aucun" for n in noms])
    m1 = clone(modele).fit(X, t1)
    m2 = clone(modele).fit(X, t2)
    return m1, m2


# ------------------------------------------------------------ comparaison
def comparer(X, noms, table_types, afficher=print):
    """Compare les modèles selon deux protocoles et renvoie un tableau."""
    resultats = []
    index = np.arange(len(noms))
    protocoles = {
        # P1 : 25 % des images de test, stratifié par Pokémon -> chaque
        # Pokémon est vu en entraînement, mais pas ces images-là.
        "P1 images inédites": train_test_split(
            index, test_size=0.25, stratify=noms, random_state=GRAINE
        ),
        # P2 : un pli de GroupKFold -> les Pokémon de test ne sont jamais
        # vus à l'entraînement (vraie généralisation à de nouveaux Pokémon).
        "P2 Pokémon inédits": next(
            GroupKFold(n_splits=5).split(X, noms, groups=noms)
        ),
    }
    for protocole, (entrainement, test) in protocoles.items():
        for nom_modele, modele in modeles_candidats().items():
            debut = time.time()
            m1, m2 = entrainer_types_direct(
                modele, X[entrainement], noms[entrainement], table_types
            )
            types = predire_types_direct(m1, m2, X[test])
            ligne = {"protocole": protocole, "tache": "Types (direct)",
                     "modele": nom_modele}
            ligne.update(metriques_types(noms[test], types, table_types))
            resultats.append(ligne)
            afficher(_resume(ligne, time.time() - debut))

            if protocole.startswith("P1"):
                from sklearn.base import clone

                debut = time.time()
                mid = clone(modele).fit(X[entrainement], noms[entrainement])
                predits = mid.predict(X[test])
                ligne = {"protocole": protocole, "tache": "Identification",
                         "modele": nom_modele}
                ligne.update(metriques_identification(noms[test], predits))
                resultats.append(ligne)
                afficher(_resume(ligne, time.time() - debut))

                ligne = {"protocole": protocole,
                         "tache": "Types (via identification)",
                         "modele": nom_modele}
                ligne.update(metriques_types(
                    noms[test], [table_types[n] for n in predits], table_types
                ))
                resultats.append(ligne)
                afficher(_resume(ligne, 0))
    return resultats


def _resume(ligne, duree):
    morceaux = [f"{ligne['protocole']:20s} {ligne['tache']:27s} {ligne['modele']:22s}"]
    for cle in ("exactitude", "exactitude_type1", "f1_macro", "f1_macro_type1",
                "un_type_correct", "types_exacts", "couverture"):
        if cle in ligne:
            morceaux.append(f"{cle}={ligne[cle]:.3f}")
    morceaux.append(f"({duree:.0f} s)")
    return "  ".join(morceaux)


# ------------------------------------------------------- entraînement final
def entrainer_final(X, noms, table_types, resultats=None):
    """Forêt aléatoire pour l'identification et pour les types (choix
    justifié par la comparaison : meilleure exactitude, F1 macro et
    couverture en P1)."""
    print("Entraînement final sur toutes les images…")
    index = np.arange(len(noms))
    entrainement, test = train_test_split(
        index, test_size=0.25, stratify=noms, random_state=GRAINE
    )
    # Scores de test du modèle final (estimés avant le réentraînement complet)
    mid = foret_finale().fit(X[entrainement], noms[entrainement])
    m1, m2 = entrainer_types_direct(
        foret_finale(), X[entrainement], noms[entrainement], table_types
    )
    scores = {
        "identification_exactitude": metriques_identification(
            noms[test], mid.predict(X[test]))["exactitude"],
        "type_direct_exactitude": metriques_types(
            noms[test], predire_types_direct(m1, m2, X[test]), table_types
        )["exactitude_type1"],
        "nombre_images": int(len(noms)),
        "nombre_pokemon": int(len(set(noms))),
    }

    identification = foret_finale().fit(X, noms)
    type1, type2 = entrainer_types_direct(foret_finale(), X, noms, table_types)
    DOSSIER_MODELES.mkdir(exist_ok=True)
    fichiers = {
        "identification": identification,
        "type1": type1,
        "type2": type2,
        "infos": {
            "types_par_pokemon": {n: table_types[n] for n in set(noms)},
            "resultats": scores,
            "comparaison": resultats or [],
        },
    }
    for nom, objet in fichiers.items():
        joblib.dump(objet, DOSSIER_MODELES / f"{nom}.joblib", compress=3)
    taille = sum(
        (DOSSIER_MODELES / f"{nom}.joblib").stat().st_size for nom in fichiers
    ) / 1e6
    print(f"Modèles enregistrés dans {DOSSIER_MODELES.name}/ ({taille:.0f} Mo)")
    print(scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dossier", help="dossier des images (un sous-dossier par Pokémon)")
    parser.add_argument("--sans-comparaison", action="store_true",
                        help="entraîne directement les modèles finaux")
    args = parser.parse_args()

    X, noms = charger_caracteristiques(args.dossier)
    table = types_par_pokemon()
    inconnus = sorted(set(noms) - set(table))
    if inconnus:
        print("Absents du CSV, ignorés :", ", ".join(inconnus))
        garder = np.isin(noms, list(table))
        X, noms = X[garder], noms[garder]

    resultats = None
    if not args.sans_comparaison:
        resultats = comparer(X, noms, table)
    entrainer_final(X, noms, table, resultats)


if __name__ == "__main__":
    main()
