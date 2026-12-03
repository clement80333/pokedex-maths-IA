# Pokédex – Fondements maths de l'IA

Application tkinter (`python main.py`) avec les onglets :

| Onglet | Niveau | Contenu |
|---|---|---|
| Pokédex | 1 | recherche, filtres, tri, fiche de chaque Pokémon |
| Moyennes par type | 1 | statistiques moyennes par type |
| Classification | 1 | légendaire / type depuis les stats, groupe k-moyennes, modèles codés à la main |
| Par type | 3 | Pokémon classés et organisés par type (Type 1, tous types ou combinaison) |
| Analyse d'image | 2 et 3 | glisser-déposer une image : Pokémon reconnu + sa fiche, types estimés depuis l'image |

## Installation

```
pip install -r requirements.txt
```

## Modèles d'images

Les modèles déjà entraînés sont dans `modeles_images/` (un fichier par forêt aléatoire) : l'appli marche directement après `pip install`.

`caracteristiques_images.npz` contient les caractéristiques des 16 074 images (doublons retirés) : le script et le notebook le réutilisent, donc pas besoin des images pour les relancer. Pour tout recalculer depuis les images, supprimer ce fichier puis :

```
python entrainer_modeles_images.py "chemin/vers/Projet/données/pokemon"
```

Le script compare KPPV, régression logistique et forêt aléatoire (images inédites et Pokémon inédits), puis entraîne les forêts retenues sur toutes les images. Ajouter `--sans-comparaison` pour sauter la comparaison. Les caractéristiques sont mises en cache dans `caracteristiques_images.npz`.

Le détail des expériences (choix de k, comparaison, matrice de confusion, couverture par Pokémon, limites) est dans `niveaux_2_3.ipynb`.
