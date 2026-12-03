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

## Entraîner les modèles d'images (une fois, quelques minutes)

Le fichier `modeles_images.joblib` est trop lourd pour GitHub, il faut le générer :

```
python entrainer_modeles_images.py "chemin/vers/Projet/données/pokemon"
```

Le script compare KPPV, régression logistique et forêt aléatoire (images inédites et Pokémon inédits), puis entraîne les forêts retenues sur toutes les images. Ajouter `--sans-comparaison` pour sauter la comparaison. Les caractéristiques sont mises en cache dans `caracteristiques_images.npz`.

Le détail des expériences (choix de k, comparaison, matrice de confusion, couverture par Pokémon, limites) est dans `niveaux_2_3.ipynb`.
