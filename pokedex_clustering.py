"""Prépare les caractéristiques et calcule les groupes de Pokémon."""

import math
import random

from pokedex_data import STAT_COLUMNS


class PokemonClustering:
    """K-moyennes sur stats, génération standardisée et types encodés."""

    GRAINE = 42
    NOMBRE_INITIALISATIONS = 2
    ITERATIONS_MAX = 40
    TAILLE_ECHANTILLON_SILHOUETTE = 100

    def __init__(self, pokemon):
        self.pokemon = list(pokemon)
        if len(self.pokemon) < 3:
            raise ValueError("Il faut au moins trois Pokémon pour les regrouper.")

        types = {}
        for individu in self.pokemon:
            for colonne in ("Type 1", "Type 2"):
                nom_type = individu[colonne].strip()
                if nom_type:
                    types.setdefault(nom_type.casefold(), nom_type)
        self.types = [
            types[cle] for cle in sorted(types)
        ]
        self.colonnes_numeriques = [
            colonne for _, colonne in STAT_COLUMNS
        ] + ["Generation"]
        self.noms_features = self.colonnes_numeriques + [
            f"Type : {nom}" for nom in self.types
        ]
        self.moyennes, self.ecarts_types, self.vecteurs = (
            self._preparer_vecteurs()
        )
        (
            self.projection_pca,
            self.composantes_principales,
            self.variance_expliquee,
        ) = self._calculer_pca()
        self.analyses = {}

    def _preparer_vecteurs(self):
        """Standardise stats et génération, puis ajoute un indicateur par type."""
        statistiques = [
            [float(individu[colonne]) for colonne in self.colonnes_numeriques]
            for individu in self.pokemon
        ]
        moyennes = [
            sum(vecteur[index] for vecteur in statistiques) / len(statistiques)
            for index in range(len(self.colonnes_numeriques))
        ]
        ecarts_types = [
            math.sqrt(
                sum(
                    (vecteur[index] - moyenne) ** 2
                    for vecteur in statistiques
                ) / len(statistiques)
            )
            for index, moyenne in enumerate(moyennes)
        ]
        ecarts_types = [ecart or 1.0 for ecart in ecarts_types]

        vecteurs = []
        for individu, stats in zip(self.pokemon, statistiques):
            types_individu = {
                individu[colonne].strip().casefold()
                for colonne in ("Type 1", "Type 2")
                if individu[colonne].strip()
            }
            vecteurs.append([
                *(
                    (valeur - moyennes[index]) / ecarts_types[index]
                    for index, valeur in enumerate(stats)
                ),
                *(
                    float(nom.casefold() in types_individu)
                    for nom in self.types
                ),
            ])
        return moyennes, ecarts_types, vecteurs

    def analyser(self, nombre_clusters):
        """Calcule ou retourne l'analyse mémorisée pour un nombre de groupes."""
        maximum = min(10, len(self.pokemon) - 1)
        if not 2 <= nombre_clusters <= maximum:
            raise ValueError(
                f"Choisissez un nombre de groupes entre 2 et {maximum}."
            )
        if nombre_clusters not in self.analyses:
            self.analyses[nombre_clusters] = self._calculer_analyse(
                nombre_clusters
            )
        return self.analyses[nombre_clusters]

    @staticmethod
    def determiner_nombre_clusters_optimal(analyses):
        """Combine le coude de l'inertie et le meilleur score silhouette."""
        nombres = sorted(analyses)
        if not nombres:
            raise ValueError("Aucune analyse de clusters n'est disponible.")

        meilleur_silhouette = max(
            nombres,
            key=lambda nombre: (
                analyses[nombre]["silhouette"],
                -nombre,
            ),
        )
        inerties = [analyses[nombre]["inertie"] for nombre in nombres]
        ecart_inertie = max(inerties) - min(inerties)
        k_coude = None
        if len(nombres) >= 3 and ecart_inertie > 0:
            premier, dernier = nombres[0], nombres[-1]
            distance_corde = []
            for nombre in nombres[1:-1]:
                x = (nombre - premier) / (dernier - premier)
                y = (
                    max(inerties) - analyses[nombre]["inertie"]
                ) / ecart_inertie
                distance_corde.append((abs(y - x), nombre))
            k_coude = max(distance_corde, key=lambda element: (
                element[0], -element[1]
            ))[1]

        rang_silhouette = {
            nombre: rang
            for rang, nombre in enumerate(sorted(
                nombres,
                key=lambda valeur: (
                    -analyses[valeur]["silhouette"], valeur
                ),
            ))
        }
        rang_coude = {
            nombre: rang
            for rang, nombre in enumerate(sorted(
                nombres,
                key=lambda valeur: (
                    abs(valeur - k_coude)
                    if k_coude is not None else 0,
                    -analyses[valeur]["silhouette"],
                    valeur,
                ),
            ))
        }
        nombre_optimal = min(
            nombres,
            key=lambda nombre: (
                rang_silhouette[nombre] + rang_coude[nombre],
                rang_silhouette[nombre],
                -analyses[nombre]["silhouette"],
                nombre,
            ),
        )
        return {
            "inertie": k_coude,
            "silhouette": meilleur_silhouette,
            "optimal": nombre_optimal,
        }

    def _calculer_analyse(self, nombre_clusters):
        meilleur = None
        for numero_initialisation in range(self.NOMBRE_INITIALISATIONS):
            graine = self.GRAINE + nombre_clusters * 100 + numero_initialisation
            centres, affectations = self._executer_kmeans(
                nombre_clusters, random.Random(graine)
            )
            inertie = sum(
                self._distance_carree(vecteur, centres[affectation])
                for vecteur, affectation in zip(
                    self.vecteurs, affectations
                )
            )
            if meilleur is None or inertie < meilleur[0]:
                meilleur = (inertie, centres, affectations)

        inertie, centres, affectations = meilleur
        groupes = []
        for index, centre in enumerate(centres):
            indices_membres = [
                position for position, affectation in enumerate(affectations)
                if affectation == index
            ]
            groupe = [
                self.pokemon[position] for position in indices_membres
            ]
            statistiques_moyennes = [
                sum(float(individu[colonne]) for individu in groupe) / len(groupe)
                for _, colonne in STAT_COLUMNS
            ]
            centre_stats = [
                centre[position] * self.ecarts_types[position]
                + self.moyennes[position]
                for position in range(len(STAT_COLUMNS))
            ]
            representant_index = min(
                indices_membres,
                key=lambda position: self._distance_carree(
                    self.vecteurs[position], centre
                ),
            )
            types_comptes = {}
            for individu in groupe:
                for colonne in ("Type 1", "Type 2"):
                    nom_type = individu[colonne].strip()
                    if nom_type:
                        cle_type = nom_type.casefold()
                        if cle_type not in types_comptes:
                            types_comptes[cle_type] = [nom_type, 0]
                        types_comptes[cle_type][1] += 1
            types_frequents = sorted(
                types_comptes.values(),
                key=lambda element: (-element[1], element[0].casefold()),
            )[:3]
            groupes.append({
                "numero": index + 1,
                "nombre": len(groupe),
                "membres": groupe,
                "centre": centre,
                "centre_stats": centre_stats,
                "centre_pca": self._projeter_pca(centre),
                "generation_moyenne": sum(
                    float(individu["Generation"]) for individu in groupe
                ) / len(groupe),
                "stats_moyennes": statistiques_moyennes,
                "representatif": self.pokemon[representant_index],
                "representatif_pca": self.projection_pca[representant_index],
                "types_frequents": [
                    (nom, nombre / len(groupe))
                    for nom, nombre in types_frequents
                ],
            })

        return {
            "nombre_clusters": nombre_clusters,
            "inertie": inertie,
            "silhouette": self._calculer_silhouette(affectations),
            "affectations": affectations,
            "groupes": groupes,
        }

    def _calculer_pca(self):
        """Centre les caractéristiques et projette les données sur PC1 et PC2."""
        nombre_features = len(self.noms_features)
        moyennes = [
            sum(vecteur[index] for vecteur in self.vecteurs)
            / len(self.vecteurs)
            for index in range(nombre_features)
        ]
        covariance = [
            [
                sum(
                    (vecteur[premier] - moyennes[premier])
                    * (vecteur[second] - moyennes[second])
                    for vecteur in self.vecteurs
                ) / len(self.vecteurs)
                for second in range(nombre_features)
            ]
            for premier in range(nombre_features)
        ]
        valeurs_propres, vecteurs_propres = self._diagonaliser_symmetric(
            covariance
        )
        ordre = sorted(
            range(nombre_features),
            key=lambda index: (-valeurs_propres[index], index),
        )
        valeurs = [max(valeurs_propres[index], 0.0) for index in ordre]
        total_variance = sum(valeurs)
        composantes = []
        for index in ordre[:2]:
            composante = [
                vecteurs_propres[dimension][index]
                for dimension in range(nombre_features)
            ]
            pivot = max(
                range(nombre_features),
                key=lambda dimension: abs(composante[dimension]),
            )
            if composante[pivot] < 0:
                composante = [-valeur for valeur in composante]
            composantes.append(composante)
        variance_expliquee = [
            valeur / total_variance if total_variance else 0.0
            for valeur in valeurs[:2]
        ]
        self._moyennes_features = moyennes
        self.composantes_principales = composantes
        projection = [
            self._projeter_pca(vecteur) for vecteur in self.vecteurs
        ]
        return projection, composantes, variance_expliquee

    def _projeter_pca(self, vecteur):
        centre = [
            valeur - moyenne
            for valeur, moyenne in zip(vecteur, self._moyennes_features)
        ]
        return [
            sum(valeur * coefficient for valeur, coefficient in zip(
                centre, composante
            ))
            for composante in self.composantes_principales
        ]

    @staticmethod
    def _diagonaliser_symmetric(matrice):
        """Calcule les valeurs et vecteurs propres par rotations de Jacobi."""
        dimension = len(matrice)
        matrice = [ligne[:] for ligne in matrice]
        vecteurs = [
            [float(ligne == colonne) for colonne in range(dimension)]
            for ligne in range(dimension)
        ]
        tolerance = 1e-10
        for _ in range(100 * dimension * dimension):
            premier, second = max(
                (
                    (ligne, colonne)
                    for ligne in range(dimension)
                    for colonne in range(ligne + 1, dimension)
                ),
                key=lambda paire: abs(matrice[paire[0]][paire[1]]),
            )
            hors_diagonale = matrice[premier][second]
            if abs(hors_diagonale) < tolerance:
                break

            angle = 0.5 * math.atan2(
                2 * hors_diagonale,
                matrice[second][second] - matrice[premier][premier],
            )
            cosinus, sinus = math.cos(angle), math.sin(angle)
            valeur_premier = matrice[premier][premier]
            valeur_second = matrice[second][second]
            matrice[premier][premier] = (
                cosinus ** 2 * valeur_premier
                - 2 * sinus * cosinus * hors_diagonale
                + sinus ** 2 * valeur_second
            )
            matrice[second][second] = (
                sinus ** 2 * valeur_premier
                + 2 * sinus * cosinus * hors_diagonale
                + cosinus ** 2 * valeur_second
            )
            matrice[premier][second] = 0.0
            matrice[second][premier] = 0.0

            for index in range(dimension):
                if index in (premier, second):
                    continue
                valeur_premier = matrice[index][premier]
                valeur_second = matrice[index][second]
                matrice[index][premier] = (
                    cosinus * valeur_premier - sinus * valeur_second
                )
                matrice[premier][index] = matrice[index][premier]
                matrice[index][second] = (
                    sinus * valeur_premier + cosinus * valeur_second
                )
                matrice[second][index] = matrice[index][second]

            for index in range(dimension):
                valeur_premier = vecteurs[index][premier]
                valeur_second = vecteurs[index][second]
                vecteurs[index][premier] = (
                    cosinus * valeur_premier - sinus * valeur_second
                )
                vecteurs[index][second] = (
                    sinus * valeur_premier + cosinus * valeur_second
                )

        return (
            [matrice[index][index] for index in range(dimension)],
            vecteurs,
        )

    def _executer_kmeans(self, nombre_clusters, generateur):
        centres = self._initialiser_centres(nombre_clusters, generateur)
        affectations_precedentes = None

        for _ in range(self.ITERATIONS_MAX):
            affectations = [
                min(
                    range(nombre_clusters),
                    key=lambda index: (
                        self._distance_carree(vecteur, centres[index]),
                        index,
                    ),
                )
                for vecteur in self.vecteurs
            ]
            distances = [
                self._distance_carree(vecteur, centres[affectation])
                for vecteur, affectation in zip(self.vecteurs, affectations)
            ]
            tailles = [
                affectations.count(index) for index in range(nombre_clusters)
            ]
            for index in range(nombre_clusters):
                if tailles[index]:
                    continue
                candidats = [
                    position for position, affectation
                    in enumerate(affectations)
                    if tailles[affectation] > 1
                ]
                position = max(
                    candidats,
                    key=lambda candidat: (distances[candidat], -candidat),
                )
                ancien = affectations[position]
                tailles[ancien] -= 1
                affectations[position] = index
                tailles[index] += 1

            nouveaux_centres = []
            for index in range(nombre_clusters):
                membres = [
                    self.vecteurs[position]
                    for position, affectation in enumerate(affectations)
                    if affectation == index
                ]
                nouveaux_centres.append([
                    sum(vecteur[dimension] for vecteur in membres) / len(membres)
                    for dimension in range(len(self.noms_features))
                ])

            if affectations == affectations_precedentes:
                centres = nouveaux_centres
                break
            centres = nouveaux_centres
            affectations_precedentes = affectations
        return centres, affectations

    def _initialiser_centres(self, nombre_clusters, generateur):
        indices = [generateur.randrange(len(self.vecteurs))]
        while len(indices) < nombre_clusters:
            distances = [
                min(
                    self._distance_carree(self.vecteurs[position], self.vecteurs[index])
                    for index in indices
                )
                if position not in indices else 0.0
                for position in range(len(self.vecteurs))
            ]
            total = sum(distances)
            if total == 0:
                prochain = next(
                    position for position in range(len(self.vecteurs))
                    if position not in indices
                )
            else:
                seuil = generateur.random() * total
                cumul = 0.0
                prochain = -1
                for position, distance in enumerate(distances):
                    cumul += distance
                    if cumul >= seuil and position not in indices:
                        prochain = position
                        break
                if prochain == -1:
                    prochain = next(
                        position for position in range(len(self.vecteurs))
                        if position not in indices
                    )
            indices.append(prochain)
        return [self.vecteurs[index][:] for index in indices]

    def _calculer_silhouette(self, affectations):
        """Estime le score silhouette sur un échantillon reproductible."""
        indices = list(range(len(self.pokemon)))
        if len(indices) > self.TAILLE_ECHANTILLON_SILHOUETTE:
            indices = random.Random(self.GRAINE).sample(
                indices, self.TAILLE_ECHANTILLON_SILHOUETTE
            )
        groupes = {}
        for index, affectation in enumerate(affectations):
            groupes.setdefault(affectation, []).append(index)

        scores = []
        for index in indices:
            groupe_propre = groupes[affectations[index]]
            if len(groupe_propre) == 1:
                scores.append(0.0)
                continue
            distances_moyennes = {}
            for affectation, membres in groupes.items():
                if affectation == affectations[index]:
                    autres = [autre for autre in membres if autre != index]
                    denominateur = len(autres)
                else:
                    autres = membres
                    denominateur = len(membres)
                distance_totale = sum(
                    math.sqrt(
                        self._distance_carree(
                            self.vecteurs[index], self.vecteurs[autre]
                        )
                    )
                    for autre in autres
                )
                distances_moyennes[affectation] = (
                    distance_totale / denominateur
                )
            distance_interne = distances_moyennes[affectations[index]]
            distance_externe = min(
                distance for affectation, distance
                in distances_moyennes.items()
                if affectation != affectations[index]
            )
            maximum = max(distance_interne, distance_externe)
            scores.append(
                (distance_externe - distance_interne) / maximum
                if maximum else 0.0
            )
        return sum(scores) / len(scores) if scores else 0.0

    @staticmethod
    def _distance_carree(premier, second):
        return sum(
            (valeur - autre) ** 2 for valeur, autre in zip(premier, second)
        )
