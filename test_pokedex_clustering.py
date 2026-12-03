import unittest

from pokedex_clustering import PokemonClustering
from pokedex_data import STAT_COLUMNS


def _pokemon(numero, nom, type_pokemon, base):
    colonnes = [colonne for _, colonne in STAT_COLUMNS]
    return {
        "#": str(numero),
        "Name": nom,
        "Type 1": type_pokemon,
        "Type 2": "",
        **{
            colonne: str(base + index)
            for index, colonne in enumerate(colonnes)
        },
        "Generation": str(1 + (numero - 1) // 2),
        "Legendary": "False",
    }


class PokemonClusteringTests(unittest.TestCase):
    def setUp(self):
        self.pokemon = [
            _pokemon(1, "Herbe-A", "Grass", 20),
            _pokemon(2, "Herbe-B", "Grass", 24),
            _pokemon(3, "Eau-A", "Water", 180),
            _pokemon(4, "Eau-B", "Water", 184),
        ]
        self.clustering = PokemonClustering(self.pokemon)

    def test_features_standardise_stats_and_encode_types(self):
        nombre_variables_numeriques = len(STAT_COLUMNS) + 1
        index_generation = self.clustering.noms_features.index("Generation")
        index_herbe = self.clustering.noms_features.index("Type : Grass")
        index_eau = self.clustering.noms_features.index("Type : Water")

        self.assertEqual(len(self.clustering.vecteurs[0]), 9)
        self.assertNotIn("Name", self.clustering.noms_features)
        self.assertNotIn("#", self.clustering.noms_features)
        self.assertIn("Generation", self.clustering.noms_features)
        self.assertNotIn("Legendary", self.clustering.noms_features)
        self.assertEqual(self.clustering.vecteurs[0][index_generation], -1.0)
        self.assertEqual(self.clustering.vecteurs[2][index_generation], 1.0)
        self.assertEqual(self.clustering.vecteurs[0][index_herbe], 1.0)
        self.assertEqual(self.clustering.vecteurs[0][index_eau], 0.0)
        self.assertEqual(self.clustering.vecteurs[2][index_herbe], 0.0)
        self.assertEqual(self.clustering.vecteurs[2][index_eau], 1.0)
        for vecteur in self.clustering.vecteurs:
            self.assertTrue(
                all(
                    valeur in (0.0, 1.0)
                    for valeur in vecteur[nombre_variables_numeriques:]
                )
            )
        for index in range(nombre_variables_numeriques):
            self.assertAlmostEqual(
                sum(vecteur[index] for vecteur in self.clustering.vecteurs),
                0.0,
            )

    def test_analysis_partitions_all_pokemon_and_has_representatives(self):
        analyse = self.clustering.analyser(2)

        self.assertEqual(len(analyse["groupes"]), 2)
        self.assertEqual(
            sum(groupe["nombre"] for groupe in analyse["groupes"]), 4
        )
        self.assertTrue(
            all(
                groupe["representatif"] in groupe["membres"]
                for groupe in analyse["groupes"]
            )
        )
        for groupe in analyse["groupes"]:
            self.assertAlmostEqual(
                groupe["generation_moyenne"],
                sum(
                    int(individu["Generation"])
                    for individu in groupe["membres"]
                ) / groupe["nombre"],
            )
        self.assertGreater(analyse["silhouette"], 0)
        self.assertIs(analyse, self.clustering.analyser(2))
        with self.assertRaises(ValueError):
            self.clustering.analyser(1)

    def test_pca_is_centered_and_projects_cluster_centres(self):
        for dimension in range(2):
            moyenne = sum(
                point[dimension] for point in self.clustering.projection_pca
            ) / len(self.pokemon)
            self.assertAlmostEqual(moyenne, 0.0)

        premiere, deuxieme = self.clustering.composantes_principales
        self.assertAlmostEqual(sum(valeur ** 2 for valeur in premiere), 1.0)
        self.assertAlmostEqual(sum(valeur ** 2 for valeur in deuxieme), 1.0)
        self.assertAlmostEqual(
            sum(a * b for a, b in zip(premiere, deuxieme)), 0.0
        )
        self.assertGreaterEqual(
            self.clustering.variance_expliquee[0],
            self.clustering.variance_expliquee[1],
        )

        analyse = self.clustering.analyser(2)
        for groupe in analyse["groupes"]:
            indices = [
                self.pokemon.index(individu) for individu in groupe["membres"]
            ]
            for dimension in range(2):
                moyenne = sum(
                    self.clustering.projection_pca[index][dimension]
                    for index in indices
                ) / len(indices)
                self.assertAlmostEqual(
                    moyenne, groupe["centre_pca"][dimension]
                )

    def test_jacobi_diagonalisation_returns_eigenvectors(self):
        valeurs, vecteurs = PokemonClustering._diagonaliser_symmetric([
            [2.0, 1.0],
            [1.0, 2.0],
        ])

        self.assertCountEqual(
            [round(valeur, 8) for valeur in valeurs], [1.0, 3.0]
        )
        for index, valeur in enumerate(valeurs):
            vecteur = [vecteurs[dimension][index] for dimension in range(2)]
            produit = [
                2 * vecteur[0] + vecteur[1],
                vecteur[0] + 2 * vecteur[1],
            ]
            for dimension in range(2):
                self.assertAlmostEqual(
                    produit[dimension], valeur * vecteur[dimension]
                )

    def test_optimal_k_combines_inertia_elbow_and_silhouette(self):
        analyses = {
            2: {"inertie": 100.0, "silhouette": 0.4},
            3: {"inertie": 50.0, "silhouette": 0.8},
            4: {"inertie": 42.0, "silhouette": 0.7},
            5: {"inertie": 38.0, "silhouette": 0.6},
            6: {"inertie": 35.0, "silhouette": 0.5},
        }

        recommandations = (
            PokemonClustering.determiner_nombre_clusters_optimal(analyses)
        )

        self.assertEqual(recommandations["inertie"], 3)
        self.assertEqual(recommandations["silhouette"], 3)
        self.assertEqual(recommandations["optimal"], 3)


if __name__ == "__main__":
    unittest.main()
