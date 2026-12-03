import queue
import threading
import tkinter as tk
from tkinter import ttk

from pokedex_clustering import PokemonClustering
from pokedex_data import STAT_COLUMNS


BG = "#f1f3f5"
WHITE = "#ffffff"
NAVY = "#173b3b"
TEXT = "#202b32"
MUTED = "#64747b"
COULEURS_CLUSTERS = (
    "#2878b5", "#e07a27", "#3b9154", "#bc4c4c", "#8064a2",
    "#9a7a31", "#368f90", "#c05b91", "#626b67", "#705548",
)


class ClusteringView(tk.Frame):
    """Affiche les groupes, leurs profils et l'évaluation de plusieurs k."""

    def __init__(self, parent, pokedex):
        super().__init__(parent, bg=BG, padx=18, pady=14)
        self.clustering = PokemonClustering(pokedex)
        self.analyses = {}
        self.recommandations = None
        self.nombre_max = min(10, len(pokedex) - 1)
        self.nombre_clusters = tk.StringVar(value="4")
        self._utilisateur_a_choisi_k = False
        self._fenetre_graphes = None
        self._resultats_evaluation = queue.Queue()
        self._calcul_en_cours = True
        self._creer_interface()
        self._afficher_analyse(self.clustering.analyser(4))
        self._ks_a_evaluer = [
            nombre for nombre in range(2, self.nombre_max + 1)
            if nombre != 4
        ]
        if self._ks_a_evaluer:
            self._travailleur_evaluation = threading.Thread(
                target=self._evaluer_candidats, daemon=True,
            )
            self._travailleur_evaluation.start()
            self.after(100, self._recevoir_analyses)
        else:
            self._calcul_en_cours = False

    def _creer_interface(self):
        tk.Label(
            self, text="CLUSTERING DES POKÉMON",
            font=("Segoe UI", 19, "bold"), fg=NAVY, bg=BG,
        ).pack(anchor="w")
        tk.Label(
            self,
            text=(
                "K-moyennes sur les six stats et la génération standardisées, "
                "avec les types "
                "encodés en 0/1. Nom, numéro et statut légendaire "
                "sont exclus des caractéristiques. Les doubles types comptent "
                "dans les deux types affichés."
            ),
            font=("Segoe UI", 9), fg=MUTED, bg=BG, wraplength=950,
            justify="left",
        ).pack(anchor="w", pady=(3, 8))

        commandes = tk.Frame(self, bg=WHITE, padx=10, pady=8)
        commandes.pack(fill="x", pady=(0, 8))
        tk.Label(
            commandes, text="Nombre de clusters (k)",
            font=("Segoe UI", 9, "bold"), fg=TEXT, bg=WHITE,
        ).pack(side="left", padx=(0, 8))
        choix_clusters = ttk.Combobox(
            commandes, textvariable=self.nombre_clusters,
            values=tuple(str(nombre) for nombre in range(2, self.nombre_max + 1)),
            state="readonly", width=5,
        )
        choix_clusters.pack(side="left")
        choix_clusters.bind("<<ComboboxSelected>>", self._selectionner_k)
        tk.Button(
            commandes, text="Voir les courbes",
            command=self._ouvrir_graphes_evaluation,
            font=("Segoe UI", 9, "bold"), bg="#f8fbf6", fg=TEXT,
            relief="solid", bd=1, padx=8, pady=4, cursor="hand2",
        ).pack(side="left", padx=(10, 0))
        tk.Label(
            commandes,
            text=(
                f"Projection PCA : PC1 + PC2 = "
                f"{sum(self.clustering.variance_expliquee):.1%} de variance"
            ),
            font=("Segoe UI", 9), fg=MUTED, bg=WHITE,
        ).pack(side="left", padx=(18, 0))

        self.resume = tk.Label(
            commandes, text="", font=("Segoe UI", 9, "bold"),
            fg=TEXT, bg=WHITE,
        )
        self.resume.pack(side="right", padx=(10, 0))

        self.graphique = tk.Canvas(
            self, bg=WHITE, height=280, highlightthickness=1,
            highlightbackground="#d6dfd8",
        )
        self.graphique.pack(fill="both", expand=True)
        self.graphique.bind("<Configure>", lambda _: self._dessiner_graphique())

        details = tk.Frame(self, bg=BG)
        details.pack(fill="x", pady=(8, 0))
        details.grid_columnconfigure(0, weight=3)
        details.grid_columnconfigure(1, weight=2)

        self.cadre_profils = tk.LabelFrame(
            details,
            text="Profils des clusters : stats, génération et types",
            font=("Segoe UI", 9, "bold"), fg=NAVY, bg=BG, padx=5, pady=4,
        )
        self.cadre_profils.grid(
            row=0, column=0, sticky="nsew", padx=(0, 8)
        )
        colonnes = (
            "cluster", "nombre", "representant", "types", "generation",
            *(colonne for _, colonne in STAT_COLUMNS),
        )
        self.table_profils = ttk.Treeview(
            self.cadre_profils, columns=colonnes, show="headings", height=4,
        )
        entetes = (
            "Cluster", "Nb.", "Pokémon représentatif", "Types fréquents",
            "Gén. moy.",
            *(nom for nom, _ in STAT_COLUMNS),
        )
        largeurs = (55, 45, 145, 130, 70, 48, 55, 55, 55, 55, 50)
        for colonne, entete, largeur in zip(colonnes, entetes, largeurs):
            self.table_profils.heading(colonne, text=entete)
            self.table_profils.column(
                colonne, width=largeur, minwidth=42, anchor="center",
                stretch=colonne in ("representant", "types"),
            )
        barre_profils = ttk.Scrollbar(
            self.cadre_profils, orient="horizontal",
            command=self.table_profils.xview,
        )
        barre_profils_verticale = ttk.Scrollbar(
            self.cadre_profils, orient="vertical",
            command=self.table_profils.yview,
        )
        self.table_profils.configure(
            xscrollcommand=barre_profils.set,
            yscrollcommand=barre_profils_verticale.set,
        )
        self.table_profils.pack(side="left", fill="both", expand=True)
        barre_profils_verticale.pack(side="right", fill="y")
        barre_profils.pack(fill="x")

        cadre_evaluation = tk.LabelFrame(
            details, text="Évaluation selon k",
            font=("Segoe UI", 9, "bold"), fg=NAVY, bg=BG, padx=5, pady=4,
        )
        cadre_evaluation.grid(row=0, column=1, sticky="nsew")
        self.table_evaluation = ttk.Treeview(
            cadre_evaluation,
            columns=("k", "inertie", "silhouette"),
            show="headings", height=4,
        )
        for colonne, entete, largeur in (
            ("k", "k", 38),
            ("inertie", "Inertie ↓", 112),
            ("silhouette", "Silhouette ↑", 100),
        ):
            self.table_evaluation.heading(colonne, text=entete)
            self.table_evaluation.column(
                colonne, width=largeur, minwidth=38, anchor="center",
            )
        self.table_evaluation.heading("k", text="k (* optimal)")
        self.table_evaluation.tag_configure(
            "choisi", background="#e5edf5",
        )
        self.table_evaluation.tag_configure(
            "optimal", background="#d8f3dc", foreground="#205c34",
        )
        barre_evaluation = ttk.Scrollbar(
            cadre_evaluation, orient="vertical",
            command=self.table_evaluation.yview,
        )
        self.table_evaluation.configure(yscrollcommand=barre_evaluation.set)
        self.table_evaluation.pack(side="left", fill="both", expand=True)
        barre_evaluation.pack(side="right", fill="y")
        self.meilleur_k = tk.Label(
            cadre_evaluation,
            text="Calcul des scores de silhouette…",
            font=("Segoe UI", 8), fg=MUTED, bg=BG, anchor="w",
            wraplength=280, justify="left",
        )
        self.meilleur_k.pack(fill="x", pady=(3, 0))

        tk.Label(
            self,
            text=(
                f"Les groupes sont calculés dans les "
                f"{len(self.clustering.noms_features)} caractéristiques "
                "(six stats, génération et types) ; "
                "le graphique les projette sur PC1 et PC2. La silhouette "
                "(de -1 à 1) compare la cohésion et la séparation ; plus haut "
                "est préférable. L’inertie diminue généralement quand k "
                "augmente. Les silhouettes sont estimées sur 100 Pokémon. "
                "L’astérisque indique le k recommandé, compromis entre "
                "silhouette et coude d’inertie."
            ),
            font=("Segoe UI", 8), fg=MUTED, bg=BG, wraplength=980,
            justify="left",
        ).pack(anchor="w", pady=(5, 0))

    def _selectionner_k(self, _=None):
        self._utilisateur_a_choisi_k = True
        nombre = int(self.nombre_clusters.get())
        self._afficher_analyse(self.clustering.analyser(nombre))

    def _evaluer_candidats(self):
        for nombre in self._ks_a_evaluer:
            self._resultats_evaluation.put(
                self.clustering.analyser(nombre)
            )
        self._resultats_evaluation.put(None)

    def _recevoir_analyses(self):
        while True:
            try:
                analyse = self._resultats_evaluation.get_nowait()
            except queue.Empty:
                break
            if analyse is None:
                self._calcul_en_cours = False
                self.recommandations = (
                    self.clustering.determiner_nombre_clusters_optimal(
                        self.analyses
                    )
                )
                if not self._utilisateur_a_choisi_k:
                    nombre_optimal = self.recommandations["optimal"]
                    self._afficher_analyse(self.analyses[nombre_optimal])
                else:
                    self._actualiser_evaluation()
                continue
            self.analyses[analyse["nombre_clusters"]] = analyse
            self._actualiser_evaluation()
        if self._calcul_en_cours:
            self.after(100, self._recevoir_analyses)

    def _afficher_analyse(self, analyse):
        nombre = analyse["nombre_clusters"]
        self.analyses[nombre] = analyse
        self.nombre_clusters.set(str(nombre))
        self.resume.config(
            text=(
                f"Inertie : {analyse['inertie']:.1f}   •   "
                f"Silhouette : {analyse['silhouette']:.3f}"
            )
        )
        for ligne in self.table_profils.get_children():
            self.table_profils.delete(ligne)
        self._actualiser_titre_profils()
        for groupe in analyse["groupes"]:
            types = ", ".join(
                f"{nom} {proportion:.0%}"
                for nom, proportion in groupe["types_frequents"][:2]
            )
            valeurs = (
                groupe["numero"],
                groupe["nombre"],
                groupe["representatif"]["Name"],
                types,
                f"{groupe['generation_moyenne']:.1f}",
                *(
                    f"{valeur:.1f}"
                    for valeur in groupe["stats_moyennes"]
                ),
            )
            self.table_profils.insert("", "end", values=valeurs)
        self._dessiner_graphique()
        self._actualiser_evaluation()

    def _actualiser_evaluation(self):
        for ligne in self.table_evaluation.get_children():
            self.table_evaluation.delete(ligne)
        analyses = self.analyses
        choix = int(self.nombre_clusters.get())
        nombre_optimal = (
            self.recommandations["optimal"]
            if self.recommandations else None
        )
        for nombre, analyse in sorted(analyses.items()):
            tags = []
            if nombre == choix:
                tags.append("choisi")
            if nombre == nombre_optimal:
                tags.append("optimal")
            self.table_evaluation.insert(
                "", "end",
                values=(
                    f"{nombre} *" if nombre == nombre_optimal else nombre,
                    f"{analyse['inertie']:.1f}",
                    f"{analyse['silhouette']:.3f}",
                ),
                tags=tuple(tags),
            )
        self._actualiser_titre_profils()
        if self.recommandations:
            coude = self.recommandations["inertie"]
            texte_coude = f"k={coude}" if coude is not None else "indisponible"
            self.meilleur_k.config(
                text=(
                    f"Coude inertie : {texte_coude} · "
                    f"meilleure silhouette : k="
                    f"{self.recommandations['silhouette']}\n"
                    f"Compromis recommandé : k={nombre_optimal}"
                )
            )
        elif analyses:
            meilleur = max(
                analyses,
                key=lambda nombre: analyses[nombre]["silhouette"],
            )
            suffixe = " (calcul en cours)" if self._calcul_en_cours else ""
            self.meilleur_k.config(
                text=f"Meilleure silhouette provisoire : k={meilleur}{suffixe}"
            )
        self._dessiner_graphes_evaluation()

    def _actualiser_titre_profils(self):
        choix = self.nombre_clusters.get()
        if self.recommandations:
            optimal = self.recommandations["optimal"]
            suffixe = (
                " · k optimal"
                if choix == str(optimal)
                else f" · k optimal : {optimal}"
            )
        else:
            suffixe = ""
        self.cadre_profils.config(
            text=f"Profils des clusters (k={choix}{suffixe})"
        )

    def _ouvrir_graphes_evaluation(self):
        if self._fenetre_graphes is not None:
            self._fenetre_graphes.lift()
            return

        fenetre = tk.Toplevel(self)
        self._fenetre_graphes = fenetre
        fenetre.title("Évaluation des clusters")
        fenetre.transient(self.winfo_toplevel())
        fenetre.geometry("940x460")
        fenetre.minsize(760, 360)
        fenetre.protocol("WM_DELETE_WINDOW", self._fermer_graphes_evaluation)
        fenetre.grid_rowconfigure(1, weight=1)
        fenetre.grid_columnconfigure(0, weight=1)
        fenetre.grid_columnconfigure(1, weight=1)

        tk.Label(
            fenetre,
            text=(
                "Chaque point représente une valeur de k. "
                "La ligne verte indique le compromis recommandé."
            ),
            font=("Segoe UI", 9), fg=MUTED, anchor="w",
        ).grid(row=0, column=0, columnspan=2, sticky="ew", padx=12, pady=8)
        self.graphique_inertie = tk.Canvas(
            fenetre, bg=WHITE, height=350, highlightthickness=1,
            highlightbackground="#d6dfd8",
        )
        self.graphique_inertie.grid(
            row=1, column=0, sticky="nsew", padx=(12, 6), pady=(0, 12),
        )
        self.graphique_silhouette = tk.Canvas(
            fenetre, bg=WHITE, height=350, highlightthickness=1,
            highlightbackground="#d6dfd8",
        )
        self.graphique_silhouette.grid(
            row=1, column=1, sticky="nsew", padx=(6, 12), pady=(0, 12),
        )
        self.graphique_inertie.bind(
            "<Configure>",
            lambda _: self._dessiner_graphes_evaluation(),
        )
        self.graphique_silhouette.bind(
            "<Configure>",
            lambda _: self._dessiner_graphes_evaluation(),
        )
        self._dessiner_graphes_evaluation()

    def _fermer_graphes_evaluation(self):
        if self._fenetre_graphes is not None:
            self._fenetre_graphes.destroy()
            self._fenetre_graphes = None

    def _dessiner_graphes_evaluation(self):
        if self._fenetre_graphes is None:
            return
        self._dessiner_courbe_evaluation(
            self.graphique_inertie, "inertie",
        )
        self._dessiner_courbe_evaluation(
            self.graphique_silhouette, "silhouette",
        )

    def _dessiner_courbe_evaluation(self, graphique, metrique):
        largeur = graphique.winfo_width()
        hauteur = graphique.winfo_height()
        if largeur < 220 or hauteur < 180:
            return
        graphique.delete("all")
        analyses = sorted(self.analyses.items())
        if not analyses:
            graphique.create_text(
                largeur / 2, hauteur / 2,
                text="Calcul des scores en cours…",
                fill=MUTED, font=("Segoe UI", 10),
            )
            return

        est_inertie = metrique == "inertie"
        nom = "Inertie" if est_inertie else "Silhouette"
        valeurs = [analyse[metrique] for _, analyse in analyses]
        minimum, maximum = min(valeurs), max(valeurs)
        marge = (maximum - minimum) * 0.08 or 0.05
        minimum -= marge
        maximum += marge
        gauche, haut = 60, 42
        droite, bas = largeur - 20, hauteur - 68
        nombres = [nombre for nombre, _analyse in analyses]
        premier, dernier = nombres[0], nombres[-1]

        def projeter(nombre, valeur):
            x = (
                (gauche + droite) / 2
                if premier == dernier
                else gauche + (nombre - premier) * (droite - gauche)
                / (dernier - premier)
            )
            y = bas - (valeur - minimum) * (bas - haut) / (maximum - minimum)
            return x, y

        graphique.create_text(
            gauche, 18, text=nom,
            anchor="w", fill=NAVY, font=("Segoe UI", 12, "bold"),
        )
        for graduation in range(5):
            fraction = graduation / 4
            y = bas - fraction * (bas - haut)
            valeur = minimum + fraction * (maximum - minimum)
            graphique.create_line(
                gauche, y, droite, y, fill="#e7ece8",
            )
            graphique.create_text(
                gauche - 7, y, text=f"{valeur:.0f}" if est_inertie
                else f"{valeur:.2f}",
                anchor="e", fill=MUTED, font=("Segoe UI", 8),
            )
        graphique.create_line(
            gauche, haut, gauche, bas, fill=NAVY, width=1,
        )
        graphique.create_line(
            gauche, bas, droite, bas, fill=NAVY, width=1,
        )

        points = [
            projeter(nombre, analyse[metrique])
            for nombre, analyse in analyses
        ]
        if len(points) > 1:
            graphique.create_line(
                *(coord for point in points for coord in point),
                fill="#2878b5", width=2, tags=("courbe",),
            )
        for nombre, (x, y) in zip(nombres, points):
            graphique.create_oval(
                x - 4, y - 4, x + 4, y + 4,
                fill="#2878b5", outline=WHITE, width=1,
                tags=("point-k", f"k-{nombre}"),
            )
            graphique.create_text(
                x, bas + 14, text=str(nombre),
                fill=MUTED, font=("Segoe UI", 8),
            )

        recommandations = self.recommandations
        if recommandations:
            nombre_critere = (
                recommandations["inertie"]
                if est_inertie else recommandations["silhouette"]
            )
            balise_critere = (
                "repere-coude" if est_inertie else "repere-silhouette"
            )
            nombre_optimal = recommandations["optimal"]
            if nombre_critere == nombre_optimal:
                marqueurs = [(
                    nombre_optimal, "#25834a",
                    ("repere-optimal", balise_critere),
                )]
            else:
                marqueurs = [
                    (nombre_critere, "#e07a27", (balise_critere,)),
                    (nombre_optimal, "#25834a", ("repere-optimal",)),
                ]
            for nombre, couleur, balises in marqueurs:
                if nombre is None or nombre not in nombres:
                    continue
                x, _y = projeter(
                    nombre,
                    self.analyses[nombre][metrique],
                )
                graphique.create_line(
                    x, haut, x, bas, fill=couleur, dash=(4, 3), width=2,
                    tags=balises,
                )
                y = projeter(nombre, self.analyses[nombre][metrique])[1]
                graphique.create_oval(
                    x - 6, y - 6, x + 6, y + 6,
                    outline=couleur, width=2,
                )

        graphique.create_text(
            (gauche + droite) / 2, hauteur - 15,
            text=(
                "↓ plus bas préférable · orange : coude"
                if est_inertie
                else "↑ plus haut préférable · orange : meilleur score"
            ),
            fill=MUTED, font=("Segoe UI", 8),
        )
        if recommandations:
            graphique.create_text(
                droite, 18,
                text=f"k optimal = {recommandations['optimal']}",
                anchor="e", fill="#25834a",
                font=("Segoe UI", 9, "bold"),
            )

    def _dessiner_graphique(self):
        if not hasattr(self, "graphique") or not self.analyses:
            return
        largeur = self.graphique.winfo_width()
        hauteur = self.graphique.winfo_height()
        if largeur < 200 or hauteur < 150:
            return

        self.graphique.delete("all")
        analyse = self.analyses[int(self.nombre_clusters.get())]
        valeurs_x = [point[0] for point in self.clustering.projection_pca]
        valeurs_y = [point[1] for point in self.clustering.projection_pca]
        minimum_x, maximum_x = min(valeurs_x), max(valeurs_x)
        minimum_y, maximum_y = min(valeurs_y), max(valeurs_y)
        etendue_x = max(maximum_x - minimum_x, 1e-9)
        etendue_y = max(maximum_y - minimum_y, 1e-9)
        minimum_x -= etendue_x * 0.06
        maximum_x += etendue_x * 0.06
        minimum_y -= etendue_y * 0.06
        maximum_y += etendue_y * 0.06

        gauche, haut = 58, 18
        droite, bas = largeur - 190, hauteur - 44

        def projeter(x, y):
            return (
                gauche + (x - minimum_x) * (droite - gauche)
                / (maximum_x - minimum_x),
                bas - (y - minimum_y) * (bas - haut)
                / (maximum_y - minimum_y),
            )

        for graduation in range(5):
            fraction = graduation / 4
            x = gauche + fraction * (droite - gauche)
            y = bas - fraction * (bas - haut)
            valeur_x = minimum_x + fraction * (maximum_x - minimum_x)
            valeur_y = minimum_y + fraction * (maximum_y - minimum_y)
            self.graphique.create_line(
                x, haut, x, bas, fill="#e7ece8",
            )
            self.graphique.create_line(
                gauche, y, droite, y, fill="#e7ece8",
            )
            self.graphique.create_text(
                x, bas + 15, text=f"{valeur_x:.0f}",
                fill=MUTED, font=("Segoe UI", 8),
            )
            self.graphique.create_text(
                gauche - 24, y, text=f"{valeur_y:.0f}",
                fill=MUTED, font=("Segoe UI", 8),
            )
        self.graphique.create_line(
            gauche, bas, droite, bas, fill=NAVY, width=2,
        )
        self.graphique.create_line(
            gauche, haut, gauche, bas, fill=NAVY, width=2,
        )
        self.graphique.create_text(
            (gauche + droite) / 2, hauteur - 12,
            text=f"PC1 ({self.clustering.variance_expliquee[0]:.1%})",
            fill=NAVY, font=("Segoe UI", 9, "bold"),
        )
        self.graphique.create_text(
            15, (haut + bas) / 2,
            text=f"PC2 ({self.clustering.variance_expliquee[1]:.1%})",
            angle=90,
            fill=NAVY, font=("Segoe UI", 9, "bold"),
        )

        for position in range(len(self.clustering.pokemon)):
            affectation = analyse["affectations"][position]
            x, y = projeter(*self.clustering.projection_pca[position])
            couleur = COULEURS_CLUSTERS[affectation % len(COULEURS_CLUSTERS)]
            self.graphique.create_oval(
                x - 3, y - 3, x + 3, y + 3,
                fill=couleur, outline=couleur,
                tags=("nuage", f"cluster-{affectation + 1}"),
            )

        for groupe in analyse["groupes"]:
            numero_cluster = groupe["numero"]
            couleur = COULEURS_CLUSTERS[
                (numero_cluster - 1) % len(COULEURS_CLUSTERS)
            ]
            x_centre, y_centre = projeter(*groupe["centre_pca"])
            self.graphique.create_polygon(
                x_centre, y_centre - 10,
                x_centre + 10, y_centre,
                x_centre, y_centre + 10,
                x_centre - 10, y_centre,
                fill=couleur, outline="#111111", width=2,
                tags=("centroide", f"cluster-{numero_cluster}"),
            )
            self.graphique.create_oval(
                x_centre - 2, y_centre - 2, x_centre + 2, y_centre + 2,
                fill=WHITE, outline="#111111", width=1,
            )
            representant = groupe["representatif"]
            x_rep, y_rep = projeter(*groupe["representatif_pca"])
            self.graphique.create_oval(
                x_rep - 7, y_rep - 7, x_rep + 7, y_rep + 7,
                outline=couleur, width=2,
                tags=("representant", f"cluster-{numero_cluster}"),
            )
            self.graphique.create_text(
                x_rep, y_rep, text="R", fill=couleur,
                font=("Segoe UI", 8, "bold"),
            )
            intervalle_legende = min(
                31, (bas - haut) / analyse["nombre_clusters"]
            )
            ligne_legende = (
                haut + 12 + (groupe["numero"] - 1) * intervalle_legende
            )
            self.graphique.create_oval(
                droite + 16, ligne_legende - 4,
                droite + 24, ligne_legende + 4,
                fill=couleur, outline="",
            )
            self.graphique.create_polygon(
                droite + 31, ligne_legende - 5,
                droite + 36, ligne_legende,
                droite + 31, ligne_legende + 5,
                droite + 26, ligne_legende,
                fill=couleur, outline="#111111", width=1,
            )
            self.graphique.create_text(
                droite + 41, ligne_legende,
                text=(
                    f"Cluster {numero_cluster} "
                    f"({groupe['nombre']})"
                ),
                anchor="w", fill=TEXT, font=("Segoe UI", 8),
            )
            self.graphique.create_text(
                droite + 41, ligne_legende + 13,
                text=f"R : {representant['Name']}",
                anchor="w", fill=MUTED, font=("Segoe UI", 8),
            )
        self.graphique.create_text(
            droite + 15, hauteur - 15,
            text="● Pokémon   ◇ centroïde   R représentant",
            anchor="w", fill=MUTED, font=("Segoe UI", 8),
        )
