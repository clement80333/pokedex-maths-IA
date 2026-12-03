"""Niveaux 2 et 3 : glisser-déposer une image, identifier le Pokémon et ses types."""

import queue
import threading
import tkinter as tk
from tkinter import filedialog, ttk

from pokedex_data import STAT_COLUMNS

try:
    from PIL import Image, ImageTk
except ImportError:
    Image = ImageTk = None

try:
    from tkinterdnd2 import DND_FILES
except ImportError:  # le glisser-déposer est optionnel
    DND_FILES = None


BG = "#f1f3f5"
WHITE = "#ffffff"
NAVY = "#173b3b"
TEXT = "#202b32"
MUTED = "#64747b"
RED = "#a32929"
SCREEN = "#edf5e9"
TYPES_IMAGES = (
    ("Images", "*.png *.jpg *.jpeg *.gif *.bmp *.webp"),
    ("Tous les fichiers", "*.*"),
)


class ImageAnalysisView(tk.Frame):
    """Onglet « Analyse d'image » : dépôt d'une image puis fiche du Pokémon."""

    def __init__(self, parent, donnees, classificateur, ouvrir_fiche=None,
                 couleurs_types=None):
        super().__init__(parent, bg=BG, padx=22, pady=20)
        self.donnees = donnees
        self.classificateur = classificateur
        self.ouvrir_fiche = ouvrir_fiche
        self.couleurs_types = couleurs_types or {}
        self.par_nom = {p["Name"]: p for p in donnees.pokedex}
        self.modeles = None
        self._photo = None
        self._creer_interface()
        self._charger_modeles()

    # ------------------------------------------------------------------ UI
    def _creer_interface(self):
        tk.Label(
            self, text="ANALYSE D'IMAGE",
            font=("Segoe UI", 20, "bold"), fg=NAVY, bg=BG
        ).pack(anchor="w")
        self.sous_titre = tk.Label(
            self, text="Chargement des modèles…",
            font=("Segoe UI", 10), fg=MUTED, bg=BG, justify="left",
        )
        self.sous_titre.pack(anchor="w", pady=(4, 12))

        corps = tk.Frame(self, bg=BG)
        corps.pack(fill="both", expand=True)
        corps.grid_columnconfigure(1, weight=1)
        corps.grid_rowconfigure(0, weight=1)

        gauche = tk.Frame(corps, bg=BG)
        gauche.grid(row=0, column=0, sticky="ns", padx=(0, 14))
        self.zone_depot = tk.Label(
            gauche, width=36, height=14, bg=WHITE, fg=MUTED,
            text="Glissez-déposez une image de Pokémon ici",
            font=("Segoe UI", 11), relief="groove", bd=2, wraplength=240,
        )
        self.zone_depot.pack()
        tk.Button(
            gauche, text="Importer une image…", command=self._choisir_fichier,
            font=("Segoe UI", 10, "bold"), bg=NAVY, fg=WHITE,
            activebackground="#285b54", activeforeground=WHITE,
            relief="flat", padx=12, pady=7, cursor="hand2",
        ).pack(fill="x", pady=(10, 0))

        if DND_FILES is not None and hasattr(self.zone_depot, "drop_target_register"):
            self.zone_depot.drop_target_register(DND_FILES)
            self.zone_depot.dnd_bind("<<Drop>>", self._deposer)
        else:
            self.zone_depot.config(
                text=(
                    "Glisser-déposer indisponible (pip install tkinterdnd2).\n"
                    "Utilisez le bouton ci-dessous."
                )
            )

        self.resultat = tk.Frame(
            corps, bg=SCREEN, padx=20, pady=16,
            highlightbackground="#c8d7c3", highlightthickness=1,
        )
        self.resultat.grid(row=0, column=1, sticky="nsew")
        tk.Label(
            self.resultat, text="Le résultat de l'analyse s'affichera ici.",
            font=("Segoe UI", 11), fg=MUTED, bg=SCREEN,
        ).pack(pady=40)

    # ------------------------------------------------------------- modèles
    def _charger_modeles(self):
        """Charge les modèles dans un fil secondaire (le fichier est gros) ;
        le fil principal Tk vient lire le résultat via une file."""
        resultat = queue.Queue()

        def charger():
            try:
                from pokedex_vision import ModelesImages

                if not ModelesImages.disponible():
                    raise FileNotFoundError(
                        "dossier modeles_images/ incomplet : lancez d'abord "
                        "« python entrainer_modeles_images.py »."
                    )
                resultat.put((ModelesImages(), None))
            except Exception as erreur:  # affiché tel quel à l'utilisateur
                resultat.put((None, str(erreur)))

        def verifier():
            try:
                modeles, erreur = resultat.get_nowait()
            except queue.Empty:
                self.after(200, verifier)
            else:
                self._modeles_charges(modeles, erreur)

        threading.Thread(target=charger, daemon=True).start()
        self.after(200, verifier)

    def _modeles_charges(self, modeles, erreur):
        self.modeles = modeles
        if erreur:
            self.sous_titre.config(text=f"Modèles indisponibles : {erreur}", fg=RED)
            return
        res = modeles.resultats
        texte = (
            "Déposez une image : le Pokédex identifie le Pokémon (niveau 3) "
            "et estime son ou ses types directement depuis l'image (niveau 2)."
        )
        if res:
            texte += (
                f"\nTest sur images jamais vues : identification "
                f"{res.get('identification_exactitude', 0):.0%}, "
                f"type principal (modèle direct) "
                f"{res.get('type_direct_exactitude', 0):.0%}."
            )
        self.sous_titre.config(text=texte, fg=MUTED)

    # -------------------------------------------------------------- entrée
    def _deposer(self, evenement):
        chemins = self.tk.splitlist(evenement.data)
        if chemins:
            self.analyser(chemins[0])

    def _choisir_fichier(self):
        chemin = filedialog.askopenfilename(
            parent=self, title="Choisir une image", filetypes=TYPES_IMAGES
        )
        if chemin:
            self.analyser(chemin)

    def analyser(self, chemin):
        if ImageTk is None:
            self._message("Pillow n'est pas installé : pip install pillow", erreur=True)
            return
        from pokedex_vision import ouvrir_image

        try:
            image = ouvrir_image(chemin)
        except Exception as erreur:
            self._message(f"Impossible d'ouvrir l'image : {erreur}", erreur=True)
            return
        apercu = image.copy()
        apercu.thumbnail((260, 260))
        self._photo = ImageTk.PhotoImage(apercu)
        self.zone_depot.config(image=self._photo, text="", width=260, height=260)

        if self.modeles is None:
            self._message("Les modèles ne sont pas encore chargés.", erreur=True)
            return
        self._afficher(self.modeles.analyser(image))

    # ------------------------------------------------------------ affichage
    def _vider(self):
        for widget in self.resultat.winfo_children():
            widget.destroy()

    def _message(self, texte, erreur=False):
        self._vider()
        tk.Label(
            self.resultat, text=texte, font=("Segoe UI", 11),
            fg=RED if erreur else MUTED, bg=SCREEN, wraplength=520,
        ).pack(pady=40)

    def _badges(self, parent, types):
        cadre = tk.Frame(parent, bg=SCREEN)
        for type_pokemon in types:
            tk.Label(
                cadre, text=type_pokemon, font=("Segoe UI", 10, "bold"),
                fg=WHITE, bg=self.couleurs_types.get(type_pokemon.casefold(), NAVY),
                padx=10, pady=3,
            ).pack(side="left", padx=(0, 6))
        return cadre

    def _afficher(self, analyse):
        self._vider()
        nom, proba = analyse["propositions"][0]
        pokemon = self.par_nom.get(nom)

        # --- Niveau 3 : identification
        tk.Label(
            self.resultat, text="POKÉMON IDENTIFIÉ",
            font=("Segoe UI", 9, "bold"), fg=MUTED, bg=SCREEN,
        ).pack(anchor="w")
        ligne = tk.Frame(self.resultat, bg=SCREEN)
        ligne.pack(fill="x")
        tk.Label(
            ligne, text=f"#{pokemon['#']} {nom}" if pokemon else nom,
            font=("Segoe UI", 20, "bold"), fg=TEXT, bg=SCREEN,
        ).pack(side="left")
        tk.Label(
            ligne, text=f"  confiance {proba:.0%}",
            font=("Segoe UI", 10), fg=MUTED, bg=SCREEN,
        ).pack(side="left", pady=(8, 0))
        if pokemon is not None and self.ouvrir_fiche is not None:
            tk.Button(
                ligne, text="Ouvrir la fiche →",
                command=lambda: self.ouvrir_fiche(pokemon),
                bg=NAVY, fg=WHITE, relief="flat", padx=10, pady=4,
                cursor="hand2",
            ).pack(side="right")
        autres = ", ".join(
            f"{n} ({p:.0%})" for n, p in analyse["propositions"][1:]
        )
        if autres:
            tk.Label(
                self.resultat, text=f"Autres possibilités : {autres}",
                font=("Segoe UI", 9), fg=MUTED, bg=SCREEN,
            ).pack(anchor="w", pady=(0, 8))

        if pokemon is not None:
            types = [pokemon["Type 1"]] + (
                [pokemon["Type 2"]] if pokemon["Type 2"] else []
            )
            self._badges(self.resultat, types).pack(anchor="w", pady=(0, 8))
            self._fiche(pokemon)

        # --- Niveau 2 : types estimés directement depuis l'image
        ttk.Separator(self.resultat).pack(fill="x", pady=10)
        tk.Label(
            self.resultat,
            text="TYPES ESTIMÉS DIRECTEMENT DEPUIS L'IMAGE (niveau 2)",
            font=("Segoe UI", 9, "bold"), fg=MUTED, bg=SCREEN,
        ).pack(anchor="w")
        self._badges(self.resultat, analyse["types_predits"]).pack(
            anchor="w", pady=(4, 4)
        )
        scores = "   ".join(
            f"{t} {s:.0%}" for t, s in analyse["scores_types"][:5]
        )
        tk.Label(
            self.resultat, text=f"Scores : {scores}",
            font=("Segoe UI", 9), fg=MUTED, bg=SCREEN, wraplength=520,
            justify="left",
        ).pack(anchor="w")

    def _fiche(self, pokemon):
        stats = [int(pokemon[c]) for _, c in STAT_COLUMNS]
        for (nom, _), valeur in zip(STAT_COLUMNS, stats):
            ligne = tk.Frame(self.resultat, bg=SCREEN)
            ligne.pack(fill="x", pady=1)
            tk.Label(
                ligne, text=nom, width=12, anchor="w",
                font=("Segoe UI", 9), fg=TEXT, bg=SCREEN,
            ).pack(side="left")
            ttk.Progressbar(
                ligne, style="Stat.Horizontal.TProgressbar",
                maximum=255, value=valeur,
            ).pack(side="left", fill="x", expand=True, padx=10)
            tk.Label(
                ligne, text=str(valeur), width=4, anchor="e",
                font=("Segoe UI", 9, "bold"), fg=TEXT, bg=SCREEN,
            ).pack(side="right")

        legendaire = pokemon["Legendary"].strip().casefold() == "true"
        infos = (
            f"Total : {sum(stats)}    •    Génération : {pokemon['Generation']}"
            f"    •    Légendaire : {'Oui' if legendaire else 'Non'}"
        )
        # Rappel du niveau 1 : groupe k-moyennes + probabilité de légendaire.
        try:
            groupe = self.classificateur.cluster_pour_statistiques(stats, 4)
            proba = self.classificateur.predire_probabilites(
                stats, "Légendaire", "Forêt aléatoire"
            ).get("Légendaire", 0.0)
        except Exception:
            groupe, proba = None, None
        if groupe is not None:
            infos += f"\nGroupe statistique (niveau 1) : Groupe {groupe['numero']}"
        if proba is not None:
            infos += f"    •    Probabilité de légendaire (niveau 1) : {proba:.0%}"
        tk.Label(
            self.resultat, text=infos, font=("Segoe UI", 9), fg=MUTED,
            bg=SCREEN, justify="left",
        ).pack(anchor="w", pady=(6, 0))
