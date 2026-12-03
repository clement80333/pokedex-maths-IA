"""Niveau 3 : classer et organiser les Pokémon selon leurs types."""

import tkinter as tk
from tkinter import ttk

from pokedex_data import STAT_COLUMNS


BG = "#f1f3f5"
WHITE = "#ffffff"
NAVY = "#173b3b"
TEXT = "#202b32"
MUTED = "#64747b"

MODES = (
    "Type principal (Type 1)",
    "Tous les types (Type 1 ou Type 2)",
    "Combinaison de types",
)


class TypesView(tk.Frame):
    """Arborescence type -> Pokémon, avec effectifs et moyennes par groupe."""

    def __init__(self, parent, donnees, ouvrir_fiche=None):
        super().__init__(parent, bg=BG, padx=22, pady=20)
        self.donnees = donnees
        self.ouvrir_fiche = ouvrir_fiche
        self.mode = tk.StringVar(value=MODES[0])
        self.generation_1 = tk.BooleanVar(value=False)
        self._pokemon_par_ligne = {}
        self._creer_interface()
        self._remplir()

    def _creer_interface(self):
        tk.Label(
            self, text="POKÉMON CLASSÉS PAR TYPE",
            font=("Segoe UI", 20, "bold"), fg=NAVY, bg=BG
        ).pack(anchor="w")
        tk.Label(
            self,
            text=(
                "Dépliez un type pour voir ses Pokémon. Double-cliquez sur "
                "un Pokémon pour ouvrir sa fiche."
            ),
            font=("Segoe UI", 10), fg=MUTED, bg=BG
        ).pack(anchor="w", pady=(4, 12))

        commandes = tk.Frame(self, bg=WHITE, padx=16, pady=10)
        commandes.pack(fill="x", pady=(0, 10))
        tk.Label(
            commandes, text="Regrouper par",
            font=("Segoe UI", 10, "bold"), fg=TEXT, bg=WHITE
        ).pack(side="left", padx=(0, 10))
        choix = ttk.Combobox(
            commandes, textvariable=self.mode, values=MODES,
            state="readonly", width=32,
        )
        choix.pack(side="left")
        choix.bind("<<ComboboxSelected>>", lambda _e: self._remplir())
        tk.Checkbutton(
            commandes, text="1re génération seulement",
            variable=self.generation_1, command=self._remplir,
            bg=WHITE, fg=TEXT, activebackground=WHITE,
            font=("Segoe UI", 10),
        ).pack(side="left", padx=(16, 0))
        tk.Button(
            commandes, text="Tout déplier",
            command=lambda: self._deplier(True),
            font=("Segoe UI", 9), bg="#f8fbf6", fg=TEXT,
            relief="solid", bd=1, padx=10, pady=4, cursor="hand2",
        ).pack(side="right")
        tk.Button(
            commandes, text="Tout replier",
            command=lambda: self._deplier(False),
            font=("Segoe UI", 9), bg="#f8fbf6", fg=TEXT,
            relief="solid", bd=1, padx=10, pady=4, cursor="hand2",
        ).pack(side="right", padx=(0, 8))

        cadre = tk.Frame(self, bg=WHITE, padx=8, pady=8)
        cadre.pack(fill="both", expand=True)
        colonnes = ("types", "total", "legendaire") + tuple(
            nom for nom, _ in STAT_COLUMNS
        )
        self.arbre = ttk.Treeview(cadre, columns=colonnes, height=18)
        self.arbre.heading("#0", text="Type / Pokémon")
        self.arbre.column("#0", width=230, stretch=True)
        entetes = {
            "types": ("Types", 140),
            "total": ("Total stats", 80),
            "legendaire": ("Légendaire", 90),
        }
        for colonne in colonnes:
            titre, largeur = entetes.get(colonne, (colonne, 70))
            self.arbre.heading(colonne, text=titre)
            self.arbre.column(colonne, width=largeur, anchor="center")
        barre = ttk.Scrollbar(cadre, orient="vertical", command=self.arbre.yview)
        self.arbre.configure(yscrollcommand=barre.set)
        self.arbre.pack(side="left", fill="both", expand=True)
        barre.pack(side="right", fill="y")
        self.arbre.bind("<Double-1>", self._double_clic)
        self.arbre.tag_configure("groupe", font=("Segoe UI", 10, "bold"))

    def _cles_groupe(self, pokemon):
        mode = self.mode.get()
        type_1, type_2 = pokemon["Type 1"], pokemon["Type 2"]
        if mode == MODES[0]:
            return [type_1]
        if mode == MODES[1]:
            return [type_1] + ([type_2] if type_2 else [])
        return [f"{type_1} / {type_2}" if type_2 else f"{type_1} (pur)"]

    def _remplir(self):
        self.arbre.delete(*self.arbre.get_children())
        self._pokemon_par_ligne = {}
        groupes = {}
        for pokemon in self.donnees.pokedex:
            if self.generation_1.get() and pokemon["Generation"] != "1":
                continue
            for cle in self._cles_groupe(pokemon):
                groupes.setdefault(cle, []).append(pokemon)

        for cle in sorted(groupes, key=lambda c: (-len(groupes[c]), c)):
            membres = groupes[cle]
            moyennes = [
                sum(int(p[colonne]) for p in membres) / len(membres)
                for _, colonne in STAT_COLUMNS
            ]
            nb_legendaires = sum(
                p["Legendary"].strip().casefold() == "true" for p in membres
            )
            parent = self.arbre.insert(
                "", "end", text=f"{cle}  ({len(membres)})",
                values=(
                    "moyenne du groupe", f"{sum(moyennes):.0f}",
                    f"{nb_legendaires}",
                    *(f"{m:.0f}" for m in moyennes),
                ),
                tags=("groupe",),
            )
            for pokemon in sorted(membres, key=lambda p: int(p["#"])):
                types = pokemon["Type 1"] + (
                    f" / {pokemon['Type 2']}" if pokemon["Type 2"] else ""
                )
                total = sum(int(pokemon[c]) for _, c in STAT_COLUMNS)
                ligne = self.arbre.insert(
                    parent, "end",
                    text=f"#{pokemon['#']}  {pokemon['Name']}",
                    values=(
                        types, total,
                        "Oui" if pokemon["Legendary"].strip().casefold()
                        == "true" else "Non",
                        *(pokemon[c] for _, c in STAT_COLUMNS),
                    ),
                )
                self._pokemon_par_ligne[ligne] = pokemon

    def _deplier(self, ouvrir):
        for ligne in self.arbre.get_children():
            self.arbre.item(ligne, open=ouvrir)

    def _double_clic(self, _event):
        ligne = self.arbre.focus()
        pokemon = self._pokemon_par_ligne.get(ligne)
        if pokemon is not None and self.ouvrir_fiche is not None:
            self.ouvrir_fiche(pokemon)
