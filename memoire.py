"""Journal local, distinct du modèle. Toute nouvelle information est une proposition."""
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
import sqlite3


class Statut(StrEnum):
    PROPOSITION = "proposition"
    CANON = "canon"
    EXCLU = "non_canonique"


class TypeFiche(StrEnum):
    PERSONNAGE = "personnage"
    PHYSIQUE = "physique"
    PERSONNALITE = "personnalite"
    RELATION = "relation"
    EVENEMENT = "evenement"
    DIALOGUE = "dialogue"
    REGLE = "regle"
    SCENE = "scene"


@dataclass(frozen=True)
class Fiche:
    univers: str
    numero: int
    cle: str
    type_fiche: TypeFiche
    texte: str
    ordre: int
    statut: Statut


def verifier(valeur: str):
    if not isinstance(valeur, str) or not valeur.strip() or valeur != valeur.strip():
        raise ValueError("Identifiant ou texte vide, ou espaces aux extrémités.")


class Memoire:
    """Une base dédiée, un journal en ajout seul, des clés strictement locales à un univers."""
    def __init__(self, path: Path):
        if path.suffix != ".sqlite3":
            raise ValueError("Choisir un fichier dédié .sqlite3.")
        self.db = sqlite3.connect(path)
        with self.db:
            self.db.execute("""
                CREATE TABLE IF NOT EXISTS tyson_journal (
                    id INTEGER PRIMARY KEY,
                    univers TEXT NOT NULL, cle TEXT NOT NULL, categorie TEXT NOT NULL,
                    texte TEXT NOT NULL, ordre INTEGER NOT NULL,
                    statut TEXT NOT NULL, origine INTEGER,
                    inscrit_le TEXT DEFAULT CURRENT_TIMESTAMP
                )""")
            self.db.execute("""CREATE INDEX IF NOT EXISTS tyson_univers
                               ON tyson_journal(univers, id)""")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.db.close()

    def proposer(self, univers: str, cle: str, categorie: TypeFiche,
                 texte: str, ordre: int = 0) -> int:
        verifier(univers)
        verifier(cle)
        if not texte.strip() or type(ordre) is not int:
            raise ValueError("Contenu vide ou ordre chronologique non entier.")
        with self.db:
            cursor = self.db.execute("""
                INSERT INTO tyson_journal(univers, cle, categorie, texte, ordre, statut)
                VALUES (?, ?, ?, ?, ?, ?)""",
                (univers, cle, TypeFiche(categorie), texte, ordre, Statut.PROPOSITION))
            return cursor.lastrowid

    def decider(self, univers: str, numero: int, statut: Statut):
        """Le numéro doit être celui de la proposition, dans le même univers."""
        verifier(univers)
        statut = Statut(statut)
        if statut == Statut.PROPOSITION:
            raise ValueError("Décision attendue.")
        with self.db:
            cursor = self.db.execute("""
                INSERT INTO tyson_journal(univers, cle, categorie, texte, ordre, statut, origine)
                SELECT univers, cle, categorie, texte, ordre, ?, id FROM tyson_journal
                WHERE univers=? AND id=? AND origine IS NULL""", (statut, univers, numero))
            if cursor.rowcount != 1:
                raise KeyError("Proposition introuvable dans cet univers.")

    def historique(self, univers: str) -> list[Fiche]:
        verifier(univers)
        rows = self.db.execute("""
            SELECT COALESCE(origine,id), cle, categorie, texte, ordre, statut
            FROM tyson_journal WHERE univers=? ORDER BY id""", (univers,))
        return [Fiche(univers, n, k, TypeFiche(c), t, o, Statut(s))
                for n, k, c, t, o, s in rows]

    def consulter(self, univers: str, statut: Statut = Statut.CANON) -> list[Fiche]:
        """Une proposition ou son refus ne remplace jamais le canon existant."""
        statut = Statut(statut)
        actifs = {}
        canon = {}
        for fiche in self.historique(univers):
            cle = (fiche.type_fiche, fiche.cle)
            if fiche.statut == Statut.CANON:
                if cle in canon:
                    n = canon[cle]
                    actifs[n] = replace(actifs[n], statut=Statut.EXCLU)
                canon[cle] = fiche.numero
            elif canon.get(cle) == fiche.numero:
                del canon[cle]
            actifs[fiche.numero] = fiche
        return sorted((f for f in actifs.values() if f.statut == statut),
                      key=lambda f: (f.ordre, f.numero))
