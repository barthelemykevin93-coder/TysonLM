"""Contrats locaux pour la v0.6. Aucun encodeur ni décodeur réel n’est fourni."""
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TypeVar

Vecteur = TypeVar("Vecteur")
Sortie = TypeVar("Sortie", covariant=True)
Entree = TypeVar("Entree", contravariant=True)


@dataclass(frozen=True)
class Image:
    nom: str
    contenu: bytes

    @classmethod
    def lire(cls, fichier: Path):
        # Lecture bornée. Le futur décodeur devra valider format et dimensions.
        limite = 8 * 2**20
        with fichier.open("rb") as flux:
            contenu = flux.read(limite + 1)
        if not 0 < len(contenu) <= limite:
            raise ValueError("Fichier vide ou supérieur à 8 Mio.")
        return cls(fichier.name, contenu)


@dataclass(frozen=True)
class Observation:
    decor: str
    personnages: str
    interactions: str
    incertitudes: str = ""

    def decrire(self) -> str:
        return " | ".join(x for x in (self.decor, self.personnages, self.interactions,
                                      self.incertitudes) if x)


class Encodeur(Protocol[Sortie]):
    def encoder(self, image: Image) -> Sortie: ...


class Alignement(Protocol[Entree]):
    def decrire(self, vecteur: Entree, precedentes: tuple[Observation, ...]) -> Observation: ...


class Narrateur(Protocol):
    def continuer(self, amorce: str) -> str: ...


def suite(fichiers: list[Path], encodeur: Encodeur[Vecteur], alignement: Alignement[Vecteur],
          narrateur: Narrateur, amorce: str) -> str:
    if not 1 <= len(fichiers) <= 12:
        raise ValueError("Sélectionner de 1 à 12 images, dans l’ordre narratif.")
    observations = []
    for fichier in fichiers:
        vecteur = encodeur.encoder(Image.lire(fichier))
        observation = alignement.decrire(vecteur, tuple(observations))
        if not isinstance(observation, Observation) or not observation.decrire().strip():
            raise ValueError("L’alignement doit fournir une observation textuelle.")
        observations.append(observation)
    indications = [f"[Image {i}] {o.decrire()}" for i, o in enumerate(observations, 1)]
    return narrateur.continuer("\n".join([*indications, amorce]))
