"""Services sans interface graphique pour un futur studio local."""
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from donnees import Tokenizer
    from modele import TysonLM

from memoire import Memoire, TypeFiche
from vision import Narrateur


@dataclass
class Studio:
    memoire: Memoire
    narrateur: Narrateur

    def proposer_scene(self, univers: str, cle: str, amorce: str,
                       selection: tuple[int, ...] = (), ordre: int = 0) -> int:
        """N’injecter que les fiches canoniques sélectionnées dans le même univers."""
        canon = {f.numero: f.texte for f in self.memoire.consulter(univers)}
        if not amorce.strip() or any(n not in canon for n in selection):
            raise ValueError("Amorce vide ou sélection hors canon.")
        entree = "\n".join([*(canon[n] for n in selection), amorce])
        suite = self.narrateur.continuer(entree)
        return self.memoire.proposer(univers, cle, TypeFiche.SCENE, amorce + suite, ordre)


@dataclass
class GenerationLocale:
    """Adaptateur de génération. Aucune sélection automatique des souvenirs."""
    modele: "TysonLM"
    tokenizer: "Tokenizer"
    longueur: int = 80
    temperature: float = .85
    graine: int = 42

    def continuer(self, amorce: str) -> str:
        from mesures import sample
        from donnees import normalize

        amorce = normalize(amorce)
        if len(amorce) > self.modele.context:
            raise ValueError("Amorce trop longue. Réduire les fiches ou les observations.")
        texte = sample(self.modele, self.tokenizer, amorce, self.longueur,
                       self.graine, self.temperature)
        return texte[len(amorce):]
