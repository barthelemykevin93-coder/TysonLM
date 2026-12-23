"""Comparer des évaluations ayant le même protocole et le même texte inédit."""
import argparse
import json
from pathlib import Path


def comparer(chemins: list[Path]) -> list[dict]:
    resultats = []
    protocole = None
    for chemin in chemins:
        data = json.loads(chemin.read_text(encoding="utf-8"))
        cle = (data["hashes"]["validation"], data["chars"], data["context"])
        if protocole is not None and cle != protocole:
            raise ValueError("Comparaison refusée. Vérifier validation, vocabulaire et contexte.")
        protocole = cle
        for mesure in data["history"]:
            resultats.append(dict(
                fichier=str(chemin), version=data["version"], etape=mesure["step"],
                apprentissage=mesure["train_nll"], validation=mesure["validation_nll"],
                ecart=mesure["gap"], reference=data["references"]["unigram_validation"],
                secondes=mesure["elapsed_s"], pic_mio=mesure.get("peak_mib"),
            ))
    return resultats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rapports", type=Path, nargs="+")
    try:
        for ligne in comparer(parser.parse_args().rapports):
            print(json.dumps(ligne, ensure_ascii=False))
    except (OSError, KeyError, ValueError) as erreur:
        raise SystemExit(str(erreur)) from None
