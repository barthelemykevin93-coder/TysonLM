"""Vérification complémentaire à faible empreinte des passages entre partitions."""
from corpus031 import BASE, historical
import json
import re


def simplify(text):
    return re.sub(r"\s+", " ",text.casefold().replace("’","'")).strip()


def documents(split):
    if split=="archives":
        for doc in historical():
            yield simplify(doc)
    else:
        for doc in json.loads((BASE/"manifeste.json").read_bytes())["works"]:
            if doc["split"]==split:
                yield simplify((BASE/"prepares"/(doc["id"]+".txt")).read_text(encoding="utf-8"))


def audit():
    # Empreintes par hachage Python en mémoire, comparaison exacte sur chaque candidat.
    # Un segment commun de 95 caractères contient toujours une ancre de 64 au pas de 32.
    order = ["archives","validation","test","train"]
    result = {}
    for i,split in enumerate(order[:-1]):
        anchors = {text[j:j+64] for text in documents(split) for j in range(0,len(text)-63,32)}
        for other in order[i+1:]:
            found = sum(text[j:j+64] in anchors for text in documents(other) for j in range(len(text)-63))
            result[split+" / "+other] = found
    print(result)
    if any(result.values()):
        raise ValueError("Passages partagés à examiner.")
    (BASE/"audit-passages.json").write_text(json.dumps(result, indent=2),encoding="utf8")


if __name__=="__main__":
    audit()
