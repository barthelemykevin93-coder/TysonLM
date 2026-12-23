"""TysonBench v2. Le fichier de références reste isolé de l'apprentissage."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import unicodedata

PATH = Path(__file__).with_name('bench_v2.txt')


def rows():
    """Lire les situations dans un ordre figé. Les réponses ne font jamais partie du contexte."""
    cat, intent = None, None
    for i, line in enumerate(PATH.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        if line.startswith("[") and line.endswith("]"):
            cat, intent = line[1:-1].split()
            continue
        head, turns, answer, *other = line.split('|')
        family, _, alt = head.partition(" ")
        *before, question = turns.split("~")
        if not cat or not family or len(before) % 2:
            raise ValueError(f"{PATH.name}, ligne {i} : famille ou rôles")
        notes = {}
        if other and other[-1].startswith("@"):
            for pair in other.pop()[1:].split(","):
                key, value = pair.split("=")
                if key in notes or not key or not value:
                    raise ValueError(f"{PATH.name}, ligne {i} : note invalide")
                notes[key] = value
        if bool(notes) != (cat == "mémoire"):
            raise ValueError(f"{PATH.name}, ligne {i} : attribution de mémoire")
        if len(set(other + [answer])) != len(other) + 1:
            raise ValueError(f"{PATH.name}, ligne {i} : variante répétée")
        for text in [question, answer, *before, *other, *notes.values()]:
            if (not text or text != text.strip() or not text.isprintable()
                    or unicodedata.normalize("NFC", text) != text or "�" in text
                    or "Moi :" in text or "TysonLM :" in text):
                raise ValueError(f"{PATH.name}, ligne {i} : contenu invalide")
        record = dict(q=question, a=answer, h=[before[j:j+2] for j in range(0,len(before),2)],
                      family=f"v2.{cat}.{family}", cat=cat, intent=alt or intent, accept=other)
        if notes:
            record["notes"] = notes
        if cat == "personnage":
            record["profile"] = "yasuke"
        if cat in ("lexique", "polysémie"):
            record["lexicon"] = True
        yield record


def key(text):
    """Normalisation stricte pour contrôler les recouvrements de questions."""
    return ''.join(ch for ch in unicodedata.normalize("NFKD", text.casefold()) if ch.isalnum())


def summary():
    """Compte chaque dossier mémoire séparément, même avec une question identique."""
    items = list(rows())
    cats = Counter(x["cat"] for x in items)
    if len(cats) != 20 or set(cats.values()) != {15}:
        raise ValueError("Nombre de tests inattendu")
    contexts = set()
    for x in items:
        fields = [x["q"], x["h"], x.get("notes", {}), x.get("profile", "tyson")]
        sig = json.dumps(fields, sort_keys=True, ensure_ascii=False)
        if sig in contexts:
            raise ValueError("Deux situations identiques")
        contexts.add(sig)
    return dict(n=len(items), categories=dict(cats),
                questions=len({key(x["q"]) for x in items}),
                families=len({x["family"] for x in items}),
                history=dict(Counter(len(x["h"]) + 1 for x in items)),
                intents=dict(Counter(x["intent"] for x in items)),
                sha256=hashlib.sha256(PATH.read_bytes()).hexdigest())


if __name__ == "__main__":
    print(json.dumps(summary(), ensure_ascii=False, indent=2))
