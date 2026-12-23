"""Dialogues originaux v038. Aucune lecture des échanges de l'application."""
from pathlib import Path
import json
import re
import unicodedata

ROOT = Path(__file__).parent
PREV = ROOT.parent / "runs/v037"


def key(text):
    text = unicodedata.normalize("NFD", text.casefold())
    return "".join(c for c in text if c.isalnum())


def candidates():
    for path in sorted(ROOT.glob("social_*.txt")):
        split = 'val' if path.stem == 'social_validation' else 'train'
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if line.startswith("#") or not line.strip():
                continue
            parts = [unicodedata.normalize("NFC", p.strip()) for p in line.split("|")]
            if len(parts) < 4 or not all(parts):
                raise ValueError(f"{path.name} ligne {i}")
            intent, family, *fields = parts
            def record(q, a, h, cat):
                if not re.fullmatch("[A-Z_]+", intent) or len(q)+len(a)>470:
                    raise ValueError(f"{path.name} ligne {i}")
                return dict(q=q,a=a,h=h,intent=intent,family="quotidien38."+family,
                            split=split,cat=cat)
            if path.stem == "social_fils":
                # Dernière paire à apprendre, tours antérieurs comme contexte uniquement.
                if len(fields)%2 or len(fields)<4:
                    raise ValueError(f"{path.name} ligne {i}")
                yield record(*fields[-2:], [fields[j:j+2] for j in range(0,len(fields)-2,2)], "social")
            else:
                for j,q in enumerate(fields[1:]):
                    yield record(q,fields[0],[],"social" if j%2==0 else "reformulation")


def rows():
    blocked = set()
    for name in ("train", "tysonbench", "validation"):
        for r in json.loads((PREV/(name+".json")).read_text(encoding="utf8")):
            blocked.add(key(r["q"]))
    seen=set()
    for r in candidates():
        k = key("|".join([s for p in r["h"] for s in p]+[r["q"]]))
        if k not in blocked and k not in seen:
            seen.add(k)
            yield r


if __name__=="__main__":
    from collections import Counter
    data=list(rows())
    print(Counter((r['split'],r['cat']) for r in data))
    print(Counter(r['intent'] for r in data))
    print('Familles',len({r['family'] for r in data}),'Cibles',len({r['a'] for r in data}))
    print('Avec historique',sum(bool(r['h']) for r in data))
    print('Écartés',len(list(candidates()))-len(data))
    assert not {r['family'] for r in data if r['split']=='train'} & {r['family'] for r in data if r['split']=='val'}
