"""Préparation locale par œuvre, sans charger PyTorch."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata
import zlib

ROOT = Path(__file__).resolve().parent
BASE = ROOT/"edition031"
OUT = ROOT/"runs/v031"
CHARS = json.loads((ROOT/"runs/essai-001/tysonlm.metrics.json").read_bytes())["chars"]
WORD = re.compile(r"[^\W\d_]+(?:[’'-][^\W\d_]+)*",re.UNICODE)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        enc = "utf-16"
    else:
        enc = "utf-8-sig"
        try:
            raw.decode(enc)
        except UnicodeDecodeError:
            enc = "cp1252"
    text = raw.decode(enc).replace("\r\n","\n").replace("\r","\n")
    if not text.strip() or re.search(r"[\x00-\x08\x0b-\x1f\ufffd]|Ã©|Ã¨|â€™",text):
        raise ValueError(f"Texte vide ou suspect : {path}")
    return raw, enc, text


def project(text):
    """Le texte NFC reste intact sur disque. Les symboles inconnus ont un code explicite."""
    return text.translate({ord(c):f"~{ord(c):04X}~" for c in set(text)-set(CHARS)})


def historical():
    for path in [ROOT/"corpus.txt", *sorted((ROOT/"donnees").glob("*.txt"))]:
        yield path.read_text(encoding="utf-8")
    for path in sorted((ROOT/"litterature/sources").glob("*.json")):
        yield "\n".join(row["text"] for row in json.loads(path.read_bytes()))


class Overlap:
    """Doublons de documents et recherche de paragraphes proches par groupes de cinq mots."""
    def __init__(self):
        self.documents = {}
        self.index = {}
        self.examples = []

    def add(self, name, split, text):
        key = sha(" ".join(text.casefold().split()).encode())
        if key in self.documents:
            raise ValueError(f"Doublon : {name} / {self.documents[key]}")
        self.documents[key] = name
        for line in text.split("\n\n"):
            tokens = WORD.findall(line.casefold())
            if len(tokens)<20:
                continue
            grams = {zlib.crc32(" ".join(tokens[i:i+5]).encode()) for i in range(len(tokens)-4)}
            if not grams:
                continue
            signature = min(grams)
            old = self.index.get(signature)
            if old and old[0]!=name:
                other,group,previous = old
                phrase = WORD.findall(previous.casefold())
                prior = {zlib.crc32(" ".join(phrase[i:i+5]).encode()) for i in range(len(phrase)-4)}
                score = len(grams & prior)/len(grams | prior)
                if score >= .8:
                    self.examples.append((name,other,score))
                    if split!=group:
                        raise ValueError(f"Passage partagé entre {other} et {name}.")
            if old is None:
                self.index[signature] = name,split,line


def render(records):
    lines = []
    for row in records:
        if row["role"] not in ("utilisateur","instruction","personnage","action","narrateur"):
            raise ValueError("Rôle absent du schéma.")
        if row["role"]=="personnage" and not row.get("speaker"):
            raise ValueError("Personnage manquant.")
        if row["role"] not in ("instruction","utilisateur"):
            lines.append(row["text"])
    return "\n\n".join(lines)


def prepare():
    output = BASE/"prepares"
    output.mkdir(exist_ok=True)
    records = json.loads((BASE/"sources.json").read_bytes())
    prompts = json.loads((BASE/"amorces.json").read_bytes())
    overlap = Overlap()
    for i,doc in enumerate(historical()):
        overlap.add(f"historique-{i}","historique",doc)
    totals, genres, periods, vocab = Counter(), Counter(), Counter(), Counter()
    seen = set()
    for entry in records:
        ident = entry["id"]
        if not re.fullmatch(r"[a-z0-9]+",ident) or ident in seen:
            raise ValueError("Identifiant non valide ou dupliqué")
        seen.add(ident)
        local = ident.startswith("local")
        path = BASE/"bruts"/(ident+(".json" if local else ".txt"))
        raw,encoding,source = read(path)
        if not local and sha(raw)!=entry["sha256"]:
            raise ValueError(f"Édition différente : {ident}")
        if local:
            body = render(json.loads(source)["turns"])
        else:
            body = source[entry["start"]:entry["end"]]
        body = unicodedata.normalize("NFC",body)
        paragraphs = [re.sub(r"[ \t]*\n[ \t]*"," ",p.strip())
                      for p in re.split(r"\n[ \t]*\n(?:[ \t]*\n)*",body) if p.strip()]
        text = "\n\n".join(paragraphs)
        if not text or re.search(r"(?i)gutenberg|proofreaders|transcriber|\t|~",text):
            raise ValueError(f"Vérifier le nettoyage de {ident}.")
        if any(x["prompt"].casefold() in text.casefold() for x in prompts):
            raise ValueError("Amorce réservée trouvée dans le corpus.")
        overlap.add(ident,entry["split"],text)
        missing = {c:text.count(c) for c in sorted(set(text)-set(CHARS))}
        encoded = project(text)
        if not all(c in CHARS for c in set(encoded)):
            raise ValueError("Hors vocabulaire.")
        data = text.encode()
        target = output/(ident+".txt")
        target.write_bytes(data)
        ids = bytes(encoded.translate({ord(c):i for i,c in enumerate(CHARS)}),"latin1")
        (output/(ident+".ids")).write_bytes(ids)
        words = WORD.findall(text.casefold())
        if entry["split"]=="train":
            vocab.update(words)
        entry.update(bytes_raw=len(raw),bytes_clean=len(data),sha256=sha(raw),clean_sha256=sha(data),
                     ids_sha256=sha(ids),characters=len(text),model_chars=len(ids),
                     words=len(words),types=len(set(words)),paragraphs=len(paragraphs),oov=missing,
                     dialogue_lines=sum(p.startswith(("—","--","«","- ")) for p in paragraphs),
                     encoding=encoding,operations=["LF","NFC","suppression des césures de ligne physiques",
                     "séparation par paragraphes","rendu des tours" if local else "extraction du corps selon bornes LF",
                     "échappement hexadécimal des inconnus dans les ids uniquement"])
        totals[entry["split"]] += len(text)
        genres[entry["genre"]] += len(text)
        periods[(entry["year"]-1)//100+1] += len(text)
    result = dict(works=records, totals=totals, genres=genres, centuries=periods,
                  near=overlap.examples, train_types=len(vocab),train_words=vocab.total(),
                  frequent=vocab.most_common(100),hapax=sum(n==1 for n in vocab.values()))
    (BASE/"manifeste.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
    print(totals,genres,periods,len(vocab),vocab.total(),len(overlap.examples))
    for e in records:
        print(e["id"],e["characters"], e["oov"],e["dialogue_lines"])


if __name__=="__main__":
    prepare()
