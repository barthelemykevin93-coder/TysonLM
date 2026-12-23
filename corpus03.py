"""Import borné par œuvre, avec provenance, pour les expériences littéraires."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from configuration import ROOT
from donnees import normalize

MANIFEST = ROOT / "litterature/manifeste.json"
SPLITS = ("train", "validation", "test")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_source(path: Path, encoding=None):
    if path.stat().st_size > 512_000:
        raise ValueError(f"Fichier trop grand : {path}")
    raw = path.read_bytes()
    if not encoding:
        if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
            encoding = "utf-16"
        else:
            try:
                raw.decode("utf-8-sig")
                encoding = "utf-8-sig" if raw.startswith(b"\xef\xbb\xbf") else "utf-8"
            except UnicodeDecodeError:
                encoding = "cp1252"
    text = normalize(raw.decode(encoding))
    if not text.strip():
        raise ValueError(f"Fichier vide : {path}")
    return text, encoding, digest(raw)


def render(text):
    rows = json.loads(text)
    if not isinstance(rows, list) or not rows:
        raise ValueError("Liste de paragraphes requise.")
    turns = Counter()
    lines = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("text"), str):
            raise ValueError("Paragraphe incorrect.")
        line = normalize(row["text"])
        if "speaker" in row:
            if not row["speaker"].strip() or not line.strip():
                raise ValueError("Interlocuteur ou réplique vide.")
            turns[row["speaker"]] += 1
        lines.append(line)
    return "\n".join(lines), dict(turns)


def build(manifest=MANIFEST):
    items = json.loads(manifest.read_text(encoding="utf-8-sig"))
    groups = {s: [] for s in SPLITS}
    stats = {"documents": [], "duplicates": []}
    works, hashes, windows = {}, {}, {}
    total = 0
    for entry in items:
        split = entry["split"]
        work = entry["work"]
        if split not in groups or not all(entry[k].strip() for k in ("source", "license", "work")):
            raise ValueError("Partition ou provenance incomplète.")
        if works.setdefault(work, split) != split:
            raise ValueError(f"Œuvre partagée : {work}")
        path = (manifest.parent / entry["path"]).resolve()
        if not path.is_relative_to(manifest.parent.resolve()) or path.suffix not in (".txt", ".json"):
            raise ValueError("Source hors du dossier autorisé.")
        total += path.stat().st_size
        if total > 1_000_000:
            raise ValueError("Plafond du corpus expérimental dépassé.")
        text, codec, sha = read_source(path, entry.get("encoding"))
        text, turns = render(text) if path.suffix == ".json" else (text, {})
        if not text.strip() or "\t" in text:
            raise ValueError("Texte vide ou tabulation réservée à la fin de document.")
        key = re.sub(r"\s+", " ", text.casefold()).strip()
        fingerprint = digest(key.encode())
        if fingerprint in hashes:
            if hashes[fingerprint] != split:
                raise ValueError("Doublon entre partitions.")
            stats["duplicates"].append(entry)
            continue
        hashes[fingerprint] = split
        for i in range(len(key)-63):
            sig = hashlib.blake2b(key[i:i+64].encode(), digest_size=12).digest()
            if windows.setdefault(sig, split) != split:
                raise ValueError(f"Passage de 64 caractères réutilisé : {work}")
        groups[split].append(text)
        stats["documents"].append(dict(entry, codec=codec, sha256=sha, turns=turns,
                                       characters=len(text), words=len(text.split()),
                                       paragraphs=len(text.split("\n\n"))))
    if not all(groups.values()):
        raise ValueError("Trois partitions non vides requises.")
    stats["summary"] = {
        s: dict(documents=len(d), characters=sum(map(len, d)),
                words=sum(len(t.split()) for t in d), unique=len(set("".join(d))))
        for s, d in groups.items()}
    stats["signature"] = digest(json.dumps(stats["documents"], sort_keys=True).encode())
    return groups, stats


def chunks(text, size=64, training=False):
    """Même découpage pour les deux tokenizers, amorce exclue des cibles."""
    source = text + ("\t" if training else "")
    start = 0
    while start < len(source):
        end = min(start + size, len(source))
        if end < len(source):
            boundary = source.rfind(" ", start + size//2, end)
            if boundary >= 0:
                end = boundary + 1
        yield source[start-1] if start else "\n", source[start:end]
        start = end
