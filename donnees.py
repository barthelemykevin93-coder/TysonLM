"""Textes UTF-8 et fenêtres du modèle caractère par caractère."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import string
import unicodedata

import torch

# Alphabet fixé avant lecture de la validation, complété par le texte d'apprentissage.
FR = string.ascii_letters + string.digits + string.punctuation + " \n\t" + (
    "àâäçéèêëîïôöùûüÿœæÀÂÄÇÉÈÊËÎÏÔÖÙÛÜŸŒÆ—–’«»…\u00a0\u202f“”"
)
MAX_BYTES = 2_000_000


def normalize(text: str) -> str:
    text = text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    if "\x00" in text:
        raise ValueError("Caractère nul dans le texte.")
    return unicodedata.normalize("NFC", text)


def read_text(path: Path) -> str:
    if path.stat().st_size > MAX_BYTES:
        raise ValueError(f"{path} dépasse le plafond du profil CPU ({MAX_BYTES} octets).")
    return normalize(path.read_text(encoding="utf-8"))


class Tokenizer:
    def __init__(self, chars: list[str]):
        if not chars or len(set(chars)) != len(chars) or any(len(c) != 1 for c in chars):
            raise ValueError("Vocabulaire de caractères invalide.")
        self.chars = list(chars)
        self.index = {c: i for i, c in enumerate(chars)}

    @classmethod
    def from_train(cls, text: str):
        chars = sorted(set(FR).union(normalize(text)))
        if len(chars) > 1024:
            raise ValueError("Vocabulaire trop grand pour ce profil CPU.")
        return cls(chars)

    def encode(self, text: str) -> torch.Tensor:
        text = normalize(text)
        unknown = set(text).difference(self.index)
        if unknown:
            raise ValueError(f"Caractères hors vocabulaire : {sorted(unknown)[:12]!r}")
        return torch.tensor([self.index[c] for c in text], dtype=torch.long)

    def decode(self, ids: torch.Tensor) -> str:
        return "".join(self.chars[i] for i in ids.tolist())


@dataclass
class Corpus:
    tokenizer: Tokenizer
    train: torch.Tensor
    validation: torch.Tensor
    hashes: dict[str, str]

    @classmethod
    def open(cls, train_path: Path, val_path: Path, context: int):
        train, val = read_text(train_path), read_text(val_path)
        if min(len(train.strip()), len(val.strip())) <= context:
            raise ValueError(f"Chaque corpus doit dépasser {context} caractères utiles.")
        if train.strip() in val or val.strip() in train:
            raise ValueError("Un corpus est inclus dans l’autre.")
        # Contrôle des paragraphes repris à l'identique, sans altérer la mise en page.
        def passages(text):
            return {p.strip() for p in text.splitlines() if len(p.strip()) >= context}

        if passages(train) & passages(val):
            raise ValueError("Passage partagé entre apprentissage et validation.")
        tokenizer = Tokenizer.from_train(train)
        hashes = {k: sha256(v.encode("utf-8")).hexdigest()
                  for k, v in (("train", train), ("validation", val))}
        return cls(tokenizer, tokenizer.encode(train), tokenizer.encode(val), hashes)


def windows(data: torch.Tensor, context: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Vues sans copie. La dernière fenêtre inclut le dernier caractère cible."""
    if data.ndim != 1 or context < 1 or len(data) <= context:
        raise ValueError("Séquence ou contexte invalide.")
    seq = data.unfold(0, context + 1, 1)
    return seq[:, :-1], seq[:, 1:]
