"""Évaluation sans gradient et génération reproductible sur CPU."""
import math

import torch
import torch.nn.functional as F

from donnees import Corpus, Tokenizer
from modele import TysonLM


def objective(model: TysonLM, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    logits = model(x)
    return F.cross_entropy(logits.flatten(0, 1), y.flatten())


@torch.inference_mode()
def evaluate(model: TysonLM, data: torch.Tensor, batch: int) -> float:
    """Chaque cible est comptée une fois, y compris le dernier bloc incomplet."""
    if len(data) < 2:
        raise ValueError("Évaluation impossible sur moins de deux caractères.")
    previous = model.training
    model.eval()
    total = 0.0
    size = model.context
    stop = ((len(data) - 1) // size) * size
    try:
        for i in range(0, stop, batch * size):
            j = min(i + batch * size, stop)
            x = data[i:j].reshape(-1, size)
            y = data[i+1:j+1].reshape(-1, size)
            total += objective(model, x, y).item() * (j - i)
        if stop < len(data) - 1:
            x = data[None, stop:-1]
            y = data[None, stop+1:]
            total += objective(model, x, y).item() * x.numel()
    finally:
        model.train(previous)
    if not math.isfinite(total):
        raise FloatingPointError("Perte d’évaluation non finie.")
    return total / (len(data) - 1)


def references(corpus: Corpus) -> dict:
    n = len(corpus.tokenizer.chars)
    counts = torch.bincount(corpus.train, minlength=n).double() + 1
    log_probs = (counts / counts.sum()).log()
    return dict(uniform=math.log(n),
                unigram_validation=-log_probs[corpus.validation[1:]].mean().item())


@torch.inference_mode()
def sample(model: TysonLM, tokenizer: Tokenizer, prompt: str, length: int,
           seed: int = 42, temperature: float = 0.85) -> str:
    if not 0 <= length <= 2048 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Longueur (0–2048) ou température invalide.")
    ids = tokenizer.encode(prompt)[None, :]
    if not ids.numel():
        raise ValueError("L’amorce doit contenir au moins un caractère.")
    rng = torch.Generator().manual_seed(seed)
    previous = model.training
    model.eval()
    try:
        for _ in range(length):
            logits = model(ids[:, -model.context:])[:, -1] / temperature
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Logits non finis.")
            token = torch.multinomial(logits.softmax(-1), 1, generator=rng)
            ids = torch.cat([ids, token], 1)
    finally:
        model.train(previous)
    return tokenizer.decode(ids[0])
