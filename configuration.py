"""Profil local prudent pour le Latitude 5410."""
from dataclasses import dataclass, fields
import json
import math
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent
VERSION = "0.2"
MAX_STEPS = 100


@dataclass(frozen=True)
class Config:
    context: int
    dim: int
    heads: int
    layers: int
    batch: int
    threads: int
    seed: int
    lr: float
    clip: float
    interval: int
    min_free_mib: int

    @classmethod
    def read(cls, path: Path = ROOT / "profil_cpu.json"):
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict) or set(data) != {f.name for f in fields(cls)}:
            raise ValueError("Clés manquantes ou inattendues dans le profil.")
        return cls(**data)

    def __post_init__(self):
        limits = dict(context=256, dim=256, heads=8, layers=6, batch=16,
                      threads=4, interval=MAX_STEPS, min_free_mib=65536, seed=2**32-1)
        for key, maximum in limits.items():
            value = getattr(self, key)
            minimum = 0 if key == "seed" else 1
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError(f"Paramètre hors limites : {key}.")
        if self.dim % self.heads or self.batch * self.context > 1024:
            raise ValueError("Dimension non divisible par les têtes ou lot trop grand.")
        if self.min_free_mib < 1024:
            raise ValueError("La marge mémoire minimale est de 1024 Mio.")
        for value in (self.lr, self.clip):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError("Taux ou norme de gradient invalide.")

    def architecture(self) -> dict:
        return dict(context=self.context, dim=self.dim, heads=self.heads, layers=self.layers)


def resources(min_free_mib: int) -> dict:
    ram = psutil.virtual_memory()
    mem = psutil.Process().memory_info()
    available = ram.available // 2**20
    if available < min_free_mib:
        raise MemoryError(f"Seulement {available} Mio disponibles, seuil de {min_free_mib} Mio.")
    # peak_wset est le maximum de mémoire résidente observé par Windows.
    result = dict(available_mib=available, rss_mib=round(mem.rss / 2**20, 1))
    if hasattr(mem, "peak_wset"):
        result["peak_mib"] = round(mem.peak_wset / 2**20, 1)
    return result
