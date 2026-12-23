"""Fichiers atomiques, garde-fous et décompte commun à toutes les expériences 037."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import torch

from modele035 import ROOT, resources

OUT = ROOT / 'runs' / 'v037'
DATA = ROOT / 'reveil' / 'donnees'
LIMIT = 5000
SEED = 3701


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_bytes())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf8', newline='\n') as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=1)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def guard():
    if shutil.disk_usage(ROOT).free < 2 * 2**30:
        raise OSError('Moins de 2 Gio libres, entraînement suspendu.')
    return resources()


class Budget:
    """Réserver AVANT chaque mise à jour. Pas de remboursement après une panne."""
    def __init__(self, path=OUT):
        self.path = Path(path)
        self.file = self.path / 'budget.json'
        self.active = False

    @contextmanager
    def exclusive(self):
        import msvcrt
        self.path.mkdir(exist_ok=True, parents=True)
        with (self.path/'optimisation.lock').open('a+b') as handle:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            if not self.file.exists() and any(self.path.rglob('*.pt')):
                raise RuntimeError('Compteur absent en présence de checkpoints.')
            self.runs = read_json(self.file) if self.file.exists() else {}
            if not all(type(n) is int and n >= 0 for n in self.runs.values()):
                raise ValueError('Compteur invalide.')
            self.active = True
            try:
                yield self
            finally:
                self.active = False

    @property
    def used(self):
        return sum(self.runs.values())

    def update(self, run, optimizer):
        if not self.active or self.used >= LIMIT:
            raise RuntimeError('Entraînement verrouillé ou plafond de 5 000 atteint.')
        self.runs[run] = self.runs.get(run, 0) + 1
        write_json(self.file, self.runs)
        optimizer.step()
        return self.used


def backwards(model, cost):
    if not torch.isfinite(cost):
        raise ArithmeticError('Perte non finie.')
    cost.backward()
    return float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True))
