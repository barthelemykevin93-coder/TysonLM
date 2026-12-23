"""Exécution CPU, mesures et points de reprise de TysonLM."""
from dataclasses import asdict
import json
import math
from pathlib import Path
import re
import platform
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch

from configuration import Config, MAX_STEPS, VERSION, resources
from donnees import Corpus, Tokenizer, windows
from mesures import evaluate, objective, references, sample
from modele import TysonLM


def atomic_write(path: Path, writer) -> None:
    """Ne remplacer la dernière sauvegarde qu'après fermeture du fichier temporaire."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as f:
        tmp = Path(f.name)
    try:
        writer(tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def dump_json(path: Path, payload: dict) -> None:
    content = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    atomic_write(path, lambda p: p.write_text(content + "\n", encoding="utf-8"))


def load_model(path: Path) -> tuple[TysonLM, Tokenizer, dict]:
    """Accepte aussi les poids v0.1 pour la génération locale."""
    if path.stat().st_size > 256 * 2**20:
        raise ValueError("Checkpoint trop volumineux pour ce profil CPU.")
    state = torch.load(path, map_location="cpu", weights_only=True)
    tokenizer = Tokenizer(state["chars"])
    if "version" in state:
        if state["version"] != VERSION:
            raise ValueError("Version de checkpoint inconnue.")
        architecture = Config(**state["config"]).architecture()
    else:
        architecture = dict(context=state["context"])
    model = TysonLM(len(tokenizer.chars), **architecture)
    model.load_state_dict(state["weights"], strict=True)
    model.eval()
    return model, tokenizer, state


class Experiment:
    def __init__(self, cfg: Config, corpus: Corpus):
        self.started = perf_counter()
        self.cfg = cfg
        self.corpus = corpus
        self.min_available = resources(cfg.min_free_mib)["available_mib"]
        torch.set_num_threads(cfg.threads)
        torch.manual_seed(cfg.seed)
        torch.use_deterministic_algorithms(True)
        self.rng = torch.Generator().manual_seed(cfg.seed)
        self.model = TysonLM(len(corpus.tokenizer.chars), **cfg.architecture())
        self.x, self.y = windows(corpus.train, cfg.context)
        self.step = 0
        self.elapsed_before = 0.
        self.compute_s = 0.
        self.history = []
        self.meta = dict(
            version=VERSION, config=asdict(cfg), context=cfg.context,
            chars=corpus.tokenizer.chars, hashes=corpus.hashes,
            python=platform.python_version(), torch=str(torch.__version__),
            parameters=sum(p.numel() for p in self.model.parameters()),
            train_chars=len(corpus.train), validation_chars=len(corpus.validation),
            references=references(corpus),
        )

    def batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        idx = torch.randint(len(self.x), (self.cfg.batch,), generator=self.rng)
        return self.x[idx], self.y[idx]

    def monitor(self) -> dict:
        info = resources(self.cfg.min_free_mib)
        self.min_available = min(self.min_available, info["available_mib"])
        return dict(info, min_available_mib=self.min_available)

    def report(self, last_batch: dict | None = None) -> dict:
        train = evaluate(self.model, self.corpus.train, self.cfg.batch)
        val = evaluate(self.model, self.corpus.validation, self.cfg.batch)
        examples = [sample(self.model, self.corpus.tokenizer, p, 60, self.cfg.seed)
                    for p in ("La ", "— Tu ", "Dans la ")]
        row = dict(step=self.step, train_nll=train, validation_nll=val,
                   validation_bpc=val/math.log(2), gap=val-train, samples=examples,
                   elapsed_s=self.elapsed_before + perf_counter() - self.started,
                   compute_s=self.compute_s, **self.monitor())
        if last_batch:
            row.update(last_batch)
        print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)
        self.history.append(row)
        return row

    def summary(self) -> dict:
        return dict(self.meta, history=self.history)

    def optimizer(self):
        return torch.optim.AdamW(self.model.parameters(), lr=self.cfg.lr)

    def save(self, path: Path, optimizer: torch.optim.Optimizer) -> None:
        payload = dict(self.summary(), weights=self.model.state_dict(),
                       optimizer=optimizer.state_dict(), step=self.step,
                       batch_rng=self.rng.get_state(), torch_rng=torch.get_rng_state())
        archive = path.with_suffix(f".step-{self.step:03d}.pt")
        if archive.exists():
            raise FileExistsError(f"Instantané déjà présent : {archive}")
        atomic_write(path, lambda p: torch.save(payload, p))
        dump_json(path.with_suffix(".metrics.json"), self.summary())
        atomic_write(archive, lambda p: torch.save(payload, p))

    def restore(self, path: Path, optimizer: torch.optim.Optimizer) -> None:
        state = torch.load(path, map_location="cpu", weights_only=True)
        for key in ("version", "config", "hashes", "chars", "torch", "python"):
            if state.get(key) != self.meta[key]:
                raise ValueError(f"Reprise incompatible : {key}.")
        last = state["history"][-1]
        if state["step"] != last["step"]:
            raise ValueError("Historique incohérent.")
        self.model.load_state_dict(state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        self.step = state["step"]
        self.history = state["history"]
        self.elapsed_before = last["elapsed_s"]
        self.compute_s = last["compute_s"]
        self.min_available = min(self.min_available, last["min_available_mib"])
        self.rng.set_state(state["batch_rng"])
        torch.set_rng_state(state["torch_rng"])

    def train(self, path: Path, steps: int, resume: bool = False) -> None:
        """steps est une cible absolue, y compris en reprise."""
        if path.suffix.lower() != ".pt" or not 1 <= steps <= MAX_STEPS:
            raise ValueError("Sortie .pt et objectif de 1 à 100 étapes requis.")
        if re.search(r"\.step-\d+\.pt$", path.name, re.IGNORECASE):
            raise ValueError("Instantané en lecture seule. Reprendre depuis le checkpoint courant.")
        if not resume and (path.exists() or path.with_suffix(".metrics.json").exists()):
            raise FileExistsError("Sortie existante. Utiliser --resume ou un autre --output.")
        if resume and path.stat().st_size > 256 * 2**20:
            raise ValueError("Point de reprise trop grand pour ce profil.")
        opt = self.optimizer()
        if resume:
            self.restore(path, opt)
            if steps <= self.step:
                raise ValueError("Objectif déjà atteint. Augmenter --steps dans la limite de 100.")
        else:
            self.report()
            self.save(path, opt)

        self.model.train()
        while self.step < steps:
            self.monitor()
            start = perf_counter()
            x, y = self.batch()
            opt.zero_grad(set_to_none=True)
            loss = objective(self.model, x, y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Perte non finie, mise à jour annulée.")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.cfg.clip, error_if_nonfinite=True)
            opt.step()
            self.step += 1
            self.compute_s += perf_counter() - start
            if self.step % self.cfg.interval == 0 or self.step == steps:
                self.report(dict(batch_nll=loss.item(), grad_norm=norm.item()))
                self.save(path, opt)
                print(f"Étape {self.step} sauvegardée dans {path}.", flush=True)
