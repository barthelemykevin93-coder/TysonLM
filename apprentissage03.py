"""Branche A initialisée par v0.2, branche B aléatoire. Aucun effet à l'import."""
import json
import math
import platform
from time import perf_counter

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from configuration import ROOT, resources
from corpus03 import chunks, digest
from experience import atomic_write, dump_json, load_model
from modele import TysonLM
from tokens03 import Codec, REFERENCE, fit

VERSION = "0.3"
ORIGIN = "8aaf652ae36a11b6600502b3f2fef3543cc5b37ed32b7afb8c6fe16d60ee55a1"
OUT = ROOT / "runs/v03"
FLOOR = 1024


def profile(name):
    cfg = json.loads((ROOT/"profils03.json").read_text(encoding="utf-8-sig"))[name]
    limits = dict(steps=2000, interval=500, batch=8, accum=4, threads=4,
                  dim=128, layers=4, heads=8, context=128, seed=2**31, patience=20)
    for k, upper in limits.items():
        low = 0 if k in ("seed", "patience") else 1
        if type(cfg[k]) != int or not low <= cfg[k] <= upper:
            raise ValueError(f"Profil incorrect : {k}")
    if not 0 < cfg["lr"] <= .01 or not 0 <= cfg["dropout"] < .5:
        raise ValueError("Taux ou dropout invalide.")
    if cfg["dim"] % cfg["heads"] or cfg["context"] < 8:
        raise ValueError("Dimensions incompatibles.")
    return cfg


def architecture(cfg):
    return {k:cfg[k] for k in ("context", "dim", "heads", "layers", "dropout")}


def origin():
    if digest(REFERENCE.read_bytes()) != ORIGIN:
        raise ValueError("Checkpoint v0.2 différent de la référence.")
    return load_model(REFERENCE)


def init_model(branch, cfg, train):
    if branch not in ("A", "B"):
        raise ValueError("Branche attendue A ou B.")
    old, tok, _ = origin()
    codec = fit(train, tok.chars, "char" if branch == "A" else "bpe")
    torch.manual_seed(cfg["seed"])
    model = TysonLM(len(codec.pieces), **architecture(cfg))
    if branch == "A":
        if (cfg["context"],cfg["dim"],cfg["layers"],cfg["heads"]) != (64,64,2,4):
            raise ValueError("La branche A conserve la géométrie v0.2.")
        model.load_state_dict(old.state_dict(), strict=True)
    return model, codec


def blocks(docs, codec, width, training=False):
    rows = []
    for doc in docs:
        for first, target in chunks(doc, width, training):
            x = torch.cat((codec.encode(first), codec.encode(target)))
            rows.append((x, len(target)))
    return rows


def batch(rows):
    x = pad_sequence([r[:-1] for r,_ in rows], batch_first=True)
    y = pad_sequence([r[1:] for r,_ in rows], batch_first=True, padding_value=-100)
    return x, y


def summed_loss(model, rows):
    x, y = batch(rows)
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten(), reduction="sum", ignore_index=-100)


def scores(total, tokens, chars):
    if not math.isfinite(total) or tokens <= 0 or chars <= 0:
        raise ValueError("Score invalide.")
    return dict(nll_token=total/tokens, perplexity_token=math.exp(total/tokens),
                bits_character=total/(chars*math.log(2)), characters=chars, tokens=tokens)


@torch.inference_mode()
def evaluate(model, rows):
    previous = model.training
    model.eval()
    try:
        loss = sum(summed_loss(model, rows[i:i+4]).item() for i in range(0,len(rows),4))
        return scores(loss, sum(len(r)-1 for r,_ in rows), sum(n for _,n in rows))
    finally:
        model.train(previous)


def rate(cfg, step):
    warm = max(1, cfg["steps"]//10)
    fraction = max(0,step-warm)/max(1,cfg["steps"]-warm)
    return cfg["lr"] * min(1.,step/warm) * (.6+.4*math.cos(math.pi*fraction))


def load03(path):
    if path.stat().st_size > 128*2**20:
        raise ValueError("Fichier trop volumineux.")
    state = torch.load(path, map_location="cpu", weights_only=True)
    meta = state["meta"]
    codec = Codec(meta["tokenizer"])
    if meta["version"] != VERSION or codec.kind != {"A":"char","B":"bpe"}[meta["branch"]]:
        raise ValueError("Branche et tokenizer incompatibles.")
    model = TysonLM(len(codec.pieces), **architecture(meta["config"]))
    model.load_state_dict(state["weights"])
    model.eval()
    return model, codec, state


class Run:
    def __init__(self, branch, name, docs, stats):
        self.start = perf_counter()
        self.cfg = cfg = profile(name)
        torch.set_num_threads(cfg["threads"])
        torch.use_deterministic_algorithms(True)
        self.monitor()
        self.model, self.codec = init_model(branch, cfg, docs["train"])
        self.train_rows = blocks(docs["train"], self.codec, cfg["context"], True)
        self.val = blocks(docs["validation"], self.codec, cfg["context"])
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=cfg["lr"])
        self.rng = torch.Generator().manual_seed(cfg["seed"])
        self.directory = OUT/name/branch
        self.meta = dict(version=VERSION, branch=branch, profile=name, config=cfg,
                         origin=ORIGIN if branch == "A" else "random", corpus=stats["signature"],
                         tokenizer=self.codec.spec, python=platform.python_version(),
                         torch=str(torch.__version__), parameters=sum(p.numel() for p in self.model.parameters()))
        self.track = dict(step=0, tokens=0, characters=0, seconds=0., compute=0.,
                          best=None, stale=0, stopped=False, history=[])
        self.previous = 0.

    def monitor(self):
        info = resources(FLOOR)
        self.low = min(getattr(self,"low",float("inf")),info["available_mib"])
        return info

    def backward(self):
        cfg = self.cfg
        ids = torch.randint(len(self.train_rows), (cfg["batch"]*cfg["accum"],), generator=self.rng)
        rows = [self.train_rows[i] for i in ids.tolist()]
        tokens = sum(len(row)-1 for row,_ in rows)
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        loss = 0.
        for i in range(0,len(rows),cfg["batch"]):
            part = summed_loss(self.model, rows[i:i+cfg["batch"]])/tokens
            if not torch.isfinite(part):
                raise FloatingPointError("Perte non finie.")
            part.backward()
            loss += part.item()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1., error_if_nonfinite=True)
        return tokens, sum(n for _,n in rows), loss, norm.item()

    def save(self):
        state = dict(meta=self.meta, track=self.track, weights=self.model.state_dict(),
                     optimizer=self.opt.state_dict(), batch_rng=self.rng.get_state(),
                     torch_rng=torch.get_rng_state())
        point = self.directory / f"step-{self.track['step']:05}.pt"
        if point.exists():
            raise FileExistsError(point)
        atomic_write(point, lambda p: torch.save(state,p))
        dump_json(self.directory/"metrics.json", dict(meta=self.meta, track=self.track))

    def restore(self):
        points = sorted(self.directory.glob("step-*.pt"))
        if not points:
            raise FileNotFoundError("Aucun checkpoint à reprendre.")
        _, _, state = load03(points[-1])
        if self.meta != state["meta"]:
            raise ValueError("Profil, données, versions ou tokenizer modifiés.")
        self.model.load_state_dict(state["weights"])
        self.opt.load_state_dict(state["optimizer"])
        self.track = state["track"]
        self.previous = self.track["seconds"]
        self.rng.set_state(state["batch_rng"])
        torch.set_rng_state(state["torch_rng"])

    def report(self, last=None):
        t = self.track
        train = evaluate(self.model, self.train_rows)
        val = evaluate(self.model, self.val)
        if t["best"] is None or val["bits_character"] < t["best"]:
            t.update(best=val["bits_character"], stale=0)
        else:
            t["stale"] += 1
        if self.cfg["patience"] and t["stale"] >= self.cfg["patience"]:
            t["stopped"] = True
        t["seconds"] = self.previous + perf_counter()-self.start
        row = dict(step=t["step"], train_with_end=train, validation=val,
                   tokens=t["tokens"], characters_with_end=t["characters"], last=last,
                   compute_s=t["compute"], elapsed_s=t["seconds"],
                   tokens_s=t["tokens"]/t["compute"] if t["compute"] else 0,
                   **self.monitor(), min_available_mib=self.low)
        t["history"].append(row)
        print(json.dumps(row), flush=True)
        self.save()

    def train(self, resume=False, until=None):
        cfg = self.cfg
        end = cfg["steps"] if until is None else until
        if not 1 <= end <= cfg["steps"]:
            raise ValueError("Cible hors du profil.")
        if resume:
            self.restore()
        else:
            self.directory.mkdir(parents=True, exist_ok=False)
            self.report()
        t = self.track
        if t["stopped"] or end <= t["step"]:
            raise ValueError("Cible atteinte ou arrêt anticipé.")
        while t["step"] < end and not t["stopped"]:
            self.monitor()
            start = perf_counter()
            lr = rate(cfg, t["step"]+1)
            for group in self.opt.param_groups:
                group["lr"] = lr
            tokens, chars, loss, grad = self.backward()
            self.opt.step()
            t["compute"] += perf_counter()-start
            t["step"] += 1
            t["tokens"] += tokens
            t["characters"] += chars
            if t["step"] % cfg["interval"] == 0 or t["step"] == end:
                self.report(dict(loss=loss, gradient=grad, lr=lr))
