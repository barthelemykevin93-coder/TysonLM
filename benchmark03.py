"""Décodage et comparaison sur un même texte. Aucun apprentissage neuronal."""
from collections import Counter
import json
import math
import re
from time import perf_counter

import torch

from apprentissage03 import (FLOOR, OUT, ROOT, REFERENCE, blocks, evaluate,
                             load03, origin, profile, resources, scores)
from corpus03 import build, digest
from donnees import normalize
from experience import dump_json
from tokens03 import Codec


class Bigram:
    context = 1

    def __init__(self, docs, codec):
        self.codec = codec
        n = len(codec.pieces)
        freq = torch.ones(n, dtype=torch.float64)
        counts = torch.zeros(n,n,dtype=torch.float64)
        for text in docs:
            ids = codec.encode("\n"+text+"\t")
            freq += torch.bincount(ids[1:], minlength=n)
            counts += torch.bincount(ids[:-1]*n+ids[1:], minlength=n*n).view(n,n)
        counts += 10 * freq/freq.sum()
        self.logp = (counts/counts.sum(1,keepdim=True)).log()

    def score(self, docs):
        total = 0.
        for text in docs:
            ids = self.codec.encode("\n"+text)
            total -= self.logp[ids[:-1],ids[1:]].sum().item()
        size = sum(map(len, docs))
        return scores(total, size, size)


def distribution(logits, temperature, k, p):
    if not math.isfinite(temperature) or temperature <= 0 or not 0 < p <= 1:
        raise ValueError("Température positive et top-p dans ]0,1] requis.")
    if type(k) is not int or not 0 <= k <= len(logits):
        raise ValueError("Top-k hors limites.")
    values, order = (logits / temperature).sort(descending=True)
    if not torch.isfinite(values).all():
        raise FloatingPointError("Scores non finis.")
    if k:
        values[k:] = -torch.inf
    probs = values.softmax(0)
    if p < 1:
        probs[(probs.cumsum(0)-probs) >= p] = 0
    return torch.zeros_like(probs).scatter_(0, order, probs/probs.sum())


@torch.inference_mode()
def generate(model, codec, prompt, seed=42, temperature=.85, k=32, p=.95, length=80):
    if type(length) is not int or not 1 <= length <= 1024 or not 0 <= seed < 2**63:
        raise ValueError("Longueur ou graine incorrecte.")
    prompt = normalize(prompt)
    if not prompt or "\t" in prompt or len(prompt) > 4096:
        raise ValueError("Amorce vide, trop longue ou contenant le marqueur de fin.")
    rng = torch.Generator().manual_seed(seed)
    t = perf_counter()
    ids = codec.encode(prompt).tolist()
    generated = []
    end = "limite"
    chars = 0
    if not isinstance(model, Bigram):
        model.eval()
        if model.head.out_features != len(codec.pieces):
            raise ValueError("Vocabulaire incompatible.")
    state=None
    if hasattr(model, "dialogue"):
        from reveil.parole import prepare_decode,last_logits
        state=prepare_decode(model,prompt)
    while chars < length:
        if isinstance(model, Bigram):
            logits = model.logp[ids[-1]]
        elif state is not None:
            logits = last_logits(model,ids,state,len(generated))
        else:
            logits = model(torch.tensor([ids[-model.context:]]))[0,-1]
        probs = distribution(logits, temperature, k, p)
        index = torch.multinomial(probs, 1, generator=rng).item()
        if index == codec.eos:
            end = "fin"
            break
        if not 0 <= index < len(codec.pieces):
            raise IndexError("Identifiant de génération invalide.")
        ids.append(index)
        generated.append(index)
        chars += len(codec.pieces[index])
    text = codec.decode(torch.tensor(generated,dtype=torch.long))[:length]
    dt = perf_counter()-t
    grams = Counter(text[i:i+4] for i in range(len(text)-3))
    return dict(prompt=prompt, continuation=text, stop=end, seed=seed, temperature=temperature,
                top_k=k, top_p=p, max_chars=length, seconds=dt, generated_tokens=len(generated),
                repeated_4grams=1-len(grams)/sum(grams.values()) if grams else None,
                words=len(re.findall(r"\w+",text)), **resources(FLOOR))


def select(which, name, docs, stats):
    if which in ("v02","bigram"):
        model, legacy, original = origin()
        codec = Codec(dict(kind="char",pieces=legacy.chars))
        if which == "bigram":
            return Bigram(docs["train"],codec), codec, dict(model=which, corpus=stats["signature"],
                smoothing=10, checkpoint=None)
        return model,codec,dict(model=which,step=100,checkpoint=str(REFERENCE.relative_to(ROOT)),
                                sha256=digest(REFERENCE.read_bytes()),config=original["config"])
    files = sorted((OUT/name/which).glob("step-*.pt"))
    if not files:
        raise FileNotFoundError(f"Branche {which} absente.")
    path = files[-1]
    model,codec,state = load03(path)
    meta,track = state["meta"],state["track"]
    if (meta["branch"]!=which or meta["corpus"]!=stats["signature"] or
            meta["config"]!=profile(name) or meta["profile"]!=name):
        raise ValueError("Checkpoint incompatible avec ce protocole.")
    return model,codec,dict(model=which,step=track["step"],checkpoint=str(path.relative_to(ROOT)),
                            sha256=digest(path.read_bytes()),config=meta["config"],stopped=track["stopped"])


def benchmark(name):
    docs,stats = build()
    cfg = profile(name)
    torch.set_num_threads(cfg["threads"])
    resources(FLOOR)
    prompts = json.loads((ROOT/"prompts03.json").read_text(encoding="utf-8"))
    results = dict(corpus=stats["signature"], profile=name, models={})
    for which in ("A","B","v02","bigram"):
        model,codec,meta = select(which,name,docs,stats)
        if which in ("A","B") and meta["step"] != cfg["steps"] and not meta["stopped"]:
            raise ValueError("Expérience incomplète.")
        test = docs["test"]
        metric = model.score(test) if which=="bigram" else evaluate(model, blocks(test,codec,64))
        samples = [generate(model,codec,prompt,seed=seed) for prompt in prompts for seed in (42,87)]
        grams = [s["repeated_4grams"] for s in samples if s["repeated_4grams"] is not None]
        summary = dict(bits_character=metric["bits_character"],
                       repeated_4grams=sum(grams)/len(grams) if grams else None,
                       seconds=sum(s["seconds"] for s in samples),
                       chars=sum(len(s["continuation"]) for s in samples),
                       distinct=len({s["continuation"] for s in samples}),
                       eos=sum(s["stop"]=="fin" for s in samples),
                       rss_max_mib=max(s["rss_mib"] for s in samples))
        print(which,summary,flush=True)
        results["models"][which] = dict(meta=meta,metric=metric,summary=summary,samples=samples)
    dump_json(OUT/name/"benchmark.json",results)
