"""Même interface d'identifiants pour caractères, BPE et Unigram expérimental."""
from collections import Counter
import json
import math
import re
from time import perf_counter
import tracemalloc

import torch

from configuration import ROOT
from donnees import Tokenizer, normalize

REFERENCE = ROOT / "runs/essai-001/tysonlm.pt"
EXTRA = "ñÑßáÁíÍóÓúÚãÃõÕøØåÅšŠžŽ"
RARE = "Œdipe, Maÿlis, Muñoz, Łódź, 東京 🌙…"


def parts(text):
    return re.findall(r"\w+|[^\w]", text)


def bpe(words, limit):
    corpus = {w: list(w) for w in words}
    merges = []
    for _ in range(limit):
        counts = Counter()
        for word, seq in corpus.items():
            for pair in zip(seq, seq[1:]):
                counts[pair] += words[word]
        if not counts or max(counts.values()) < 3:
            break
        pair = min(counts, key=lambda x: (-counts[x], x))
        merges.append(list(pair))
        for word, seq in corpus.items():
            corpus[word] = merge(seq, pair)
    return merges


def merge(seq, pair):
    out = []
    i = 0
    while i < len(seq):
        if i+1 < len(seq) and (seq[i], seq[i+1]) == pair:
            out.append("".join(pair))
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


def unigram(words, alphabet, limit):
    """Petit lexique candidat fixe, quatre itérations EM en probabilités."""
    counts = Counter()
    for word, freq in words.items():
        for i in range(len(word)):
            for j in range(i+2, min(len(word), i+6)+1):
                counts[word[i:j]] += freq
    pieces = list(alphabet) + [p for p, _ in counts.most_common(limit)]
    probs = dict.fromkeys(pieces, 1 / len(pieces))
    for _ in range(4):
        expected = dict.fromkeys(pieces, .05)
        for word, freq in words.items():
            n = len(word)
            if n > 64:
                continue
            edges = [(i, j, word[i:j]) for i in range(n) for j in range(i+1, min(n,i+6)+1)
                     if word[i:j] in probs]
            f, b = [1.] + [0.]*n, [0.]*n + [1.]
            for i, j, p in edges:
                f[j] += f[i]*probs[p]
            for i, j, p in reversed(edges):
                b[i] += probs[p]*b[j]
                expected[p] += freq*f[i]*probs[p]*b[j]/f[n]
        total = sum(expected.values())
        probs = {p: v/total for p, v in expected.items()}
    return {p: -math.log(v) for p, v in probs.items()}


def fit(texts, chars, kind, limit=160):
    if kind == "char":
        return Codec(dict(kind=kind, pieces=chars))
    words = Counter(p for t in texts for p in parts(t))
    base = chars + sorted((set("".join(texts)) | set(EXTRA)) - set(chars))
    if len(base) > 512:
        raise ValueError("Trop de symboles pour le profil CPU.")
    if kind == "bpe":
        pairs = bpe(words, limit)
        return Codec(dict(kind=kind, pieces=base+["".join(p) for p in pairs], pairs=pairs))
    if kind == "unigram":
        costs = unigram(words, base, limit)
        return Codec(dict(kind=kind, pieces=list(costs), costs=costs))
    raise ValueError(kind)


class Codec:
    def __init__(self, spec):
        self.spec = spec
        self.kind = spec["kind"]
        self.pieces = spec["pieces"]
        self.index = {p:i for i,p in enumerate(self.pieces)}
        if len(self.index) != len(self.pieces):
            raise ValueError("Identifiants ambigus.")
        self.eos = self.index["\t"]
        self.legacy = Tokenizer(self.pieces) if self.kind == "char" else None
        self.rank = {tuple(p):i for i,p in enumerate(spec.get("pairs", []))}

    def split(self, word):
        if self.kind == "bpe":
            seq = list(word)
            while len(seq) > 1:
                pairs = zip(seq, seq[1:])
                pair = min((p for p in pairs if p in self.rank), key=self.rank.get, default=None)
                if pair is None:
                    break
                seq = merge(seq, pair)
            return seq
        costs = self.spec["costs"]
        best = [0.]
        prev = []
        for j in range(1,len(word)+1):
            score, i = min((best[i]+costs[word[i:j]],i) for i in range(max(0,j-6),j)
                           if word[i:j] in costs)
            best.append(score)
            prev.append(i)
        out = []
        j = len(word)
        while j:
            i = prev[j-1]
            out.append(word[i:j])
            j = i
        return out[::-1]

    def encode(self, text):
        if self.legacy:
            return self.legacy.encode(text)
        text = normalize(text)
        missing = set(text).difference(self.index)
        if missing:
            raise ValueError(f"Caractères hors vocabulaire : {sorted(missing)[:10]}")
        return torch.tensor([self.index[p] for w in parts(text) for p in self.split(w)], dtype=torch.long)

    def decode(self, ids):
        indices = ids.tolist()
        if any(type(i) is not int or not 0 <= i < len(self.pieces) for i in indices):
            raise ValueError("Indice invalide.")
        return "".join(self.pieces[i] for i in indices)


def measure(codec, docs):
    def timing(func):
        start = perf_counter()
        for _ in range(10):
            func()
        return round((perf_counter()-start)*100, 4)

    def encode():
        return [codec.encode(t) for t in docs]

    ids = encode()
    def decode():
        return [codec.decode(i) for i in ids]

    if docs != decode():
        raise ValueError("Aller-retour incorrect.")
    tracemalloc.start()
    decode()
    encode()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    tokens = sum(map(len, ids))
    return dict(vocab=len(codec.pieces), tokens=tokens, tokens_per_document=tokens/len(docs),
                characters_per_token=sum(map(len,docs))/tokens, coverage=1.,
                rare_missing=sorted(set(RARE).difference(codec.index)),
                encode_ms=timing(encode), decode_ms=timing(decode),
                peak_python_bytes=peak, ids_bytes=8*tokens,
                spec_bytes=len(json.dumps(codec.spec, ensure_ascii=False).encode()))
