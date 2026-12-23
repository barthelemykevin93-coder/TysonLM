"""Prédiction et score conditionnel par lots, sans partage de contexte entre lignes."""
import re
from collections import Counter
import torch
from torch.nn import functional as F
from conversation034 import batch
from corpus031 import project
from chat033 import prompt_for, DEFAULTS


def prompt(q, model='D36'):
    fields = q.split('|')
    if not len(fields)%2 or not all(fields):
        raise ValueError('Dialogue incomplet')
    prev = [dict(message=m, answer=project(a), status='ok') for m,a in zip(fields[::2], fields[1::2])]
    return prompt_for(fields[-1], prev, dict(DEFAULTS, model=model))[0]


def example(codec, prefix, answer):
    a = project(answer)
    if not a or not prefix or '\t' in a+prefix or len(prefix+a)>512:
        raise ValueError('Séquence trop longue ou invalide')
    seq = codec.encode(prefix+a+'\t')
    return seq[:-1],seq[1:],len(prefix)-1


def words(s):
    return re.findall(r"[^\W_]+",s.lower())


def agreement(actual, expected):
    a,b = map(lambda t:Counter(words(t)), (actual,expected))
    return sum((a&b).values()) / max(1,a.total(),b.total())


@torch.inference_mode()
def nll(model, rows, size=12):
    values=[]
    for i in range(0,len(rows),size):
        x,y=batch(rows[i:i+size],'B')
        costs = F.cross_entropy(model(x).transpose(1,2),y,reduction='none')
        values.extend(zip(costs.sum(1).tolist(), (y!=-100).sum(1).tolist()))
    return values


@torch.inference_mode()
def greedy(model, codec, prompts, limit=48, size=12):
    """Padding uniquement à droite. Lire le dernier token utile de chaque ligne."""
    results = []
    for i in range(0,len(prompts),size):
        src = [codec.encode(p).tolist() for p in prompts[i:i+size]]
        ids = [[] for _ in src]
        active = list(range(len(src)))
        for _ in range(limit):
            if not active:
                break
            rows = [(src[j]+ids[j])[-model.context:] for j in active]
            lengths = [len(r) for r in rows]
            x = torch.tensor([r+[0]*(max(lengths)-len(r)) for r in rows])
            logits = model(x)[torch.arange(len(x)),torch.tensor(lengths)-1]
            if not torch.isfinite(logits).all():
                raise ArithmeticError('Scores non finis')
            nxt = []
            for j,t in zip(active,logits.argmax(-1).tolist()):
                if t!=codec.eos:
                    ids[j].append(t)
                    nxt.append(j)
            active = nxt
        results.extend((codec.decode(torch.tensor(seq,dtype=torch.long)), 'limite' if j in active else 'fin')
                       for j,seq in enumerate(ids))
    return results
