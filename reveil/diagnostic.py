"""Reproduction des appels réels de l'interface et mesure CPU sans pas d'optimisation."""
import itertools
from statistics import median, mean
from time import perf_counter
import torch
from torch.nn import functional as F
from chat033 import Engine, DEFAULTS, MODELS, prompt_for, distribution
from entrainement035 import sequences
from donnees036 import Corpus
from conversation034 import batch
from corpus031 import CHARS
from .commun import OUT, guard, write_json, backwards

QUESTIONS = ["Bonjour TysonLM", "Bonjour TysonLM.", "Comment tu vas ?",
             "Salut Tyson, comment tu vas ?", "Où dort le chat ?", "J'ai cassé mon vélo."]


@torch.inference_mode()
def trace(e, q, seed, k=32):
    opts = dict(DEFAULTS, model=e.name, seed=seed, k=k)
    prompt, cut, n = prompt_for(q, [], opts)
    pieces = []
    stop = e.infer(prompt, opts, pieces.append)
    answer = ''.join(pieces)
    ids = e.codec.encode(prompt + answer)
    scores = e.model(ids[None])[0, len(prompt)-1:]
    raw = scores.softmax(-1)
    filt = torch.stack([distribution(z, opts['temperature'], k, opts['p']) for z in scores])
    rng = torch.Generator().manual_seed(seed)
    actual = [torch.multinomial(p, 1, generator=rng).item() for p in filt[:opts['length']]]
    replay = e.codec.decode(torch.tensor(actual))
    if replay != answer + ('\t' if stop == 'fin' else ''):
        raise ArithmeticError('Rejeu différent du flux neuronal')
    return dict(prompt=prompt, question=q, options=opts, cut=cut, included=n, text=answer,
                stop=stop, eos_raw=raw[:, e.codec.eos].tolist(), eos=filt[:, e.codec.eos].tolist(),
                newline=raw[:, CHARS.index('\n')].tolist(), first_raw=raw[:5].tolist(),
                first_filtered=filt[:5].tolist())


def inference():
    e = Engine()
    reports = {}
    for name in ('C','A+','C34','D','D36L','D36'):
        guard()
        e.load(name)
        reports[name] = dict(config=MODELS[name])
        if name.startswith('D'):
            rows = [trace(e, q, s, k) for s,k in ((42,32),(103,32),(709,32),(42,1)) for q in QUESTIONS]
            pairs = list(itertools.combinations(rows[:len(QUESTIONS)], 2))
            stats = dict(same_initial=mean(a['text'][:1]==b['text'][:1] for a,b in pairs),
                         same_three=mean(a['text'][:3]==b['text'][:3] for a,b in pairs),
                         tv=mean(sum(abs(x-y) for x,y in zip(a['first_raw'][0],b['first_raw'][0]))/2
                                 for a,b in pairs))
            reports[name].update(rows=rows, stats=stats)
            print(name, stats, flush=True)
            print([(r['text'],r['stop'], round(r['eos_raw'][0],6), round(r['eos_raw'][-1],3))
                   for r in rows[:len(QUESTIONS)]], flush=True)
    write_json(OUT/'diagnostic.json', dict(chars=CHARS, models=reports))
    return e


def cpu(e):
    data = Corpus()
    rows = [next(sequences(e.codec, [(q, 'Une toute petite réponse.')])) for q in QUESTIONS]
    x,y = batch(rows*2,'B')
    m = e.model.train().requires_grad_(True)
    result = []
    for threads in (2,4,6,8,8,6,4,2):
        guard()
        torch.set_num_threads(threads)
        times = []
        for j in range(5):
            m.zero_grad(set_to_none=True)
            start = perf_counter()
            loss = F.cross_entropy(m(x).transpose(1,2), y)
            norm = backwards(m, loss)
            times.append(perf_counter()-start)
        result.append(dict(threads=threads, seconds=times[1:], norm=norm, loss=loss.item(), **guard()))
    scores = {n:median(t for r in result if r['threads']==n for t in r['seconds']) for n in (2,4,6,8)}
    print(scores, flush=True)
    write_json(OUT/'cpu.json', dict(shape=list(x.size()), trials=result, median=scores,
                                    threads=min(scores,key=scores.get), historical=data.stats))


if __name__ == '__main__':
    cpu(inference())
