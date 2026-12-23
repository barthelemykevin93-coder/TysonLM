"""Mesure de préparation. Aucun appel de mise à jour des poids."""
from time import perf_counter
import json
from statistics import median

import torch

from apprentissage03 import Run, origin, evaluate, OUT, resources, FLOOR
from corpus03 import build
from experience import dump_json
from tokens03 import fit, measure


def prepare(name="rapide"):
    resources(FLOOR)
    docs, stats = build()
    _, tok, _ = origin()
    results = dict(corpus=stats["summary"], tokenizers={}, probes={})
    for kind in ("char","bpe","unigram"):
        codec = fit(docs["train"], tok.chars, kind)
        results["tokenizers"][kind] = measure(codec, docs["validation"])
    for branch in ("A","B"):
        start = perf_counter()
        run = Run(branch, name, docs, stats)
        weights = [p.detach().clone() for p in run.model.parameters()]
        durations, counts = [], []
        for _ in range(5):
            run.monitor()
            t = perf_counter()
            tokens, chars, loss, grad = run.backward()
            durations.append(perf_counter()-t)
            counts.append((tokens, chars))
        if run.opt.state or any(not torch.equal(p,q) for p,q in zip(weights,run.model.parameters())):
            raise RuntimeError("Poids ou optimiseur modifiés")
        t = perf_counter()
        val = evaluate(run.model, run.val)
        evaluate(run.model, run.train_rows)
        eval_s = perf_counter()-t
        cfg = run.cfg
        results["probes"][branch] = dict(params=run.meta["parameters"], validation=val,
            backward_median_s=median(durations), eval_s=eval_s, probe_s=perf_counter()-start,
            projected_tokens=round(cfg["steps"]*sum(i for i,_ in counts)/len(counts)),
            projected_chars=round(cfg["steps"]*sum(i for _,i in counts)/len(counts)),
            max_steps=cfg["steps"], **run.monitor())
        del run
    dump_json(OUT/"corpus.json", stats)
    dump_json(OUT/f"preparation-{name}.json", results)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    prepare()
