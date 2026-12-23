"""Tests de coût sur indices synthétiques. Ne modifie aucun poids."""
import json
from statistics import median
from time import perf_counter

import torch

from reseau031 import Trial, BRANCHES, CHARS, measure, OUT, dump_json


def probe():
    results = {}
    for branch in BRANCHES:
        trial = Trial(branch,"diagnostic")
        saved = [p.detach().clone() for p in trial.model.parameters()]
        block = [torch.randint(len(CHARS),(129,)) for _ in range(2)]
        times = []
        for _ in range(6):
            trial.guard()
            start = perf_counter()
            n,loss,grad = trial.gradients(block)
            times.append(perf_counter()-start)
        start = perf_counter()
        measure(trial.model,block*32)
        elapsed = perf_counter()-start
        if trial.opt.state or any(not torch.equal(p,q) for p,q in zip(saved,trial.model.parameters())):
            raise RuntimeError("État modifié")
        results[branch]=dict(parameters=trial.meta["params"],median_backward_s=median(times),
                             synthetic_eval_s=elapsed,synthetic_grad=grad,**trial.guard())
        print(branch,results[branch],flush=True)
        del saved,trial
    dump_json(OUT/"sondes.json",results)


if __name__=="__main__":
    probe()
