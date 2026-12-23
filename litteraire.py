"""Interface locale des expériences TysonLM v0.3."""
import argparse
import json
from uuid import uuid4

import torch

from apprentissage03 import Run, OUT, profile, resources, FLOOR
from benchmark03 import benchmark, generate, select
from corpus03 import build
from experience import dump_json
from preparation03 import prepare


def cli(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action",required=True)
    for action in ("prepare","train","generate","benchmark"):
        cmd = modes.add_parser(action)
        cmd.add_argument("--profile",choices=["rapide","standard","approfondi"],default="rapide")
        if action == "train":
            cmd.add_argument("--branch", choices=["A","B"],required=True)
            cmd.add_argument("--resume",action="store_true")
            cmd.add_argument("--until",type=int)
        if action == "generate":
            cmd.add_argument("--branch", choices=["v02","A","B","bigram"],default="v02")
            cmd.add_argument("--prompt",required=True)
            cmd.add_argument("--length",type=int,default=80)
            cmd.add_argument("--seed",type=int,default=42)
            cmd.add_argument("--temperature",type=float,default=.85)
            cmd.add_argument("--top-k",type=int,default=32)
            cmd.add_argument("--top-p",type=float,default=.95)
    args = parser.parse_args(argv)
    name = args.profile
    resources(FLOOR)
    torch.set_num_threads(profile(name)["threads"])
    if args.action == "prepare":
        prepare(name)
    elif args.action == "benchmark":
        benchmark(name)
    else:
        docs,stats = build()
        if args.action == "train":
            Run(args.branch,name,docs,stats).train(args.resume,args.until)
        else:
            model,codec,meta = select(args.branch,name,docs,stats)
            result = generate(model,codec,args.prompt,args.seed,args.temperature,
                              args.top_k,args.top_p,args.length)
            path = OUT/"generations"/f"{args.branch}-{uuid4().hex}.json"
            dump_json(path,dict(meta=meta,result=result))
            print(result["prompt"]+result["continuation"])
            print(path)
