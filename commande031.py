"""Interface locale des expériences contrôlées."""
import argparse
from time import perf_counter


def cli(argv):
    from reseau031 import BRANCHES, PROFILES, Trial, monitor, OUT
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="action",required=True)
    for action in ("train","benchmark","lecture","generate"):
        cmd = modes.add_parser(action)
        cmd.add_argument("--profile",choices=PROFILES,default="diagnostic")
        if action in ("train","generate"):
            cmd.add_argument("--branch",choices=BRANCHES,required=True)
        if action=="train":
            cmd.add_argument("--until",type=int)
            cmd.add_argument("--resume",action="store_true")
        if action=="generate":
            cmd.add_argument("--prompt",required=True)
            cmd.add_argument("--seed",type=int,default=42)
    args = p.parse_args(argv)
    name = args.profile
    if args.action=="lecture":
        from lecture031 import render
        render(name)
        return
    monitor()
    if args.action=="train":
        trial = Trial(args.branch,name)
        trial.train(args.resume,args.until)
        print(f"Durée interne, sauvegarde comprise : {perf_counter()-trial.start:.3f} s")
    elif args.action=="generate":
        from benchmark031 import continuation, candidate
        from reseau031 import read_manifest, config, torch
        torch.set_num_threads(config(name)["threads"])
        data,signature=read_manifest()
        m,c,*_ = candidate(args.branch,name,data["works"],signature)
        print(args.prompt+continuation(m,c,args.prompt,args.seed,0)[0])
    else:
        from benchmark031 import benchmark
        benchmark(name)
        from lecture031 import render
        render(name)
