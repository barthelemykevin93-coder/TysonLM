"""Continuation contrôlée depuis les deux meilleurs checkpoints du diagnostic."""
import argparse
import json
import shutil
import sys
import time

import psutil

START = time.perf_counter()
if __name__=="__main__" and psutil.virtual_memory().available < 2_250_000_000:
    sys.exit("Marge insuffisante avant import.")
import torch
from reseau031 import (Trial, ROOT, OUT, CHARS, measure, read_checkpoint, monitor,
                       Codec, generate, atomic_write, dump_json, sha)
from modele import TysonLM
from benchmark031 import test_score
from corpus031 import BASE

import reseau031
import benchmark031

def wait_for_ram():
    for _ in range(30):
        if psutil.virtual_memory().available>=reseau031.RAM:
            return monitor()
        time.sleep(2)
    return monitor()

reseau031.monitor=wait_for_ram
benchmark031.monitor=wait_for_ram

DEST = ROOT/"runs/v032"
PARENTS = {"A+":"85e570fedf7cecbf526622625d56ab6ba904692786393b329c9f3ff3b727c65e",
           "C":"13c09bab84bed715dce820cdaef2db30282eb4abfcc811251333a55b5b94e6ba"}
PROMPTS = ["Le soleil disparaissait derrière les immeubles de Paris.",
           "— Pourquoi es-tu revenu ? demanda-t-elle.",
           "Tyson ouvrit la porte de l'appartement et découvrit",
           "Gwen releva les yeux de son microscope.",
           "La jeune femme posa son livre avant de répondre :"]


def samples(model):
    codec = Codec(dict(kind="char",pieces=CHARS))
    return [generate(model,codec,p,seed=seed,temperature=.85,k=32,p=.95,length=80)
            for p in PROMPTS for seed in (42,87)]


def load(path):
    s = torch.load(path,weights_only=True,map_location="cpu")
    if s["meta"]["version"]!="0.3.2" or s["meta"]["chars"]!=CHARS:
        raise ValueError("Format 0.3.2 attendu.")
    m=TysonLM(len(CHARS),**s["meta"]["architecture"])
    m.load_state_dict(s["weights"])
    return m.eval(),s


class Continuation(Trial):
    def __init__(self,branch,threads=2):
        if branch not in PARENTS or threads not in (1,2):
            raise ValueError("Branche ou nombre de fils invalide.")
        super().__init__(branch,"diagnostic")
        path = self.directory/"best.pt"
        if sha(path.read_bytes())!=PARENTS[branch]:
            raise ValueError("Parent modifié.")
        _,parent = read_checkpoint(path)
        if self.meta!=parent["meta"] or parent["track"]["best_step"]!=parent["track"]["step"] or parent["track"]["step"]!=50:
            raise ValueError("Diagnostic incompatible.")
        self.model.load_state_dict(parent["weights"])
        if measure(self.model,self.val)!=parent["track"]["history"][-1]["validation"]:
            raise ValueError("Validation initiale non reproduite.")
        self.cfg.update(steps=500,interval=50,patience=4,threads=threads)
        torch.set_num_threads(threads)
        self.offset=200 if branch=="A+" else 50
        self.meta.update(version="0.3.2",profile="suite500",parent=PARENTS[branch],offset=self.offset)
        self.directory=DEST/branch
        self.apply_state(parent)
        self.track["draws"]=parent["track"]["draws"]
        self.track["batches"]=[]

    def apply_state(self,state):
        self.model.load_state_dict(state["weights"])
        self.opt.load_state_dict(state["optimizer"])
        self.rng.setstate(state["rng"])
        torch.set_rng_state(state["torch_rng"])

    def restore(self):
        point=self.directory/"last.pt"
        pause=self.directory/"pause.pt"
        if pause.exists() and pause.stat().st_mtime_ns>point.stat().st_mtime_ns:
            point=pause
        _,state=load(point)
        if self.meta!=state["meta"]:
            raise ValueError("Reprise incompatible.")
        self.apply_state(state)
        self.track=state["track"]
        if point==pause:
            committed=json.loads((self.directory/"metrics.json").read_bytes())["track"]
            for key in ("history","best","best_step","stale","stopped"):
                self.track[key]=committed[key]
        self.previous=self.track["seconds"]
        self.prior_cpu=self.track["cpu_s"]
        self.low=min(self.low,self.track["history"][-1]["min_available_mb"])

    def update(self):
        last=super().update()
        t=self.track
        t["batches"].append(dict(step=t["step"],global_step=self.offset+t["step"],
                                 tokens=t["tokens"],chars=t["chars"],**last))
        return last

    def run_limited(self,resume):
        limit=450 if self.meta["branch"]=="A+" else 500
        try:
            if resume:
                self.restore()
                if self.track["step"]>self.track["history"][-1]["step"] and self.track["step"]%50==0:
                    self.report({k:self.track["batches"][-1][k] for k in ("batch_loss","lr","grad_norm")})
            else:
                self.directory.mkdir(parents=True,exist_ok=True)
                if any(self.directory.iterdir()):
                    raise FileExistsError("Sortie existante. Utiliser --resume.")
                self.report({})
            while self.track["step"]<limit and not self.track["stopped"]:
                last=self.update()
                if self.track["step"]%50==0:
                    self.report(last)
        except MemoryError:
            if self.track["history"]:
                self.track["seconds"]=self.previous+time.perf_counter()-self.start
                self.track["cpu_s"]=self.prior_cpu+time.process_time()-self.cpu
                payload=dict(meta=self.meta,track=self.track,weights=self.model.state_dict(),
                             optimizer=self.opt.state_dict(),rng=self.rng.getstate(),torch_rng=torch.get_rng_state())
                atomic_write(self.directory/"pause.pt",lambda p:torch.save(payload,p))
                print("Pause à",self.track["step"])
            raise

    def save(self,best=False):
        t=self.track
        row=t["history"][-1]
        step=t["step"]
        row.update(global_step=step+self.offset,selected=t["best_step"])
        if step%100==0 or step==450 or t["stopped"] or best:
            row["generations"]=samples(self.model)
        self.guard()
        super().save(best)
        if step%100==0 or best:
            archive=self.directory/f"step-{step:03d}.pt"
            if not archive.exists():
                atomic_write(archive,lambda tmp:shutil.copyfile(self.directory/"last.pt",tmp))

    def verify(self):
        exported={}
        for name in ("best","last"):
            path=self.directory/(name+".pt")
            m,s=load(path)
            row=s["track"]["history"][-1]
            if s["meta"]!=self.meta or measure(m,self.val)!=row["validation"]:
                raise ValueError("Checkpoint non reproduit.")
            if name=="best" and row["step"]!=self.track["best_step"]:
                raise ValueError("Sélection incohérente.")
            moments=s["optimizer"]["state"]
            if len(moments)!=len(list(m.parameters())) or not all(
                    v["step"].item()==50+row["step"] and all(torch.isfinite(q).all() for q in v.values())
                    for v in moments.values()):
                raise ValueError("AdamW incorrect.")
            exported[name]=dict(step=row["step"],sha256=sha(path.read_bytes()))
        dump_json(self.directory/"verified.json",exported)
        print(exported)

    def evaluate_best(self):
        self.restore()
        self.verify()
        m,s=load(self.directory/"best.pt")
        works=json.loads((BASE/"manifeste.json").read_bytes())["works"]
        old=json.loads((OUT/"diagnostic"/(self.meta["branch"]+".eval.json")).read_bytes())
        if old["protocol"]["corpus"]!=self.meta["corpus"] or old["sha256"]!=self.meta["parent"]:
            raise ValueError("Historique incompatible.")
        metric=test_score(m,Codec(dict(kind="char",pieces=CHARS)),0,works)
        row=s["track"]["history"][-1]
        replay=samples(m)
        if [x["continuation"] for x in replay]!=[x["continuation"] for x in row["generations"]]:
            raise ValueError("Génération non reproduite.")
        result=dict(before=old["score"],after=metric,selected=row["step"],corpus=self.meta["corpus"])
        dump_json(self.directory/"test.json",result)
        print(result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["train","evaluate"])
    p.add_argument("branch",choices=PARENTS)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    try:
        job=Continuation(args.branch,args.threads)
        if args.action=="train":
            job.run_limited(args.resume)
            elapsed=time.perf_counter()-START
            with (job.directory/"wall.log").open("a",encoding="ascii") as f:
                print(elapsed,file=f)
            print("Wall",elapsed)
            job.verify()
        else:
            job.evaluate_best()
    except (MemoryError,KeyboardInterrupt) as exc:
        sys.exit(f"Pause. Reprendre depuis le dernier checkpoint complet. {exc}")
