"""TysonLM 0.3.1. Flux d'identifiants, mêmes tirages pour les trois réseaux."""
import json
import math
import platform
import random
from time import perf_counter, process_time

import psutil
import torch

from apprentissage03 import load03, rate, summed_loss, scores
from benchmark03 import generate
from corpus031 import ROOT, BASE, CHARS, OUT, sha
from experience import atomic_write, dump_json
from modele import TysonLM
from tokens03 import Codec

VERSION = "0.3.1"
PARENT = ROOT/"runs/v03/rapide/A/step-00050.pt"
PARENT_HASH = "78bb09822c7731cff424ce55b12d202a6354dc87cbc34baa14891078b05494cc"
RAM = 2_000_000_000
PROFILES = {"diagnostic":50, "initial":500, "renforce":2000, "approfondi":10000}
BRANCHES = ("A+","A0","C")


def monitor():
    free = psutil.virtual_memory().available
    usage = psutil.Process().memory_info()
    if free < RAM:
        raise MemoryError(f"Pause, seulement {free/1e9:.3f} Go disponibles.")
    return dict(available_mb=free//10**6, rss_mib=round(usage.rss/2**20,1),
                peak_mib=round(getattr(usage,"peak_wset",usage.rss)/2**20,1))


def config(name):
    cfg = json.loads((BASE/"profils.json").read_bytes())[name]
    for k,maxval in dict(steps=PROFILES[name],interval=500,threads=4,accum=4,patience=20,seed=2**31).items():
        if type(cfg[k]) is not int or not (0 if k in ("seed","patience") else 1)<=cfg[k]<=maxval:
            raise ValueError(f"Paramètre invalide : {k}")
    if not (0<cfg["lr"]<=.01 and 0<=cfg["dropout"]<.5 and 0<=cfg["weight_decay"]<=.2):
        raise ValueError("Régularisation ou taux invalide.")
    return cfg


def architecture(branch, dropout=0.):
    if branch not in BRANCHES:
        raise ValueError("Branche inconnue.")
    dim,layers = (128,3) if branch=="C" else (64,2)
    return dict(dim=dim,context=dim,layers=layers,heads=4,dropout=dropout)


def create(branch,cfg):
    torch.manual_seed(cfg["seed"])
    arch = architecture(branch,cfg["dropout"])
    model = TysonLM(len(CHARS),**arch)
    if branch=="A+":
        if sha(PARENT.read_bytes())!=PARENT_HASH:
            raise ValueError("Empreinte de la branche A incorrecte.")
        old,codec,state = load03(PARENT)
        best = min(state["track"]["history"],key=lambda r:r["validation"]["bits_character"])
        if best["step"]!=50 or codec.pieces!=CHARS:
            raise ValueError("Vocabulaire ou parent incompatible.")
        model.load_state_dict(old.state_dict())
    torch.manual_seed(cfg["seed"])
    return model


def read_manifest():
    data = (BASE/"manifeste.json").read_bytes()
    result = json.loads(data)
    for work in result["works"]:
        path = BASE/"prepares"/(work["id"]+".ids")
        if sha(path.read_bytes())!=work["ids_sha256"]:
            raise ValueError(f"Données modifiées : {path}")
    return result,sha(data)


class Stream:
    def __init__(self, works):
        self.works = [d for d in works if d["split"]=="train"]
        self.recent = [d for d in self.works if d["year"]>=2000]
        self.weights = [d["model_chars"] for d in self.works]
        self.bytes = sum(self.weights)
        self.eos = CHARS.index("\t")

    def get(self,rng,index):
        # Un bloc contemporain sur seize, le reste proportionnel à la longueur.
        work = (rng.choice(self.recent) if self.recent and index%16==0 else
                rng.choices(self.works,weights=self.weights)[0])
        n = work["model_chars"]
        start = rng.randrange(0,n,128)
        with (BASE/"prepares"/(work["id"]+".ids")).open("rb") as f:
            f.seek(max(0,start-1))
            ids = ([] if start else [CHARS.index("\n")]) + list(f.read(129 if start else 128))
        if start+128>=n:
            if len(ids)<129:
                ids.append(self.eos)
            else:
                ids = ids[1:]+[self.eos]
        return torch.tensor(ids),work["id"]


def split_batch(batch,width):
    return [(x[i:i+width+1],0) for x in batch for i in range(0,len(x)-1,width)]


@torch.inference_mode()
def measure(model,seqs):
    model.eval()
    total = 0.
    count = 0
    for j in range(0,len(seqs),8):
        monitor()
        rows = split_batch(seqs[j:j+8],model.context)
        total += summed_loss(model,rows).item()
        count += sum(len(x)-1 for x,_ in rows)
    return scores(total,count,count)


def sample_validation(works):
    seqs = []
    for doc in works:
        if doc["split"]=="validation":
            with (BASE/"prepares"/(doc["id"]+".ids")).open("rb") as f:
                for i in range(64):
                    f.seek(i*(doc["model_chars"]-129)//63)
                    seqs.append(torch.tensor(list(f.read(129))))
    return seqs


def read_checkpoint(path):
    state = torch.load(path,weights_only=True,map_location="cpu")
    meta = state["meta"]
    if meta["version"]!=VERSION or meta["chars"]!=CHARS:
        raise ValueError("Format non compatible.")
    model = TysonLM(len(CHARS),**meta["architecture"])
    model.load_state_dict(state["weights"])
    model.eval()
    return model,state


class Trial:
    def __init__(self,branch,name):
        self.start,self.cpu = perf_counter(),process_time()
        self.previous = self.prior_cpu = 0.
        self.low = monitor()["available_mb"]
        cfg = self.cfg = config(name)
        torch.set_num_threads(cfg["threads"])
        torch.use_deterministic_algorithms(True)
        self.model = create(branch,cfg)
        corpus,signature = read_manifest()
        self.stream = Stream(corpus["works"])
        self.val = sample_validation(corpus["works"])
        self.meta = dict(version=VERSION,branch=branch,profile=name,config=cfg,
                         architecture=architecture(branch,cfg["dropout"]),chars=CHARS,
                         corpus=signature,parent=PARENT_HASH if branch=="A+" else None,
                         params=sum(p.numel() for p in self.model.parameters()),
                         torch=str(torch.__version__),python=platform.python_version())
        self.directory = OUT/name/branch
        self.rng = random.Random(cfg["seed"])
        self.opt = torch.optim.AdamW(self.model.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
        self.track = dict(step=0,tokens=0,chars=0,compute=0.,recent=0,draws=0,seconds=0.,cpu_s=0.,
                          best=None,best_step=0,stale=0,history=[],stopped=False,trace="")
        self.guard()

    def guard(self):
        info = monitor()
        self.low = min(self.low,info["available_mb"])
        return info

    def gradients(self,batches):
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        n = sum(len(x)-1 for x in batches)
        loss = 0.
        for j in range(0,len(batches),2):
            rows = split_batch(batches[j:j+2],self.model.context)
            part = summed_loss(self.model,rows)/n
            if not torch.isfinite(part):
                raise FloatingPointError("Perte non finie.")
            part.backward()
            loss += part.item()
        grad = torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.,error_if_nonfinite=True)
        return n,loss,grad.item()

    def update(self):
        self.guard()
        t = self.track
        start = perf_counter()
        draws = [self.stream.get(self.rng,t["draws"]+j) for j in range(2*self.cfg["accum"])]
        batch = [x for x,_ in draws]
        n,loss,grad = self.gradients(batch)
        lr = rate(self.cfg,t["step"]+1)
        for group in self.opt.param_groups:
            group["lr"]=lr
        self.opt.step()
        t["compute"]+=perf_counter()-start
        t["step"]+=1
        t["draws"]+=len(draws)
        t["tokens"]+=n
        t["chars"]+=n-sum(int(x[-1]==self.stream.eos) for x in batch)
        t["recent"]+=sum(len(x)-1 for x,key in draws if key.startswith("local"))
        t["trace"]=sha(t["trace"].encode()+b"".join(bytes(x.tolist()) for x in batch))
        return dict(batch_loss=loss,lr=lr,grad_norm=grad)

    def save(self,best=False):
        state = dict(meta=self.meta,track=self.track,weights=self.model.state_dict(),
                     optimizer=self.opt.state_dict(),rng=self.rng.getstate(),torch_rng=torch.get_rng_state())
        for file in (["best.pt","last.pt"] if best else ["last.pt"]):
            atomic_write(self.directory/file,lambda p:torch.save(state,p))
        dump_json(self.directory/"metrics.json",dict(meta=self.meta,track=self.track))

    def restore(self):
        _,state = read_checkpoint(self.directory/"last.pt")
        if state["meta"]!=self.meta:
            raise ValueError("Reprise incompatible.")
        self.model.load_state_dict(state["weights"])
        self.opt.load_state_dict(state["optimizer"])
        self.rng.setstate(state["rng"])
        torch.set_rng_state(state["torch_rng"])
        t = self.track = state["track"]
        self.previous,self.prior_cpu = t["seconds"],t["cpu_s"]
        self.low = min(self.low,t["history"][-1]["min_available_mb"])

    def report(self,last):
        t = self.track
        val = measure(self.model,self.val)
        # Échantillon d’apprentissage fixe indépendant du générateur des lots.
        rng = random.Random(938)
        train = measure(self.model,[self.stream.get(rng,i)[0] for i in range(64)])
        example = generate(self.model,Codec(dict(kind="char",pieces=CHARS)),"Un matin, ",length=60)
        info = self.guard()
        t["seconds"]=self.previous+perf_counter()-self.start
        t["cpu_s"]=self.prior_cpu+process_time()-self.cpu
        improved = t["best"] is None or val["bits_character"]<t["best"]
        if improved:
            t.update(best=val["bits_character"],best_step=t["step"],stale=0)
        else:
            t["stale"]+=1
        if self.cfg["patience"] and t["stale"]>=self.cfg["patience"]:
            t["stopped"]=True
        row = dict(step=t["step"],validation=val,train=train,sample=example["continuation"],
                   tokens=t["tokens"],chars=t["chars"],equivalent_passes=t["chars"]/self.stream.bytes,
                   seconds=t["seconds"],cpu_s=t["cpu_s"],min_available_mb=self.low,
                   tokens_s=t["tokens"]/t["compute"] if t["compute"] else 0.,**info,**last)
        t["history"].append(row)
        self.save(improved)
        print(json.dumps(row,ensure_ascii=False),flush=True)

    def train(self,resume=False,until=None):
        target = self.cfg["steps"] if until is None else until
        if not 1<=target<=self.cfg["steps"] or (target!=self.cfg["steps"] and target%self.cfg["interval"]):
            raise ValueError("Cible hors profil ou hors intervalle.")
        if resume:
            self.restore()
        else:
            self.directory.mkdir(parents=True,exist_ok=False)
            self.report({})
        t = self.track
        if t["step"]>=target or t["stopped"]:
            raise ValueError("Objectif atteint ou arrêt anticipé.")
        while t["step"]<target and not t["stopped"]:
            last = self.update()
            if t["step"]%self.cfg["interval"]==0 or t["step"]==target:
                self.report(last)
