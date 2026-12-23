"""Transformer D, extension de l'architecture native. Aucune reprise de C."""
from pathlib import Path
import math, json, statistics, time
import psutil, torch
from torch import nn
from modele import TysonLM
from corpus031 import CHARS

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'runs/v035'
ARCH=dict(dim=240,heads=5,layers=4,context=512,dropout=0.)
SEED=3501

def write(name,obj):
    tmp=OUT/(name+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
    tmp.replace(OUT/name)

def resources():
    proc=psutil.Process().memory_info()
    free=psutil.virtual_memory().available
    if free<1_250_000_000 or proc.rss>2_500_000_000:
        raise MemoryError('Pause RAM')
    return dict(free_mb=free//1000000,rss=round(proc.rss/2**20,1),peak=round(proc.peak_wset/2**20,1))

class TysonD(TysonLM):
    def __init__(self,vocab=len(CHARS),**arch):
        super().__init__(vocab,**(ARCH|arch))
        for layer in self.modules():
            if isinstance(layer,(nn.Linear,nn.Embedding)):
                nn.init.normal_(layer.weight,std=.02)
                if getattr(layer,'bias',None) is not None:
                    nn.init.zeros_(layer.bias)
        for block in self.blocks:
            nn.init.normal_(block.attn.in_proj_weight,std=.02)
            for proj in (block.attn.out_proj,block.ff[2]):
                nn.init.normal_(proj.weight,std=.02/math.sqrt(2*len(self.blocks)))

def count(m):
    return sum(p.numel() for p in m.parameters())

def profile():
    resources()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    m=TysonD(context=1024)
    def trial(b,t):
        x=torch.randint(len(CHARS),(b,t+1))
        m.zero_grad(set_to_none=True)
        a=time.perf_counter()
        loss=nn.functional.cross_entropy(m(x[:,:-1]).transpose(1,2),x[:,1:])
        mid=time.perf_counter()
        loss.backward()
        end=time.perf_counter()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        return end-a,mid-a
    results=[]
    for n in (2,4,6,8,1,4,2):
        torch.set_num_threads(n)
        trial(4,128)
        times=[trial(4,128)[0] for _ in range(4)]
        results.append([n,statistics.median(times)])
        print(results[-1],flush=True)
    n=min(set(i for i,t in results),key=lambda k:statistics.mean(t for i,t in results if i==k))
    torch.set_num_threads(n)
    shapes=[]
    for b,t in [(2,128),(4,128),(8,128),(2,256),(1,512),(1,1024)]:
        trial(b,t)
        secs,fwd=map(statistics.median,zip(*(trial(b,t) for _ in range(3))))
        shapes.append(dict(batch=b,length=t,seconds=secs,forward=fwd,tps=b*t/secs,**resources()))
    obj=dict(threads=n,trials=results,shapes=shapes,params=count(TysonD()),future=count(TysonD(dim=288,layers=5,heads=6)))
    print(obj,flush=True)
    OUT.mkdir(exist_ok=True)
    write('profile.json',obj)

if __name__=='__main__':
    profile()
