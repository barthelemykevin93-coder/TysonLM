"""Comparaison v0.3.1 sur partitions figées, sans sélection sur le test."""
from collections import Counter
import json
import re
from time import perf_counter
import numpy as np
import torch

from apprentissage03 import load03, origin, scores, summed_loss
from benchmark03 import distribution
from corpus031 import BASE, CHARS, ROOT, WORD, OUT, sha
from experience import dump_json
from reseau031 import monitor, read_manifest, read_checkpoint, BRANCHES, config
from tokens03 import Codec


class Frequency:
    """Lissage hiérarchique. Lignes comptées par fichier sans bigramme inter-œuvre."""
    def __init__(self, works):
        start = perf_counter()
        v = len(CHARS)
        self.v = v
        self.count = np.zeros(v**3,dtype=np.int32)
        uni = np.ones(v)
        bi = np.zeros(v**2)
        for rec in works:
            if rec["split"]!="train":
                continue
            monitor()
            data = np.fromfile(BASE/"prepares"/(rec["id"]+".ids"),dtype=np.uint8)
            data = np.r_[CHARS.index("\n"),data,CHARS.index("\t")].astype(np.int32)
            for i in range(1,len(data),65536):
                j = min(i+65536,len(data))
                uni += np.bincount(data[i:j],minlength=v)
                bi += np.bincount(data[i-1:j-1]*v+data[i:j],minlength=v*v)
                k = max(i,2)
                np.add.at(self.count,(data[k-2:j-2]*v+data[k-1:j-1])*v+data[k:j],1)
        self.tri = self.count.reshape(v,v,v)
        self.norm = self.tri.sum(2)+10
        b = bi.reshape(v,v)+10*uni/uni.sum()
        self.bi = b/b.sum(1,keepdims=True)
        self.seconds = perf_counter()-start

    def score(self, data, order):
        ids = np.frombuffer(data,dtype=np.uint8)
        probs = self.bi[ids[:-1],ids[1:]]
        if order==3:
            a,b,c = ids[:-2],ids[1:-1],ids[2:]
            probs[1:] = (self.tri[a,b,c]+10*probs[1:])/self.norm[a,b]
        return -np.log(probs).sum().item()

    def logits(self,ids,order):
        b = ids[-1]
        p = self.bi[b]
        if order==3 and len(ids)>1:
            a = ids[-2]
            p = (self.tri[a,b]+10*p)/self.norm[a,b]
        return torch.from_numpy(np.log(p))


def read_lexicon(works):
    words = set()
    for doc in works:
        if doc["split"]=="train":
            with (BASE/"prepares"/(doc["id"]+".txt")).open(encoding="utf-8") as f:
                for line in f:
                    words.update(WORD.findall(line.casefold()))
    return words


def indicators(text,lexicon):
    words = WORD.findall(text.casefold())
    grams = [text[i:i+4] for i in range(len(text)-3)]
    ends = list(re.finditer(r"[.?!…]+",text))
    return dict(words=len(words),known=sum(w in lexicon for w in words),
                unique=len(set(words)),ngrams=len(grams),repeated=len(grams)-len(set(grams)),
                terminals=len(ends),punctuation=sum(c in ".,;:!?…«»—" for c in text),
                boundaries=len(re.findall(r"[.?!…]\s+[A-ZÉÀÇÈÔ]",text)),
                dialogue_marks=len(re.findall(r"(?:^|\n)\s*(?:—|--|«)",text)))


@torch.inference_mode()
def continuation(model,codec,prompt,seed,order):
    start = perf_counter()
    rng = torch.Generator().manual_seed(seed)
    ids = codec.encode(prompt).tolist()
    generated = []
    end = False
    while sum(len(codec.pieces[i]) for i in generated)<80:
        if len(generated)%16==0:
            monitor()
        if order:
            logits = model.logits(ids,order)
        else:
            logits = model(torch.tensor([ids[-model.context:]]))[0,-1]
        token = torch.multinomial(distribution(logits,.85,32,.95),1,generator=rng).item()
        if token==codec.eos:
            end=True
            break
        ids.append(token)
        generated.append(token)
    text = codec.decode(torch.tensor(generated,dtype=torch.long))[:80]
    return text,perf_counter()-start,end


@torch.inference_mode()
def test_score(model,codec,order,works):
    """Blocs de 64 caractères pour toutes les branches, amorce identique."""
    loss = 0.
    n = chars = 0
    for doc in works:
        if doc["split"]!="test":
            continue
        data = (BASE/"prepares"/(doc["id"]+".ids")).read_bytes()
        chars += len(data)
        for pos in range(0,len(data),1024):
            monitor()
            rows = []
            for i in range(pos,min(pos+1024,len(data)),64):
                prefix = data[i-1] if i else CHARS.index("\n")
                segment = data[i:i+64]
                if order:
                    loss += model.score(bytes([prefix])+segment,order)
                    n += len(segment)
                else:
                    if codec.kind=="char":
                        ids = [prefix,*segment]
                    else:
                        ids = [codec.index[CHARS[prefix]],*codec.encode("".join(CHARS[x] for x in segment)).tolist()]
                    n += len(ids)-1
                    rows.append((torch.tensor(ids),0))
            if rows:
                loss += summed_loss(model,rows).item()
    return scores(loss,n,chars)


def candidate(label,name,works,signature):
    char = Codec(dict(kind="char",pieces=CHARS))
    if label in ("bigramme","trigramme"):
        m = Frequency(works)
        return m,char,2 if label=="bigramme" else 3,None,m.seconds,[]
    if label=="v0.2":
        m,_,state = origin()
        return m,char,0,ROOT/"runs/essai-001/tysonlm.pt",state["history"][-1]["elapsed_s"],[]
    if label.startswith("v0.3 "):
        path = ROOT/"runs/v03/rapide"/label[-1]/"step-00050.pt"
        m,c,state = load03(path)
        return m,c,0,path,state["track"]["seconds"],[]
    path = OUT/name/label/"best.pt"
    m,state = read_checkpoint(path)
    last = json.loads((path.parent/"metrics.json").read_bytes())
    if last["meta"]!=state["meta"] or state["meta"]["corpus"]!=signature or state["meta"]["branch"]!=label:
        raise ValueError("Expérience incompatible.")
    t = last["track"]
    if t["step"]<config(name)["steps"] and not t["stopped"]:
        raise ValueError("Entraînement incomplet.")
    if state["track"]["step"]!=t["best_step"]:
        raise ValueError("Mauvais instantané.")
    return m,char,0,path,t["seconds"],t["history"]


def benchmark(name):
    torch.set_num_threads(config(name)["threads"])
    directory = OUT/name
    monitor()
    corpus,signature = read_manifest()
    works = corpus["works"]
    lexicon = read_lexicon(works)
    prompts = json.loads((BASE/"amorces.json").read_bytes())
    protocol = dict(corpus=signature,profile=name,seed=[42,87],temperature=.85,k=32,p=.95,length=80,
                    prompts=prompts,torch=str(torch.__version__))
    for label in [*BRANCHES,"bigramme","trigramme","v0.2","v0.3 A","v0.3 B"]:
        path = directory/(label+".eval.json")
        if path.exists():
            if json.loads(path.read_bytes())["protocol"]!=protocol:
                raise ValueError("Mesures précédentes incompatibles.")
            continue
        monitor()
        m,c,order,point,elapsed,history = candidate(label,name,works,signature)
        if not order:
            m.eval()
        score = test_score(m,c,order,works)
        samples = []
        for example in prompts:
            for seed in protocol["seed"]:
                text,seconds,stop = continuation(m,c,example["prompt"],seed,order)
                samples.append(dict(example,seed=seed,text=text,seconds=seconds,eos=stop,
                                    **indicators(text,lexicon)))
        sums = Counter()
        for row in samples:
            sums.update({k:v for k,v in row.items() if isinstance(v,(int,float))})
        summary = dict(known=sums["known"]/max(1,sums["words"]),repeat=sums["repeated"]/max(1,sums["ngrams"]),
                       diversity=sums["unique"]/max(1,sums["words"]),sentences=sums["terminals"],
                       boundaries=sums["boundaries"],dialogue=sums["dialogue_marks"],
                       punctuation=sums["punctuation"],characters_s=sum(len(x["text"]) for x in samples)/sums["seconds"],
                       distinct=len({r["text"] for r in samples}),**monitor())
        dump_json(path,dict(model=label,protocol=protocol,score=score,summary=summary,history=history,
                            train_s=elapsed,params=None if order else sum(p.numel() for p in m.parameters()),
                            checkpoint=str(point.relative_to(ROOT)) if point else "Comptages locaux",
                            sha256=sha(point.read_bytes()) if point else signature,samples=samples))
        print(label,score,summary,flush=True)
        del m
