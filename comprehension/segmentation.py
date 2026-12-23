"""Réestimation train seul. Les variantes BPE et Unigram gardent le repli caractère."""
from collections import Counter
import tracemalloc
import psutil
from tokens03 import Codec,parts,unigram,RARE
from corpus031 import CHARS,project
from reveil.etude_tokens import train_bpe,measure
from reveil.commun import read_json,write_json,sha
from .diagnostic import OUT
import torch

def main():
    torch.set_num_threads(2)
    train=[r['prefix']+r['a'] for r in read_json(OUT/'train.json')]
    val=[r['prefix']+r['a'] for r in read_json(OUT/'val.json')]
    counts=Counter(p for t in train for p in parts(t))
    pairs=train_bpe(counts,2048-len(CHARS))
    results=[]
    for typ in ['char','bpe','unigram','hybride']:
        for goal in ([len(CHARS)] if typ=='char' else [512,1024,2048]):
            n=goal-len(CHARS)
            spec=dict(kind=typ,pieces=CHARS)
            if typ=='bpe':
                spec.update(pairs=pairs[:n],pieces=CHARS+[''.join(p) for p in pairs[:n]])
            if typ=='unigram':
                costs=unigram(counts,CHARS,n)
                spec.update(costs=costs,pieces=list(costs))
            if typ=='hybride':
                # Fragments fréquents entiers de 2 à 6 caractères ou repli en caractères.
                costs={ch:1. for ch in CHARS}
                popular=[p for p,f in counts.most_common() if 2<=len(p)<=6][:n]
                costs.update({w:.8 for w in popular})
                spec.update(costs=costs,pieces=list(costs))
            c=Codec(spec)
            t=measure(c,val)
            tracemalloc.start()
            for s in val:assert s==c.decode(c.encode(s))
            _,peak=tracemalloc.get_traced_memory()
            tracemalloc.stop()
            x=project(RARE)
            assert c.decode(c.encode(x))==x
            voc=len(c.pieces)
            r=dict(kind=typ,goal=goal,vocab=voc,**t,average=t['tokens']/len(val),peak_python=peak,
                   rss=psutil.Process().memory_info().rss,rare=len(c.encode(x)),untied=voc*481,tied=voc*241)
            print(typ,goal,r['tokens'],round(t['encoding_ms'],1),flush=True)
            results.append(r)
            write_json(OUT/'tokens.json',dict(train=sha(OUT/'train.json'),rows=results))
if __name__=='__main__':main()
