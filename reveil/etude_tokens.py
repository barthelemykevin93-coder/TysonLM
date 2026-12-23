"""Comparaison structurelle indépendante, sur les mêmes caractères de validation."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import heapq
from time import perf_counter
from tokens03 import Codec, parts, merge, unigram, RARE
from corpus031 import CHARS, BASE, project
from donnees035 import works
from .commun import OUT, read_json, write_json, sha, guard
from .mesures import prompt


def train_bpe(counts, n):
    # Même règle et bris d'égalité que tokens03.bpe. Mise à jour locale des comptes.
    seq = {w:list(w) for w in counts if len(w)>1}
    where=defaultdict(set)
    freq=Counter()
    def change(w,sign):
        pairs=list(zip(seq[w],seq[w][1:]))
        for p in pairs:
            freq[p]+=sign*counts[w]
            if sign>0:
                where[p].add(w)
            else:
                where[p].discard(w)
        return set(pairs)
    for w in seq:
        change(w,1)
    heap=[(-f,p) for p,f in freq.items()]
    heapq.heapify(heap)
    result=[]
    while heap and len(result)<n:
        neg,p=heapq.heappop(heap)
        if freq[p]!=-neg:
            continue
        if -neg<3:
            break
        result.append(list(p))
        changed=set()
        for w in list(where[p]):
            changed.update(change(w,-1))
            seq[w]=merge(seq[w],p)
            changed.update(change(w,1))
        for t in changed:
            if freq[t]>2:
                heapq.heappush(heap,(-freq[t],t))
    return result


def measure(c,docs):
    times=[]
    for i in range(4):
        start=perf_counter()
        ids=[c.encode(t) for t in docs]
        end=perf_counter()
        if [c.decode(x) for x in ids]!=docs:
            raise ValueError('Perte de texte')
        times.append(((end-start)*1000,(perf_counter()-end)*1000))
    return dict(tokens=sum(map(len,ids)),characters=sum(map(len,docs)),maximum=max(map(len,ids)),
                encoding_ms=median(t[0] for t in times),decoding_ms=median(t[1] for t in times))


def main():
    train=[r['prefix']+project(r['a']) for r in read_json(OUT/'train.json')]
    val=[prompt(r['q'])+project(r['a']) for r in read_json(OUT/'validation.json')]
    lit=[]
    for w in works():
        if w['split']=='test':
            continue
        p=BASE/'prepares'/(w['id']+'.txt')
        if sha(p)!=w['clean_sha256']:
            raise ValueError('Manifeste incohérent')
        s=project(p.read_text(encoding='utf8')[:30000])
        if w['split']=='train':
            train.append(s)
        else:
            lit.append(s[:12000])
    frequencies=Counter(p for t in train for p in parts(t))
    pairs=train_bpe(frequencies,4096-len(CHARS))
    data=dict(train_chars=sum(map(len,train)),train_sha=sha(OUT/'train.json'),rows=[])
    for kind in ['char','bpe','unigram']:
        for size in ([len(CHARS)] if kind=='char' else [512,1024,2048,4096]):
            guard()
            n=size-len(CHARS)
            spec=dict(kind=kind,pieces=CHARS)
            if kind=='bpe':
                spec.update(pairs=pairs[:n],pieces=CHARS+[''.join(p) for p in pairs[:n]])
            if kind=='unigram':
                costs=unigram(frequencies,CHARS,n)
                spec.update(costs=costs,pieces=list(costs))
            c=Codec(spec)
            unknown=project(RARE)
            assert c.decode(c.encode(unknown))==unknown
            voc=len(c.pieces)
            r=dict(kind=kind,goal=size,vocab=voc,chat=measure(c,val),literature=measure(c,lit),
                   unknown_tokens=len(c.encode(unknown)),unknown_raw=len(RARE),untied=voc*481,tied=voc*241,
                   params=2969423+(voc-len(CHARS))*481)
            print(r,flush=True)
            data['rows'].append(r)
            write_json(OUT/'segmentation'/(kind+str(size)+'.json'),spec)
            write_json(OUT/'tokens.json',data)


if __name__=='__main__':
    main()
