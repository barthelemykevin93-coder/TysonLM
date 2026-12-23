"""Extraction hors ligne. Chaque paire conserve son ouvrage et son numéro de paragraphe."""
from collections import Counter
import json,re,time
from corpus031 import BASE,CHARS,project
from conversation034 import parse,sha,DATA
from donnees import normalize
from modele035 import ROOT,OUT,write
from tokens03 import fit

def works():
    return json.loads((BASE/'manifeste.json').read_bytes())['works']

def key(s):
    return ''.join(t for t in s.casefold() if t.isalnum())

def extract(text):
    prev=None
    for i,line in enumerate(text.splitlines()):
        line=' '.join(normalize(line).split())
        if not line:
            continue
        if not line.startswith(('—','--','- ')):
            prev=None
            continue
        turn=line.lstrip('—- ').strip()
        if not 4<=len(turn)<=165 or not turn.isprintable() or not key(turn) or '�' in turn:
            prev=None
            continue
        if prev is None:
            prev=i,turn
        else:
            yield prev[0],prev[1],turn
            prev=None

def manual():
    return parse(DATA.read_text(encoding='utf8').splitlines()+(ROOT/'ajouts035.txt').read_text(encoding='utf8').splitlines())

def prepare():
    OUT.mkdir(exist_ok=True)
    examples=manual()
    questions={key(q) for docs in examples.values() for _,_,turns in docs for q,a in turns}
    all_pairs=[]
    training=[]
    for w in works():
        path=BASE/'prepares'/w['id']
        assert sha(path.with_suffix('.ids'))==w['ids_sha256']
        assert sha(path.with_suffix('.txt'))==w['clean_sha256']
        txt=path.with_suffix('.txt').read_text(encoding='utf8')
        split={'validation':'val'}.get(w['split'],w['split'])
        if split=='train':
            training.append(project(txt[:6000]))
        if split=='val':
            probe=project(txt[:10000])
        for i,q,a in extract(txt):
            all_pairs.append((split,w['id'],i,q,a))
    seen=set()
    pairs=[]
    for s,w,i,q,a in sorted(all_pairs,key=lambda x:['test','val','train'].index(x[0])):
        if key(q) in questions or key(q) in seen or key(a) in seen or key(a) in questions:
            continue
        seen.update((key(q),key(a)))
        pairs.append(dict(split=s,source=w,line=i+1,user=q,assistant=a))
    write('pairs.json',pairs)
    info=dict(counts=dict(Counter(p['split'] for p in pairs)),removed=len(all_pairs)-len(pairs),
              manual={s:len(r) for s,r in examples.items()},sources=dict(Counter(p['source'] for p in pairs)),
              tokens={},hashes=[sha(p) for p in (DATA,ROOT/'ajouts035.txt',OUT/'pairs.json',BASE/'manifeste.json')])
    for kind in ['char','bpe','unigram']:
        codec=fit(training,list(CHARS),kind,128)
        start=time.perf_counter()
        ids=codec.encode(probe)
        dt=time.perf_counter()-start
        assert codec.decode(ids)==probe
        info['tokens'][kind]=dict(vocab=len(codec.pieces),tokens=len(ids),seconds=dt,params=2969423+(len(codec.pieces)-143)*481)
    write('data.json',info)
    print(info)

if __name__=='__main__':
    prepare()
