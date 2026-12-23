"""Construire les ensembles avant toute optimisation. Uniquement sources publiques ou rédigées."""
from collections import Counter
import re
import unicodedata
from reveil.commun import OUT as OLD,read_json,write_json,sha
from reveil.corpus import older,clean,ITEMS
from reveil.mesures import prompt
from reveil.parole import WORD,split
from corpus031 import project
from . import social,contextuel
from .diagnostic import MESSAGES,OUT

def identity(r):
    return clean(r.get('docs','')+' '+' '.join(x for pair in r['h'] for x in pair)+' '+r['q'])

def normalize(r):
    r=dict(r)
    fields=[r['q'],r['a']]+[x for pair in r['h'] for x in pair]
    if not all(len(pair)==2 for pair in r['h']) or any(
        not x.strip() or any(z in x for z in ('Moi :','TysonLM :','\ufffd','|','\n','\t','\0')) for x in fields):
        raise ValueError(r['family'])
    if re.search(r'(\b\w+\b\s+)\1\1',r['a'],re.I):
        raise ValueError('Répétition')
    q='|'.join([*fields[2:],r['q']])
    p=project(r.get('docs',''))+prompt(q)
    if p.count('\nTysonLM : ')!=len(r['h'])+1 or len(p)>512 or len(r['a'])>128:
        raise ValueError('Exemple tronqué')
    a=project(unicodedata.normalize('NFC',r['a'].strip()))
    return dict(r,prefix=p,a=a,turns=len(r['h'])+1,length=len(p),targets=len(a)+1,
        negation=bool(re.search(r'\b(non|jamais|pas|aucun|sans|ni)\b',q.lower())),
        correction=r['intent']=='CORRECTION',reference=bool(r['h'] or r.get('docs')),
        subject=r['family'].split('.')[-1],register='non annoté',level=None,
        difficulty=None,names=None,external=bool(r.get('docs')))

def historical(r):
    fields=r['q'].split('|')
    return dict(h=[list(x) for x in zip(fields[::2],fields[1::2])],q=fields[-1],
         docs=r['prefix'].split('Moi : ')[0],a=r['a'],family='037.'+r['family'],
         cat={'grammaire':'relation','littérature':'narration'}.get(r['kind'],r['kind']),
         intent='ANCIEN',split='train',source='v037/'+r['source'])

def build():
    old=older()
    before=read_json(OLD/'train.json')
    blocked=old['test']|old['val']|{clean(q) for row in ITEMS for q in row[:2]}|{clean(q) for q in MESSAGES}
    for path in ('tysonbench','validation'):
        blocked.update(clean(r['q']) for r in read_json(OLD/(path+'.json')))
    seen=set()
    past={identity(historical(r)) for r in before}|old['train']
    removed=Counter()
    groups={'train':[],'val':[]}
    rows=[dict(r,source=src) for src,m in [('social',social),('contextuel',contextuel)] for r in m.rows()]
    rows.extend(historical(r) for r in before)
    for r in sorted(rows,key=lambda x:x['split']!='val'):
        sig=identity(r)
        if sig in seen or sig in blocked or (r['split']=='val' and sig in past):
            removed[r['split']+'.collision']+=1
            continue
        r=normalize(r)
        seen.add(sig)
        mem,h,q=split(r['prefix'])
        ws=mem+[w for _,t in h for w in t]+q
        r['copy']=r['a'].endswith('.') and r['a'][:-1] in ws
        groups[r['split']].append(r)
    train,val=groups.values()
    assert not {r['family'] for r in train}&{r['family'] for r in val}
    stats={'excluded':removed}
    for name,g in groups.items():
        write_json(OUT/(name+'.json'),g)
        stats[name]=dict(rows=len(g),targets=len(set(r['a'] for r in g)),families=len(set(r['family'] for r in g)),
            last_questions=len(set(clean(r['q']) for r in g)),copy=sum(r['copy'] for r in g),
            inputs=sum(r['length'] for r in g),useful=sum(r['targets'] for r in g),
            **{k:Counter(r[k] for r in g) for k in ('intent','cat','turns','source')})
    write_json(OUT/'corpus.json',stats)
    print(stats)
if __name__=='__main__':
    build()
