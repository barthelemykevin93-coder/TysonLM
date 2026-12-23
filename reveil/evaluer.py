"""Évaluation après publication, en inférence seule. Aucun accès à l'historique personnel."""
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean,median
import sys
import tempfile
import time

import torch
from chat033 import Engine,MODELS,DEFAULTS,History,respond
from evaluation035 import outputs,books,summary,manual
from evaluation036 import heldout
from .commun import OUT,read_json,write_json,sha
from .apprentissage import conditional_nll,weighted
from .mesures import prompt,words
from .memoire import TysonMemory
from .contexte import build_prompt
from .lexique import known,search

PURE=dict(mode='pur')
AUG=dict(mode='augmente',memory=True,lexicon=True)
TARGET=OUT/'final'
DEMO=['Salut Tyson, comment tu vas ?', 'Je vais bien, merci.', "Je m'appelle Férys.", 'Tu as retenu mon prénom ?', "J'ai eu une bonne note.", 'Merci Tyson.']


def previous(q):
    fields=q.split('|')
    return fields[-1],[dict(status='ok',message=x,answer=y) for x,y in zip(fields[::2],fields[1::2])]


def condition(m):
    records=heldout()
    for field in ('q','foil'):
        scores=conditional_nll(m,[prompt(r[field]) for r in records],[r['answer'] for r in records])
        for r,(nll,_) in zip(records,scores):
            r['nll_'+field]=nll
    other=conditional_nll(m,[prompt(records[(i+20)%len(records)]['q']) for i in range(len(records))],
                            [r['answer'] for r in records])
    for r,(nll,_) in zip(records,other):
        r.update(near=r['nll_foil']-r['nll_q'],far=nll-r['nll_q'])
    return dict(rows=records,near=sum(r['near']>0 for r in records),far=sum(r['far']>0 for r in records),
                near_gap=mean(r['near'] for r in records),far_gap=mean(r['far'] for r in records))


def evaluate(e,opts,settings,tests,path):
    done=read_json(path) if path.exists() else []
    if any(r['options']!=opts or r['q']!=tests[i]['q'] or r['settings']!=settings or
           r['digest']!=MODELS[e.name][-1] for i,r in enumerate(done)):
        raise ValueError('Fichier de reprise incompatible')
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        mem=TysonMemory(Path(td)/'notes.db')
        for i,r in enumerate(tests):
            if i<len(done):
                continue
            if r.get('memory'):
                k,v=r['memory'].split('=',1)
                mem.write(i+1,'tyson',k,v)
            q,prev=previous(r['q'])
            # Les tours de la vignette ont tous le mode du candidat évalué.
            for turn in prev:
                turn['extra']=dict(mode=settings['mode'],profile=settings.get('profile','tyson'))
            p,cut,n,ctx=build_prompt(q,prev,opts,settings,mem,i+1)
            if n!=len(prev) or cut or not p.endswith(prompt(r['q'])):
                raise ValueError('Contexte de référence modifié')
            tokens=[]
            start=time.perf_counter()
            why=e.infer(p,opts,tokens.append,guide=settings.get('guide',False))
            dt=time.perf_counter()-start
            s=''.join(tokens)
            done.append(dict(**r,options=opts,settings=settings,digest=MODELS[e.name][-1],prompt=p,
                cut=cut,included=n,sources=ctx['sources'],text=s,stop=why,seconds=dt,
                exact=s==r['a'] and why=='fin'))
            if (i+1)%10==0 or i+1==len(tests):
                write_json(path,done)
    return done


def stats(rows):
    tokens=[w for r in rows for w in words(r['text'])]
    return dict(exact=sum(r['exact'] for r in rows),n=len(rows),
                retrieved=sum(bool(r['sources']) for r in rows),
                known=sum(known(w) for w in tokens)/max(1,len(tokens)),
                median=median(r['seconds'] for r in rows),
                unique=len(set(r['text'] for r in rows)),**summary(rows))


def demo(e):
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        history=History(Path(td)/'test.sqlite3')
        opts=dict(DEFAULTS,model=e.name,k=1,length=80)
        cid=None
        for message in DEMO:
            events=[]
            respond(e,history,cid,message,opts,events.append,settings=PURE)
            cid=events[0]['chat']
            row=history.turns(cid)[-1]
            assert row['answer']==''.join(t['token'] for t in events if 'token' in t)
            print(repr(message),repr(row['answer']),flush=True)
        write_json(TARGET/'demo.json',history.turns(cid))


@torch.inference_mode()
def run(action):
    TARGET.mkdir(parents=True,exist_ok=True)
    frozen=read_json(OUT/'selection.json')
    if sha(OUT/'tysonbench.json')!=frozen['test']:
        raise ValueError('Test modifié')
    e=Engine()
    name='D36' if action=='avant' else 'D37'
    e.load(name)
    opts=dict(DEFAULTS,model=name,k=1,length=80)
    if action=='demo':
        return demo(e)
    if action=='livre':
        torch.set_num_threads(4)
        result=books(e.model)
        write_json(TARGET/'livre.json',result)
        print(result)
        return
    if action=='historique':
        samples=outputs(e,dict(DEFAULTS,model=name))
        chat=[s for s in samples if s['options']['format']=='roles']
        write_json(TARGET/'historique.json',dict(samples=samples,chat=summary(chat)))
        print([s['text'] for s in chat],flush=True)
        data=condition(e.model)
        write_json(TARGET/'contrastes.json',data)
        print({k:v for k,v in data.items() if k!='rows'})
        return
    flags={'avant':PURE,'pur':PURE,'augmente':AUG,'guide':dict(AUG,guide=True),
           'personnage':dict(mode='augmente',profile='yasuke')}[action]
    tests=read_json(OUT/'tysonbench.json')
    if action=='personnage':
        tests=[dict(q=q,a=a,category='ALPHA-56') for q,a in [
            ('As-tu une épouse ?','Gwen Stacy.'),('Où habites-tu ?','Dans le Queens.'),
            ('Quel est ton métier ?','Comptable freelance.'),('Quel âge as-tu ?','23 ans.'),
            ('Qui est Flame Will ?','Une entité autonome.'),('Qui es-tu ?','Tyson Yasuke.')]]
    # Conserver le premier protocole pour l'audit, sans le mélanger au protocole corrigé.
    dest=action+'_v2' if action in ('augmente','guide') else action
    rows=evaluate(e,opts,flags,tests,TARGET/(dest+'.json'))
    if action in ('augmente','guide'):
        for a,b in zip(rows,read_json(TARGET/'pur.json'),strict=True):
            assert a['q']==b['q'] and a['prompt'].endswith(b['prompt'])
            if not a['sources'] and action=='augmente':
                assert a['text']==b['text'] and a['stop']==b['stop']
    s=stats(rows)
    if action!='guide':
        ps=[r['prompt'] for r in rows]
        aa=[r['a'] for r in rows]
        s['nll']=weighted(conditional_nll(e.model,ps,aa))
    print(action,s,flush=True)
    write_json(TARGET/(dest+'_stats.json'),s)


if __name__=='__main__':
    for action in sys.argv[1:]:
        run(action)
