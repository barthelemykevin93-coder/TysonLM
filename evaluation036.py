"""Tests après gel des poids. N'intervient ni dans la sélection ni dans l'entraînement."""
from collections import Counter
import json,time,sys,math
from statistics import mean
import torch
from torch.nn import functional as F
import evaluation035 as old
from chat033 import Engine,DEFAULTS,MODELS
from donnees036 import build,ROOT,OUT,target,key,write,batch
from donnees035 import manual,sha
from modele035 import resources
from conversation034 import examples

def get(name):
    return json.loads((OUT/(name+'.json')).read_bytes())

def heldout():
    docs,sets=build()
    train={key(q) for _,_,turns in docs+manual()['train'] for q,a in turns}
    train.update(key(q) for _,x,a,y,b in sets['train'] for q in (x,y))
    train.update(key(r['user']) for r in old.get('pairs.json') if r['split']=='train')
    forms=(ROOT/'inedites036.txt').read_text(encoding='utf8').splitlines()
    questions=[]
    for i,((group,q,a,p,b),line) in enumerate(zip(sets['test'],forms,strict=True)):
        for j,(x,y) in enumerate([(q,p),line.split(';')]):
            if key(x) in train or key(y) in train:
                raise ValueError('Question de test déjà vue')
            for side,(u,v,t,z) in enumerate([(x,y,a,b),(y,x,b,a)]):
                questions.append(dict(group=i,variant=j,side=side,q=u,foil=v,answer=t,other=z,
                                      context='|' in u,unknown=i in (8,9) and side==0))
    return questions

def assess(e):
    data=heldout()
    for i,r in enumerate(data):
        # Décalage de cinq groupes, sans point fixe.
        r['far']=data[(i+20)%len(data)]['q']
        rows=[target(e.codec,u,a) for u,a in ((r['q'],r['answer']),(r['foil'],r['answer']),
                                              (r['far'],r['answer']),(r['q'],r['other']))]
        x,y=batch(rows,'B')
        vals=F.cross_entropy(e.model(x).transpose(1,2),y,reduction='none').sum(1).tolist()
        r.update(nll=vals[0],delta_similar=vals[1]-vals[0],delta_far=vals[2]-vals[0],delta_answer=vals[3]-vals[0])
    return data

def measures(rows):
    return {k:dict(wins=sum(r[k]>0 for r in rows),n=len(rows),gap=mean(r[k] for r in rows))
            for k in ('delta_similar','delta_far','delta_answer')}

def profiles(e):
    rows=[]
    for i,probe in enumerate(heldout()):
        if probe['variant']:
            continue
        for temp,k,p,length in ((.85,32,.95,32),(.60,15,.9,48)):
            for seed in old.SEEDS:
                opts=dict(DEFAULTS,model=e.name,seed=seed,temperature=temp,k=k,p=p,length=length)
                prompt=old.make_prompt(probe['q'],opts)
                tokens=[]
                t=time.perf_counter()
                stop=e.infer(prompt,opts,tokens.append)
                text=''.join(tokens)
                rows.append(dict(group=probe['group'],side=probe['side'],prompt=prompt,reference=probe['answer'],text=text,
                                 options=opts,stop=stop,seconds=time.perf_counter()-t,
                                 exact=key(text)==key(probe['answer'])))
    return rows

@torch.inference_mode()
def evaluate(name):
    e=Engine(2)
    e.load(name)
    opts=dict(DEFAULTS,model=name)
    if name=='D':
        result=get('baseline')
        assert result['checkpoint']==MODELS[name][-1]
    else:
        result=dict(model=name,checkpoint=MODELS[name][-1])
        torch.set_num_threads(4)
        result['literature']=old.books(e.model)
        torch.set_num_threads(2)
        result['loss']={s:old.nll(e.model,list(examples(e.codec,docs))) for s,docs in manual().items()}
        result['contrast']=old.contrast(e,opts)
        result['samples']=old.outputs(e,opts)
    result['chat']=old.summary([r for r in result['samples'] if r['options']['format']=='roles'])
    result['story']=old.summary([r for r in result['samples'] if r['options']['format']=='suite'])
    result['new']=assess(e)
    result['profiles']=profiles(e)
    result['resources_extra']=resources()
    result['probes_sha']=sha(ROOT/'inedites036.txt')
    write(name+'.json',result)
    print(name,result['literature'],result['loss'],result['chat'],result['story'],flush=True)
    for k in ('contrast','new'):
        print(k,measures(result[k]),flush=True)

if __name__=='__main__':
    evaluate(sys.argv[1])
