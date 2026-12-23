"""Tests communs, exclusivement en inférence. Exécuter une fois la sélection figée."""
from collections import Counter
import json, math, sys, time
from statistics import mean
import torch
from torch.nn import functional as F
from chat033 import Engine,MODELS,DEFAULTS,prompt_for
from entrainement035 import get,write,OUT,ROOT,BASE,works,manual,resources,sha,batch
from conversation034 import pair,examples
from corpus031 import CHARS,project

SEEDS=[42,103,709]
def probes():
    pairs=json.loads((ROOT/'contrastes035.json').read_bytes())
    for i,(tag,q,r,a,s,t,b) in enumerate(pairs):
        for j,(correct,wrong) in enumerate(((q,s),(r,t))):
            for side,(pos,neg,target,other) in enumerate(((correct,wrong,a,b),(wrong,correct,b,a))):
                unrelated=pairs[(i+5)%len(pairs)][1+j+3*side]
                yield dict(group=i,category=tag,variant=j,side=side,q=pos,foil=neg,unrelated=unrelated,
                           answer=target,other=other)

def make_prompt(q,opts):
    fields=q.split('|')
    prev=[dict(message=fields[0],answer=fields[1],status='ok')] if len(fields)==3 else []
    p,cut,n=prompt_for(fields[-1],prev,opts)
    if cut or n!=len(prev):
        raise ValueError('Contexte incompatible')
    return p

def contrast(e,opts):
    rows=list(probes())
    samples=[]
    for r in rows:
        for q,a in [(r['q'],r['answer']),(r['foil'],r['answer']),(r['unrelated'],r['answer']),(r['q'],r['other'])]:
            p=make_prompt(q,opts)
            if len(p+project(a))>128:
                raise ValueError('Troncature')
            samples.append(pair(e.codec,p,a))
    sums=[]
    for k in range(0,len(samples),16):
        x,y=batch(samples[k:k+16],'B')
        sums+=F.cross_entropy(e.model(x).transpose(1,2),y,reduction='none').sum(1).tolist()
    for i,r in enumerate(rows):
        right,foil,unrelated,alt=sums[4*i:4*i+4]
        r.update(nll=right,delta_similar=foil-right,delta_far=unrelated-right,delta_answer=alt-right)
    return rows

def nll(m,rows):
    total=n=0
    for i in range(0,len(rows),8):
        x,y=batch(rows[i:i+8],'B')
        total+=F.cross_entropy(m(x).transpose(1,2),y,reduction='sum').item()
        n+=int((y!=-100).sum())
    return total/n

def books(m):
    # Même découpage que benchmark031.test_score. Regrouper les blocs sans changer les préfixes.
    total=n=0
    for doc in works():
        if doc['split']!='test':
            continue
        path=BASE/'prepares'/(doc['id']+'.ids')
        if sha(path)!=doc['ids_sha256']:
            raise ValueError('Test altéré')
        ids=torch.tensor([CHARS.index('\n'),*path.read_bytes()],dtype=torch.long)
        n+=len(ids)-1
        windows=ids.unfold(0,65,64)
        for block in windows.split(32):
            resources()
            total+=F.cross_entropy(m(block[:,:-1]).transpose(1,2),block[:,1:],reduction='sum').item()
        tail=ids[64*len(windows):]
        if len(tail)>1:
            total+=F.cross_entropy(m(tail[:-1][None])[0],tail[1:],reduction='sum').item()
    return dict(chars=n,nll=total/n,bpc=total/n/math.log(2))

def outputs(e,opts):
    records=[]
    def emit(q,prev,mode,seed,length):
        options=dict(opts,seed=seed,length=length,format=mode)
        prompt,cut,included=prompt_for(q,prev,options)
        chars=[]
        t=time.perf_counter()
        stop=e.infer(prompt,options,chars.append)
        elapsed=time.perf_counter()-t
        text=''.join(chars)
        records.append(dict(question=q,prompt=prompt,options=options,text=text,stop=stop,
                            included=included,cut=cut,seconds=elapsed))
        return text
    for seed in SEEDS:
        for _,_,turns in manual()['test']:
            prev=[]
            for q,a in turns:
                result=emit(q,prev,'roles',seed,32)
                prev.append(dict(message=q,answer=result,status='ok'))
        for q in ['La pluie tombait sur les fenêtres du laboratoire.', '— Tu comptes vraiment faire ça ?']:
            emit(q,[],'suite',seed,64)
    return records

def summary(records):
    grams=Counter()
    for row in records:
        text=row['text']
        grams.update(text[i:i+4] for i in range(len(text)-3))
    return dict(tps=sum(len(d['text']) for d in records)/sum(d['seconds'] for d in records),
                eos=sum(r['stop']=='fin' for r in records),repeat=1-len(grams)/max(1,grams.total()))

@torch.inference_mode()
def run(name):
    e=Engine(2)
    e.load(name)
    opts=dict(DEFAULTS,model=name)
    result=dict(model=name,checkpoint=MODELS[name][-1],params=MODELS[name][2],cpu=2,book_threads=4)
    torch.set_num_threads(4)
    result['literature']=books(e.model)
    torch.set_num_threads(2)
    if name!='D':
        old=json.loads((ROOT/('runs/v034/'+('before' if name=='C' else 'after')+'.json')).read_bytes())
        assert abs(result['literature']['bpc']-old['literature']['bits_character'])<1e-5
    result['loss']={s:nll(e.model,list(examples(e.codec,docs))) for s,docs in manual().items()}
    result['contrast']=contrast(e,opts)
    result['samples']=outputs(e,opts)
    result['chat']=summary([r for r in result['samples'] if r['options']['format']=='roles'])
    result['resources']=resources()
    write(name+'.json',result)
    print(name,result['literature'],result['loss'],result['chat'],result['resources'],flush=True)
    for k in ('delta_similar','delta_far','delta_answer'):
        scores=[p[k] for p in result['contrast']]
        print(k,sum(x>0 for x in scores),mean(scores),flush=True)

if __name__=='__main__':
    run(sys.argv[1])
