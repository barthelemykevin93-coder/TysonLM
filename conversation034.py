"""Adaptation de C. Un seul budget partagé, une ligne par dialogue."""
import hashlib, json, os, random, sys, time
from pathlib import Path
import torch
from torch.nn import functional as F
from chat033 import Engine, ROOT, DEFAULTS, prompt_for, normalize, project, MODELS
from reseau031 import monitor
from corpus031 import BASE
from benchmark031 import test_score

OUT = ROOT/'runs/v034'
DATA = ROOT/'dialogues034.txt'
OPTIONS = dict(DEFAULTS,length=32)
SEED = 340
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def write(name,obj):
    file=OUT/name
    temp=file.with_suffix('.tmp')
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
    temp.replace(file)

def parse(lines):
    sets={k:[] for k in ('train','val','test')}
    owners={}
    seen=set()
    for line in lines:
        fields=[normalize(s.strip()) for s in line.split('|')]
        split,cat,family=fields[0].split()
        if split not in sets or cat not in list('ABCDEFGH') or len(fields)<3 or len(fields)%2!=1:
            raise ValueError(line)
        if any(not t or not t.isprintable() or 'TysonLM :' in t or 'Moi :' in t for t in fields[1:]):
            raise ValueError(line)
        signature=tuple(t.casefold() for t in fields[1:])
        if signature in seen:
            raise ValueError('Doublon')
        seen.add(signature)
        for key in [family]+['?'+''.join(c for c in q.casefold() if c.isalnum()) for q in fields[1::2]]:
            if owners.setdefault(key,split)!=split:
                raise ValueError('Fuite '+key)
        sets[split].append((cat,family,list(zip(fields[1::2],fields[2::2]))))
    return sets

def pair(codec,prompt,answer):
    # La tabulation est déjà EOS. Chaque ligne de batch est indépendante.
    target=project(answer)+'\t'
    if len(target)>128 or not answer:
        raise ValueError('Réponse trop longue ou vide')
    prefix=prompt[-(129-len(target)):]
    ids=codec.encode(prefix+target)
    return ids[:-1],ids[1:],len(prefix)-1

def examples(codec,docs):
    for cat,family,turns in docs:
        prev=[]
        for q,a in turns:
            prompt=prompt_for(q,prev,OPTIONS)[0]
            yield pair(codec,prompt,a)
            prev.append(dict(message=q,answer=project(a),status='ok'))

def batch(rows,method):
    if method not in ('A','B'):
        raise ValueError(method)
    x=torch.zeros(len(rows),max(len(r[0]) for r in rows),dtype=torch.long)
    y=torch.full_like(x,-100)
    for i,(inp,out,offset) in enumerate(rows):
        x[i,:len(inp)]=inp
        start=offset if method=='B' else 0
        y[i,start:len(out)]=out[start:]
    return x,y

def loss(m,x,y):
    return F.cross_entropy(m(x).transpose(1,2),y)

@torch.no_grad()
def score(m,rows):
    x,y=batch(rows,'B')
    return loss(m,x,y).item()

def evaluate(e,docs,label):
    records=[]
    for cat,family,turns in docs:
        prev=[]
        for q,_ in turns:
            p,cut,n=prompt_for(q,prev,OPTIONS)
            out=[]
            reason=e.infer(p,OPTIONS,out.append)
            prev.append(dict(message=q,answer=''.join(out),status='ok'))
            records.append(dict(prompt=p,question=q,output=''.join(out),end=reason,history=n))
    works=json.loads((BASE/'manifeste.json').read_bytes())['works']
    metric=test_score(e.model,e.codec,0,works)
    write(label+'.json',dict(literature=metric,options=OPTIONS,results=records))
    print(label,metric,flush=True)

def save(path,obj):
    tmp=path.with_suffix('.part')
    torch.save(obj,tmp)
    tmp.replace(path)

def read(path):
    return torch.load(path,weights_only=True,map_location='cpu')

def init():
    e=Engine()
    e.load('C')
    sets=parse(DATA.read_text(encoding='utf8').splitlines())
    rows={s:list(examples(e.codec,d)) for s,d in sets.items()}
    return e,sets,rows

def baseline():
    e,sets,rows=init()
    stats={s:dict(dialogues=len(d),families=len(set(row[1] for row in d)),turns=len(rows[s]),
                  tokens=sum(len(r[0]) for r in rows[s]),responses=sum(len(y)-i for _,y,i in rows[s]))
           for s,d in sets.items()}
    stats.update(sha=sha(DATA),parent=MODELS['C'][3],validation=score(e.model,rows['val']))
    print(stats,flush=True)
    evaluate(e,sets['test'],'before')
    write('stats.json',stats)

def run(goal):
    # Le numéro réservé est durable avant chaque step, y compris si le processus s'arrête.
    import msvcrt
    with (OUT/'lock').open('a+b') as f:
        f.seek(0)
        msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        train(goal)

def train(goal):
    stats=json.loads((OUT/'stats.json').read_bytes())
    if stats['sha']!=sha(DATA) or stats['parent']!=MODELS['C'][3] or not 1<=goal<=300:
        raise ValueError('Source ou plafond incorrect')
    e,sets,rows=init()
    last=OUT/'last.pt'
    ledger=OUT/'budget.json'
    used=json.loads(ledger.read_bytes()) if ledger.exists() else 0
    state=read(last) if last.exists() else dict(log=[],best=1e9,method='',step=0)
    if used<len(state['log']) or used>300:
        raise ValueError('Budget incohérent')
    for reserved in range(used+1,goal+1):
        resources=monitor()
        start=time.perf_counter()
        i=len(state['log'])
        method='A' if i<10 else 'B' if i<20 else min(state['log'][9],state['log'][19],key=lambda r:r['val'])['method']
        if i==0 or i==10 or i==20 or reserved==used+1:
            if i==20:
                state=read(OUT/(method+'.pt')) | dict(log=state['log'],best=state['best'])
            elif i==10:
                e.name=e.model=None
                e.load('C')
                state.update(step=0,method='')
            m=e.model
            if state['method']:
                m.load_state_dict(state['weights'])
            m.train().requires_grad_(True)
            opt=torch.optim.AdamW(m.parameters(),lr=.00045,weight_decay=.01)
            if state['method']:
                opt.load_state_dict(state['optim'])
        step=state['step']+1
        data=random.Random(SEED+step).sample(rows['train'],6)
        x,y=batch(data,method)
        opt.zero_grad(set_to_none=True)
        cost=loss(m,x,y)
        if not torch.isfinite(cost):
            raise ArithmeticError('Perte non finie')
        cost.backward()
        norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        write('budget.json',reserved)
        opt.step()
        m.eval()
        val=score(m,rows['val'])
        if not 0<=val<100:
            raise ArithmeticError('Validation non finie')
        row=dict(index=i+1,reserved=reserved,method=method,step=step,train=cost.item(),val=val,
                 grad=float(norm),tokens=sum(len(r[0]) for r in data),targets=int((y!=-100).sum()),**resources)
        state['log'].append(row)
        state.update(weights=m.state_dict(),optim=opt.state_dict(),step=step,method=method)
        if i in (9,19):
            save(OUT/(method+'.pt'),state)
        if val<state['best']:
            state['best']=val
            save(OUT/'best.pt',dict(meta=dict(version='0.3.4',branch='C34',chars=e.codec.pieces,params=648207,
                 architecture=dict(context=128,dim=128,layers=3,heads=4,dropout=0.),parent=stats['parent'],
                 corpus=stats['sha'],step=step,method=method,index=i+1),weights=m.state_dict()))
        row['seconds']=time.perf_counter()-start
        save(last,state)
        if i<2 or (i+1)%10==0 or reserved==goal:
            write('log.json',state['log'])
            print(i+1,method,step,round(val,4),state['best'],flush=True)
        m.train()
    print('SHA',sha(OUT/'best.pt'))

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    if sys.argv[1]=='before':
        baseline()
    elif sys.argv[1]=='after':
        e,sets,rows=init()
        e.model.load_state_dict(read(OUT/'best.pt')['weights'])
        evaluate(e,sets['test'],'after')
    else:
        run(int(sys.argv[1]))
