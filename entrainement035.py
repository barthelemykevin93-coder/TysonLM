"""Une seule trajectoire D, budget durable et reprise sur CPU."""
import argparse, json, math, random, time
from pathlib import Path
import torch
from torch.nn import functional as F
from modele035 import ARCH,SEED,OUT,ROOT,TysonD,count,write,resources
from donnees035 import works,manual,BASE,project,CHARS,sha,DATA
from conversation034 import batch,read,save
from tokens03 import Codec

def get(name):
    return json.loads((OUT/name).read_bytes())

def sequences(codec,turns):
    prev=''
    for q,a in turns:
        prompt='Moi : '+project(q)+'\nTysonLM : '
        answer=project(a)
        if len(prompt+answer)>512:
            raise ValueError('Contexte dépassé')
        if len(prev+prompt+answer)>512:
            prev=''
        prompt=prev+prompt
        ids=codec.encode(prompt+answer+'\t')
        yield ids[:-1],ids[1:],len(prompt)-1
        prev=prompt+answer+'\n'

class Stream:
    def __init__(self):
        checks=[sha(p) for p in (DATA,ROOT/'ajouts035.txt',OUT/'pairs.json',BASE/'manifeste.json')]
        if checks!=get('data.json')['hashes']:
            raise ValueError('Source modifiée')
        codec=Codec(dict(kind='char',pieces=CHARS))
        self.docs=[]
        for w in works():
            if w['split']=='test':
                continue
            p=BASE/'prepares'/(w['id']+'.ids')
            if sha(p)!=w['ids_sha256']:
                raise ValueError(w['id'])
            ids=torch.frombuffer(bytearray(p.read_bytes()),dtype=torch.uint8)
            if w['split']=='train' and len(ids)>512:
                self.docs.append(ids)
            elif w['split']=='validation':
                self.val=ids
        self.lengths=list(map(len,self.docs))
        self.pairs={'train':[],'val':[]}
        for p in get('pairs.json'):
            if p['split']!='test':
                self.pairs[p['split']].extend(sequences(codec,[(p['user'],p['assistant'])]))
        self.short={s:[item for _,_,turns in docs for item in sequences(codec,turns)]
                    for s,docs in manual().items() if s!='test'}
        self.validation=[batch(self.short['val'],'B'),batch(self.pairs['val'][:6],'B')]
        for length in (128,512):
            t=torch.stack([self.val[i:i+length+1] for i in range(10,60001,15000)]).long()
            self.validation.append((t[:,:-1],t[:,1:]))

    def sample(self,i,small):
        rng=random.Random(SEED+i)
        # 25 %, puis 50 % de lots supervisés. Les autres restent littéraires.
        if i>1800 and i%(4 if i<=2200 else 2)==0:
            short=i%10==0
            rows=self.short['train'] if short else self.pairs['train']
            n=6 if short else 3
            data=rng.sample(rows,max(1,n//2) if small else n)
            x,y=batch(data,'B')
            return 'court' if short else 'roman',x,y,sum(len(r[0]) for r in data)
        t=512 if i%11==0 else 256 if i%3==0 else 128
        n=max(1,(256 if small else 512)//t)
        lines=[]
        for doc in rng.choices(self.docs,self.lengths,k=n):
            pos=rng.randrange(len(doc)-t)
            lines.append(doc[pos:pos+t+1])
        ids=torch.stack(lines).long()
        return 'texte',ids[:,:-1],ids[:,1:],n*t

def loss(m,x,y):
    return F.cross_entropy(m(x).transpose(1,2),y)

@torch.no_grad()
def evaluate(m,data):
    m.eval()
    a,b,c,d=[loss(m,x,y).item() for x,y in data.validation]
    m.train()
    return dict(short=a,novel=b,lit128=c,lit512=d,score=.25*(a+b+c+d))

def lr(i):
    return .0008*min(i/80,1)*(.18+.82*(1+math.cos(math.pi*i/3000))/2)

def run(goal,threads):
    if not 1<=goal<=3000 or not 1<=threads<=8:
        raise ValueError('Plafond ou fils incorrects')
    resources()
    torch.set_num_threads(threads)
    torch.manual_seed(SEED)
    data=Stream()
    model=TysonD()
    opt=torch.optim.AdamW(model.parameters(),lr=lr(1),betas=(.9,.98),weight_decay=.05)
    meta=dict(branch='D',version='0.3.5',params=count(model),chars=CHARS,architecture=ARCH,
              data=sha(OUT/'data.json'),seed=SEED)
    last=OUT/'last.pt'
    ledger=OUT/'budget.json'
    used=get('budget.json') if ledger.exists() else 0
    if last.exists():
        state=read(last)
        if state['meta']!=meta or used<state['log'][-1]['step']:
            raise ValueError('État incohérent')
        model.load_state_dict(state.pop('weights'))
        opt.load_state_dict(state.pop('optimizer'))
    else:
        if used:
            raise RuntimeError('Réservation sans checkpoint')
        state=dict(meta=meta,log=[],checks=[dict(step=0,**evaluate(model,data))],wall=0.)
    print('D',count(model),threads,'CPU',used,state['checks'][-1],flush=True)
    start=time.perf_counter()
    for i in range(used+1,goal+1):
        try:
            res=resources()
        except MemoryError:
            print('Arrêt RAM. Reprendre depuis last.pt.')
            break
        t=time.perf_counter()
        kind,x,y,n=data.sample(i,res['free_mb']<1650)
        opt.param_groups[0]['lr']=lr(i)
        opt.zero_grad(set_to_none=True)
        cost=loss(model,x,y)
        if not torch.isfinite(cost):
            raise ArithmeticError('Perte non finie')
        cost.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        write('budget.json',i)
        opt.step()
        row=dict(step=i,threads=threads,kind=kind,tokens=n,targets=int((y!=-100).sum()),
            length=x.size(1),batch=x.size(0),lr=lr(i),norm=float(norm),loss=cost.item(),
            seconds=time.perf_counter()-t,**res)
        state['log'].append(row)
        stop=False
        if i%100==0 or i in (5,25,50,goal):
            result=dict(step=i,**evaluate(model,data))
            if not math.isfinite(result['score']):
                raise ArithmeticError('Validation non finie')
            best=min(state['checks'],key=lambda r:r['score'])
            if result['score']<best['score']:
                save(OUT/'best.pt',dict(meta=meta|result,weights=model.state_dict()))
            if i==1800:
                save(OUT/'pre.pt',dict(meta=meta|result,weights=model.state_dict()))
            state['checks'].append(result)
            stop=i>=2400 and i-best['step']>=600 and result['score']>=best['score']
            print(i,kind,round(cost.item(),3),round(result['score'],4),res['free_mb'],flush=True)
        if i%50==0 or i in (5,25,goal) or stop:
            state['wall']+=time.perf_counter()-start
            start=time.perf_counter()
            save(last,state|dict(weights=model.state_dict(),optimizer=opt.state_dict()))
            write('history.json',state)
            if stop:
                print('Plateau de validation')
                break

if __name__=='__main__':
    import msvcrt
    parser=argparse.ArgumentParser()
    parser.add_argument('goal',type=int)
    parser.add_argument('--threads',type=int,default=4)
    args=parser.parse_args()
    with (OUT/'lock').open('a+b') as f:
        f.seek(0)
        msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        run(args.goal,args.threads)
