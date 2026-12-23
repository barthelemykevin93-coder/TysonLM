"""Poursuite de D sur CPU. Les objectifs sont des plafonds cumulés depuis 3000."""
import argparse, math, time, json, os
import torch
from torch.nn import functional as F
from chat033 import Engine,MODELS
from modele035 import resources, ARCH
from donnees036 import Corpus,OLD,OUT,CHARS,write
from conversation034 import read,save

CFG=dict(seed=360000,limit=10000,offset=3000,patience=1200,delta=.018,clip=1.,rank=.16,
         initial=.000144,peak=.00024,floor=.00005,warm=250,period=200)
def rate(i):
    if i<=CFG['warm']:
        return CFG['initial']+(CFG['peak']-CFG['initial'])*i/CFG['warm']
    p=(i-CFG['warm'])/(CFG['limit']-CFG['warm'])
    return CFG['floor']+(CFG['peak']-CFG['floor'])*(.5+.5*math.cos(math.pi*p))

def rank_loss(cost,y):
    # Pour chaque réponse, la question réelle précède la question de contrôle.
    totals=cost.sum(1)
    sizes=(y!=-100).sum(1)
    gap=totals[1::2]-totals[::2]
    base=totals[::2].sum()/sizes[::2].sum()
    penalty=F.softplus(-gap/sizes[::2].sqrt()).mean()
    return base,penalty,gap

def losses(m,x,y,rank=False):
    cost=F.cross_entropy(m(x).transpose(1,2),y,reduction='none')
    if rank:
        base,penalty,gap=rank_loss(cost,y)
        return base+CFG['rank']*penalty,base
    ce=cost.sum()/(y!=-100).sum()
    return ce,ce

@torch.no_grad()
def validate(m,data,i):
    m.eval()
    short,novel,a,b=[float(losses(m,x,y)[0]) for x,y in data.validation]
    gaps=[];n=0;total=0
    for x,y in data.valrank:
        cost=F.cross_entropy(m(x).transpose(1,2),y,reduction='none')
        gap=rank_loss(cost,y)[2]
        gaps.extend(gap.tolist())
        total+=float(cost[::2].sum())
        n+=int((y[::2]!=-100).sum())
    m.train()
    lit=(a+b)/2
    acc=sum(v>0 for v in gaps)/len(gaps)
    chat=.45*short+.25*novel+.30*total/n
    penalty=sum(math.log1p(math.exp(-max(-10,min(10,v)))) for v in gaps)/len(gaps)
    conversation=chat+.10*penalty
    score=.55*lit+.45*conversation
    if not math.isfinite(score) or not all(map(math.isfinite,gaps)):
        raise ArithmeticError('Validation non finie')
    return dict(step=i,lit=lit,lit128=a,lit512=b,short=short,novel=novel,conditional=total/n,
                association=acc,margin=sum(gaps)/len(gaps),chat=chat,conversation=conversation,global_score=score)

def decision(history):
    base=history[0]
    now=history[-1]
    ref=base
    for r in history[1:]:
        if r['global_score']<ref['global_score']-CFG['delta']:
            ref=r
    if now['step']-ref['step']>=CFG['patience']:
        return 'plateau'
    if len(history)>=4 and all(r['lit']>base['lit']+.12 for r in history[-3:]):
        return 'dégradation littéraire'
    if len(history)>=4 and all(r['global_score']>base['global_score']+.08 for r in history[-3:]):
        return 'dégradation globale'
    return ''

def mode(history):
    r,base=history[-1],history[0]
    if r['lit']>base['lit']+.05 or r['conversation']>base['conversation']+.08:
        return 'repli'
    if r['step']>=1000 and r['conversation']<base['conversation'] and r['association']>=.375:
        return 'mixte'
    return 'base'

def restore(model,opt,state,step):
    model.load_state_dict(state['weights'],strict=True)
    opt.load_state_dict(state['optimizer'])
    if len(opt.state)!=len(list(model.parameters())):
        raise ValueError('AdamW incomplet')
    for p,s in opt.state.items():
        if s['step'].item()!=step or any(s[k].shape!=p.shape or not torch.isfinite(s[k]).all() for k in ('exp_avg','exp_avg_sq')):
            raise ValueError('Moments incompatibles')

def train(goal,threads):
    if not 1<=goal<=CFG['limit'] or not 1<=threads<=8:
        raise ValueError('Hors budget')
    ledger=OUT/'budget.json'
    last=OUT/'last.pt'
    used=json.loads(ledger.read_bytes()) if ledger.exists() else 0
    if used>=goal:
        print('Plafond atteint',used)
        return
    resources()
    e=Engine(2)
    e.load('D')
    torch.set_num_threads(threads)
    torch.manual_seed(CFG['seed'])
    m=e.model.train().requires_grad_(True)
    data=Corpus()
    if data.stats!=json.loads((OUT/'corpus.json').read_bytes()):
        raise ValueError('Corpus différent')
    opt=torch.optim.AdamW(m.parameters(),lr=rate(0))
    meta=dict(branch='D36',version='0.3.6',architecture=ARCH,params=2969423,chars=CHARS,
              parent=MODELS['D'][3],config=CFG,hashes=data.stats['hashes'])
    if last.exists():
        saved=read(last)
        state=saved['state']
        if saved['meta']!=meta or saved['scheduler']['step']>used or state['stop']:
            raise ValueError('Reprise interdite ou arrêt anticipé')
        restore(m,opt,saved,3000+len(state['rows']))
        torch.set_rng_state(saved['rng'])
        del saved
    else:
        if used:
            raise ValueError('Réservation antérieure sans état de reprise')
        saved=read(OLD/'last.pt')
        if any(not torch.equal(p,saved['weights'][k]) for k,p in m.state_dict().items()):
            raise ValueError('Poids AdamW différents du meilleur modèle')
        restore(m,opt,saved,3000)
        del saved
        state=dict(rows=[],checks=[],wall=0.,cpu=0.,stop='',best={})
    t0=time.perf_counter();cpu=time.process_time()
    def checkpoint(i,check):
        nonlocal t0,cpu
        paths=[]
        if check:
            r=validate(m,data,i)
            state['checks'].append(r)
            state['stop']=decision(state['checks'])
            for k in ['lit','conversation','global_score']:
                if k not in state['best'] or r[k]<state['best'][k]['value']:
                    state['best'][k]=dict(step=i,value=r[k])
                    paths.append(k+'.pt')
            print(i,mode(state['checks']),*(round(r[k],4) for k in ['lit','conversation','association','global_score']),state['stop'],flush=True)
        state['wall']+=time.perf_counter()-t0
        state['cpu']+=time.process_time()-cpu
        t0=time.perf_counter();cpu=time.process_time()
        bundle=dict(meta=meta,state=state,weights=m.state_dict(),optimizer=opt.state_dict(),
                    scheduler=dict(step=i,lr=opt.param_groups[0]['lr'],config=CFG),rng=torch.get_rng_state())
        for path in paths:
            save(OUT/path,bundle)
        save(last,bundle)
        write('history.json',state)
    if not state['checks']:
        checkpoint(0,True)
    for i in range(used+1,goal+1):
        try:
            res=resources()
            start=time.perf_counter()
            scheme=mode(state['checks'])
            kind,x,y,n=data.draw(i,scheme,res['free_mb']<1650)
            ranked=kind=='contraste'
            opt.param_groups[0]['lr']=rate(i)
            opt.zero_grad(set_to_none=True)
            loss,ce=losses(m,x,y,ranked)
            if not torch.isfinite(loss):
                raise ArithmeticError('Loss non finie')
            loss.backward()
            norm=float(torch.nn.utils.clip_grad_norm_(m.parameters(),CFG['clip'],error_if_nonfinite=True))
            if norm>100 or (norm>20 and len(state['rows'])>=2 and all(r['norm']>20 for r in state['rows'][-2:])):
                raise ArithmeticError('Gradient instable')
            write('budget.json',i)
            opt.step()
            state['rows'].append(dict(step=i,global_step=3001+len(state['rows']),threads=threads,
                scheme=scheme,kind=kind,tokens=n,targets=int(((y[::2] if ranked else y)!=-100).sum()),
                batch=len(x),length=x.shape[1],loss=float(loss.detach()),ce=float(ce.detach()),norm=norm,
                lr=rate(i),seconds=time.perf_counter()-start,**res))
            if i%100==0 or i in (5,25,50,goal):
                checkpoint(i,i%CFG['period']==0 or i in (5,50,goal))
                if state['stop']:
                    break
        except (MemoryError,KeyboardInterrupt):
            print('Arrêt contrôlé. Reprendre au dernier fichier intégral.',flush=True)
            return
    print('Fin',state['best'],state['wall'],flush=True)

if __name__=='__main__':
    import msvcrt
    parser=argparse.ArgumentParser()
    parser.add_argument('goal',type=int)
    parser.add_argument('--threads',type=int,default=8)
    args=parser.parse_args()
    with (OUT/'lock').open('a+b') as f:
        f.seek(0)
        msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        train(args.goal,args.threads)
