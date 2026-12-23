"""Reprise D37. Chaque appel AdamW réserve un pas du registre v038, toutes branches confondues."""
import argparse, math, random, signal, time, sys, os, shutil
from collections import Counter,defaultdict
from statistics import mean,median
import torch
from torch.nn import functional as F
from chat033 import Engine,MODELS
from conversation034 import save,read
from corpus031 import CHARS
from modele035 import ARCH
from reveil.apprentissage import Curriculum,dec_batch,conditional_nll,weighted
from reveil.commun import OUT as OLD,sha,read_json,write_json,backwards,Budget
from reveil.mesures import agreement
from reveil.parole import make_vocab,generate_many,split,norm
from .diagnostic import OUT
from .modele import Understanding,features,pack
import psutil

SEED=38017
CAP=15000
KINDS=['social','reformulation','contexte','lexique','relation','narration']
MIX=[.30,.20,.20,.10,.10,.10]
B=16

def rendre_pages():
    """Restituer uniquement les pages résidentes de ce calcul, jamais celles des autres apps."""
    import gc,ctypes
    gc.collect()
    if sys.platform=='win32':
        handle=ctypes.windll.kernel32.GetCurrentProcess
        handle.restype=ctypes.c_void_p
        proc=psutil.Process()
        old=proc.memory_info().rss
        if ctypes.windll.psapi.EmptyWorkingSet(ctypes.c_void_p(handle())):
            print('Pages résidentes avant et juste après restitution',old,proc.memory_info().rss,flush=True)


def guard():
    mem=psutil.Process().memory_info()
    free=psutil.virtual_memory().available
    if free<850_000_000 or mem.rss>1_200_000_000:
        raise MemoryError('Pause RAM')
    if shutil.disk_usage(OUT).free<2_000_000_000:
        raise OSError('Pause disque')
    return dict(free=free,peak=mem.peak_wset,rss=mem.rss)


class Ledger(Budget):
    def update(self,run,opt):
        if not self.active or self.used>=CAP:
            raise RuntimeError('Plafond 0.3.8 ou registre inactif')
        self.runs[run]=1+self.runs.get(run,0)
        write_json(self.file,self.runs)
        opt.step()
        return self.used


class Data:
    def __init__(self,spans=False):
        guard()
        self.rows=read_json(OUT/'train.json')
        self.val=read_json(OUT/'val.json')
        p=[r['prefix'] for r in self.rows]
        old=read_json(OLD/'train.json')
        labels={a:i+1 for i,a in enumerate(sorted(set(r['a'] for r in old if not r['slot'])))}
        for a in sorted(set(r['a'] for r in self.rows if not r['copy'])):
            labels.setdefault(a,len(labels)+1)
        self.intents=sorted(set(r['intent'] for r in self.rows)-{'ANCIEN'})
        self.classes=len(labels)+1
        e=Engine()
        e.load('D37')
        self.old=e.model
        assert self.old.classes==229
        self.vocab=dict(self.old.vocab)
        pool=make_vocab(p)
        pool['@h']=(0,1.)
        for t in p:
            for w in split(t)[0][:2]:
                pool['@d'+norm(w)]=(0,1.)
        for k,(_,scale) in sorted(pool.items(),key=lambda z:(z[0][0] not in 'w@',z[1][1],z[0])):
            if len(self.vocab)>=15500: break
            if k not in self.vocab: self.vocab[k]=[len(self.vocab)+1,scale]
        self.items=[]
        self.by=defaultdict(list)
        for i,r in enumerate(self.rows):
            self.by[r['cat']].append(i)
            f=features(r['prefix'],self.vocab,spans)
            matches=[j for j,(w,_,_) in enumerate(f[1]) if w+'.'==r['a']]
            assert bool(matches)==r['copy'] or (spans and matches)
            intent=self.intents.index(r['intent']) if r['intent']!='ANCIEN' else -100
            self.items.append((f,0 if matches else labels[r['a']],matches,intent))
        self.lengths=[mean(self.rows[i]['targets'] for i in self.by[k]) for k in KINDS]
        self.valp=[r['prefix'] for r in self.val]
        self.vala=[r['a'] for r in self.val]
        corpus=Curriculum()
        self.books=corpus.books
        self.docs=corpus.docs if spans else []
        del self.old
        self.literature=Curriculum.literature.__get__(self)

    def batch(self,step,plan):
        rng=random.Random(SEED*100000+step)
        proportions=MIX
        if plan in ('progression','segments') and step<=300:
            proportions=[[.33,.16,.04,.16,.26,.05],[.30,.30,.15,.10,.08,.07],MIX][(step-1)//100]
        kinds=rng.choices(KINDS,[x/y for x,y in zip(proportions,self.lengths)],k=B)
        ids=[rng.choice(self.by[k]) for k in kinds]
        rows=[self.rows[i] for i in ids]
        enc,group,slots,intents=zip(*(self.items[i] for i in ids))
        x,y=dec_batch([r['a'] for r in rows])
        z=pack(enc)
        gold=torch.zeros_like(z[-1],dtype=torch.bool)
        for j,s in enumerate(slots):
            gold[j,s]=True
        mix=Counter()
        for r in rows:mix[r['cat']]+=r['targets']
        return z,x,y,torch.tensor(group),gold,torch.tensor(intents),mix,sum(r['length']+r['targets'] for r in rows)


def objective(m,b,aux):
    z,x,y,group,gold,intents,*_=b
    state=m.condition(z)
    _,raw,gate,ptr,_,_,intent,pooled=state
    ce=F.nll_loss(m.dialogue(x,state).transpose(1,2),y,reduction='none')
    loss=((ce.sum(1)+2*ce[:,0])/((y!=-100).sum(1)+2)).mean()
    use=gold.any(1)
    loss=loss+.26*F.cross_entropy(raw,group)+.2*F.binary_cross_entropy_with_logits(gate,use.float())
    if use.any():
        ll=ptr[use].log_softmax(-1).masked_fill(~gold[use],-1e4)
        loss=loss-.28*ll.logsumexp(-1).mean()
    if aux:
        valid=intents!=-100
        if valid.any():
            loss=loss+.14*F.cross_entropy(intent,intents)
        # Classe rivale la plus probable du lot de sorties, à marge de 2 logits.
        rival=raw.scatter(1,group[:,None],-1e4).amax(1)
        margin=F.relu(2.+rival-raw.gather(1,group[:,None]).flatten())
        loss=loss+.045*margin.mean()
        # Rapprocher deux phrases étiquetées de même intention, sans utiliser leur réponse.
        v=F.normalize(pooled[valid])
        sim=v@v.T
        same=intents[valid,None]==intents[valid][None,:]
        pos=same.fill_diagonal_(False)
        if pos.any():
            neg=(sim.masked_fill(pos|torch.eye(len(sim),dtype=torch.bool),-2.)).amax(1)
            loss=loss+.075*F.relu(.18+neg[:,None]-sim)[pos].mean()
    return loss,ce.detach().sum().item()/int((y!=-100).sum())


@torch.inference_mode()
def validate(m,d,step):
    m.eval()
    out=generate_many(m,d.valp,64,size=8)
    ref=conditional_nll(m,d.valp,d.vala)
    alt=conditional_nll(m,d.valp[17:]+d.valp[:17],d.vala)
    hit=[s==a and end=='fin' for (s,end),a in zip(out,d.vala)]
    by=defaultdict(list)
    for h,r in zip(hit,d.val):by[r['intent']].append(h)
    macro=mean(map(mean,by.values()))
    ctx=mean(h for h,r in zip(hit,d.val) if r['reference'])
    match=mean(agreement(s,a) for (s,_),a in zip(out,d.vala))
    assoc=mean(a[0]<b[0] for a,b in zip(ref,alt))
    nll=weighted(ref)
    rep=1-len(set(s for s,_ in out))/len(out)
    bpc=d.literature(m)
    # Gelé avant comparaison. Exactitude macro, contexte et appariement priment.
    score=.32*macro+.22*ctx+.18*match+.15*assoc+.13*mean(hit)-.08*rep-.02*nll-.08*max(0.,bpc-2.65)
    if not math.isfinite(score):raise ArithmeticError()
    v=dict(step=step,hits=sum(hit),macro=macro,context=ctx,overlap=match,association=assoc,
           repetition=rep,nll=nll,bpc=bpc,score=score,by={k:sum(l) for k,l in by.items()},raw=out)
    m.train()
    print('validation',step,sum(hit),round(score,4),round(nll,4),round(bpc,4),flush=True)
    return v


def rates(step):
    f=min(1.,step/30)*(.22+.78*(1+math.cos(math.pi*min(step/4000,1)))/2)
    return [.000055*f,.003*f]


def run(d,plan,end,ledger,threads):
    path=OUT/plan
    path.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    m=Understanding(d.vocab,d.classes,d.intents,plan=='segments')
    if not (path/'last.pt').exists():
        old=read(OLD/'D37.pt')
        from reveil.parole import TysonParole
        base_model=TysonParole(old['vocab'],old['meta']['classes'])
        base_model.load_state_dict(old['weights'])
        m.inherit(base_model)
        del old,base_model
        torch.manual_seed(SEED)
    count=sum(p.numel() for p in m.parameters())
    print('Architecture',count,'groupes',d.classes,'vocabulaire',len(d.vocab),flush=True)
    base=[p for k,p in m.named_parameters() if not k.startswith('condition.')]
    opt=torch.optim.AdamW([dict(params=base),dict(params=m.condition.parameters())],betas=(.9,.98),foreach=True)
    if not threads:
        timings={}
        for nt in [4,8]:
            torch.set_num_threads(nt)
            times=[]
            for i in range(7):
                guard()
                t=time.perf_counter()
                opt.zero_grad(set_to_none=True)
                backwards(m,objective(m,d.batch(1+i,'mixte'),True)[0])
                times.append(time.perf_counter()-t)
            timings[nt]=median(times[2:])
        print('Profilage sans mise à jour',timings,flush=True)
        threads=min(timings,key=timings.get)
        write_json(OUT/'cpu.json',dict(timings=timings,threads=threads))
    torch.set_num_threads(threads)
    cfg=dict(version='0.3.8',parent='D37',parent_sha=MODELS['D37'][-1],branch='D38',architecture=ARCH,
        params=count,chars=CHARS,classes=d.classes,intents=d.intents,plan=plan,batch=B,seed=SEED,threads=threads,
        train=sha(OUT/'train.json'),validation=sha(OUT/'val.json'),mix=MIX,aux=plan!='simple')
    last=path/'last.pt'
    state=dict(config=cfg,step=0,logs=[],checks=[],elapsed=0.,cpu=0.,best=-99.,selected=0,stop='')
    torch.manual_seed(SEED)
    if last.exists():
        cp=read(last)
        state=cp['state']
        if cfg!=state['config'] or cp['vocab']!=m.vocab or cp['scheduler']!=rates(state['step']):
            raise ValueError('Reprise incompatible')
        m.load_state_dict(cp['weights'])
        opt.load_state_dict(cp['optimizer'])
        torch.set_rng_state(cp['rng'])
        del cp
    if state['stop'] or state['step']>=end:return state
    if ledger.runs.get(plan,0)<state['step']:raise ValueError('Registre invalide')
    paused=[]
    signal.signal(signal.SIGINT,lambda *_:paused.append(1))
    rendre_pages()
    last_trim=time.perf_counter()
    start=time.perf_counter()
    clock=time.process_time()
    for step in range(state['step']+1,end+1):
        for retry in range(25):
            try:
                stats=guard()
                break
            except MemoryError:
                if not retry:
                    print('Attente RAM',psutil.virtual_memory().available,flush=True)
                    if time.perf_counter()-last_trim>45:
                        opt.zero_grad(set_to_none=True)
                        rendre_pages()
                        last_trim=time.perf_counter()
                if paused or (OUT/'pause.txt').exists():return None
                time.sleep(2)
        else:
            print('Pause RAM prolongée, sauvegarde.',flush=True)
            if state['step']:
                state['elapsed']+=time.perf_counter()-start
                state['cpu']+=time.process_time()-clock
                save(last,dict(state=state,weights=m.state_dict(),optimizer=opt.state_dict(),
                               rng=torch.get_rng_state(),scheduler=rates(state['step']),vocab=m.vocab,used=ledger.used))
                write_json(path/'journal.json',state)
            return None
        b=d.batch(step,plan)
        for g,lr in zip(opt.param_groups,rates(step)):g['lr']=lr
        opt.zero_grad(set_to_none=True)
        loss,nll=objective(m,b,cfg['aux'])
        if plan=='segments' and step%6==0:
            rng=random.Random(SEED+step)
            window=[]
            for _ in range(3):
                doc=rng.choice(d.docs)
                i=rng.randrange(len(doc)-65)
                window.append(doc[i:i+65].long())
            book=torch.stack(window)
            loss=loss+.55*F.cross_entropy(m(book[:,:-1]).transpose(1,2),book[:,1:])
            b[-2]['littérature']=192
            b=(*b[:-1],b[-1]+192)
        grad=backwards(m,loss)
        used=ledger.update(plan,opt)
        state['logs'].append(dict(step=step,total=used,loss=loss.item(),nll=nll,grad=grad,lr=rates(step),
                                  targets=dict(b[-2]),tokens=b[-1],**stats))
        state['step']=step
        if step%50==0:print(plan,step,used,round(nll,4),stats['free']//10**6,flush=True)
        pause=paused or (OUT/'pause.txt').exists()
        if step%150==0 or step in (10,end) or pause:
            if step%150==0 or step==end:
                v=validate(m,d,step)
                state['checks'].append(v)
                if v['score']>state['best']+.001:
                    state.update(best=v['score'],selected=step)
                if step-state['selected']>=900 or (len(state['checks'])>=3 and min(x['bpc'] for x in state['checks'][-3:])>3.1):
                    state['stop']='patience ou dérive littéraire'
            state['elapsed']+=time.perf_counter()-start
            state['cpu']+=time.process_time()-clock
            cp=dict(state=state,weights=m.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),
                    scheduler=rates(step),vocab=m.vocab,used=ledger.used)
            save(last,cp)
            if step==10:
                check=read(last)
                assert check['state']['step']==step and torch.equal(check['rng'],cp['rng'])
                del check
            if step==state['selected']:save(path/'best.pt',cp)
            write_json(path/'journal.json',state)
            if pause:return None
            if state['stop']:break
            start=time.perf_counter()
            clock=time.process_time()
    return state


def main(end):
    with Ledger(OUT).exclusive() as ledger:
        d=Data()
        scores={}
        for plan in ['simple','mixte','progression']:
            cpu=OUT/'cpu.json'
            state=run(d,plan,300,ledger,read_json(cpu)['threads'] if cpu.exists() else 0)
            if not state:return
            scores[plan]=max(v['score'] for v in state['checks'] if v['step']<=300)
        winner=max(scores,key=scores.get)
        write_json(OUT/'comparaison.json',dict(scores=scores,winner=winner))
        print('Suite',winner,flush=True)
        state=run(d,winner,end,ledger,read_json(cpu)['threads'])
        if state:print('Bilan',ledger.used,state['selected'],state['stop'],flush=True)
if __name__=='__main__':
    main(int(sys.argv[1]))
