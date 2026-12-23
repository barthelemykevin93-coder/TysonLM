"""Premier affinage littéraire du tronc causal D, indépendant des branches de dialogue."""
import argparse
import gc
import math
import time
from contextlib import closing
from pathlib import Path
import torch
import torch.nn.functional as F

from chat033 import Engine, MODELS
from conversation034 import save, read
from modele035 import ARCH, TysonD, count
from reveil.commun import Budget, backwards, guard
from .acquerir import ROOT, digest, write
from .recherche import connect
from .traiter import CHARS, TOK
from .echantillons import Samples, SEED, AUX, WIDTH, coverage

FOLDER = ROOT/'datasets/essai'
LAST = FOLDER/'dernier.pt'
BEST = FOLDER/'meilleur.pt'
PLAN = dict(seed=SEED,context=WIDTH,threads=4,lr=0.00003,warmup=12,weight_decay=.01,
            interval=40,patience=4,min_delta_bpc=.0005,validation=160,clip=1.,tokenizer=TOK,
            draw='6 prose, 1 théâtre, 1 social et 1 ou 2 langue. CE causale, padding ignoré.')
DRAFT = ROOT.parent/'runs/v038/segments/best.pt'


def base_model(name):
    """Charger uniquement les poids employés par forward() littéraire."""
    if name=='D38-segments':
        checkpoint=read(DRAFT)
        cfg=checkpoint['state']['config']
        if (cfg['architecture']!=ARCH or cfg['chars']!=CHARS or cfg['parent_sha']!=MODELS['D37'][-1]
                or cfg['branch']!='D38'):
            raise ValueError('Brouillon incompatible')
        weights=checkpoint['weights']
        source=digest(DRAFT)
    else:
        engine=Engine()
        engine.load(name)
        weights=engine.model.state_dict()
        source=MODELS[name][-1]
    torch.set_num_threads(PLAN['threads'])
    model=TysonD()
    model.load_state_dict({k:v for k,v in weights.items() if not k.startswith('condition.')},strict=True)
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ArithmeticError('Poids non finis')
    return model,source


def batch(samples):
    ids=[list(data) for data,_ in samples]
    size=max(map(len,ids))-1
    x=torch.tensor([v[:-1]+[0]*(size+1-len(v)) for v in ids])
    y=torch.tensor([v[1:]+[-100]*(size+1-len(v)) for v in ids])
    return x,y


@torch.inference_mode()
def evaluate(model,samples):
    model.eval()
    losses=[]
    for start in range(0,len(samples),8):
        x,y=batch(samples[start:start+8])
        nll=F.cross_entropy(model(x).transpose(1,2),y,reduction='none')
        losses.extend((nll.sum(1)/(y!=-100).sum(1)).tolist())
    mean=sum(losses)/len(losses)
    if not math.isfinite(mean):raise ArithmeticError('Validation non finie')
    return dict(loss=mean,bpc=mean/math.log(2),windows=len(losses)),losses


def rate(n):
    return PLAN['lr']*min(n/PLAN['warmup'],(240/max(240,n))**.5)


def resume(ckpt):
    if (ckpt['plan']!=PLAN or ckpt['chars']!=CHARS or ckpt['architecture']!=ARCH or
        ckpt['aux']!=digest(AUX) or ckpt['scheduler']!=rate(ckpt['step']+1)):
        raise ValueError('Paramètres de reprise incompatibles')
    model=TysonD()
    model.load_state_dict(ckpt['weights'],strict=True)
    opt=torch.optim.AdamW(model.parameters(),lr=PLAN['lr'])
    opt.load_state_dict(ckpt['optimizer'])
    if any(int(s['step'])!=ckpt['step'] for s in opt.state.values()):
        raise ValueError('Étape AdamW incohérente')
    torch.set_rng_state(ckpt['rng'])
    return model,opt


def run(target):
    if not 1<=target<=5000:
        raise ValueError('Cible absolue hors budget')
    torch.set_num_threads(PLAN['threads'])
    torch.manual_seed(SEED)
    with Budget(FOLDER).exclusive() as ledger,closing(connect()) as db:
        guard()
        if LAST.exists():
            ck=read(LAST)
            data=Samples(db,ck['catalog'])
            model,opt=resume(ck)
            state=ck['state']
            if ck['step']>ledger.used:raise ValueError('Compteur incohérent')
            del ck
        else:
            if ledger.used:raise ValueError('Compteur présent sans dernier checkpoint')
            data=Samples(db)
            val=data.evaluation('validation',PLAN['validation'])
            candidates={}
            for name in ['D36L','D37']+(['D38-segments'] if DRAFT.exists() else []):
                guard()
                model,source=base_model(name)
                candidates[name]=dict(**evaluate(model,val)[0],sha256=source)
                print(name,candidates[name],flush=True)
                del model
                gc.collect()
            name=min(candidates,key=lambda k:candidates[k]['bpc'])
            model,source=base_model(name)
            opt=torch.optim.AdamW(model.parameters(),lr=PLAN['lr'],weight_decay=PLAN['weight_decay'])
            state=dict(parent=name,candidates=candidates,logs=[],spans=[],checks=[],elapsed=0.,cpu=0.,
                       step=0,selected=0,best=candidates[name]['bpc'],stale=0,peak=0,minimum_free_mb=99999)
        val=data.evaluation('validation',PLAN['validation'])
        print('Départ',state['parent'],state['step'],'budget utilisé',ledger.used,flush=True)
        if state['step']>=target or state['stale']>=PLAN['patience']:
            return
        clock,cpu=time.perf_counter(),time.process_time()
        elapsed0,cpu0=state['elapsed'],state['cpu']

        def checkpoint(improved=False):
            state.update(elapsed=elapsed0+time.perf_counter()-clock,cpu=cpu0+time.process_time()-cpu)
            obj=dict(plan=PLAN,chars=CHARS,architecture=ARCH,params=count(model),aux=digest(AUX),
                     step=state['step'],state=state,weights=model.state_dict(),optimizer=opt.state_dict(),
                     rng=torch.get_rng_state(),scheduler=rate(state['step']+1),catalog=data.catalog,used=ledger.used)
            if improved:save(BEST,obj)
            save(LAST,obj)
            stats=coverage(state['spans'])
            report={k:v for k,v in state.items() if k!='spans'}
            report.update(used=ledger.used,plan=PLAN,params=count(model),**stats)
            write(ROOT/'reports/apprentissage.json',report)

        if not state['step']:checkpoint(True)
        try:
            for n in range(state['step']+1,target+1):
                if (ROOT/'pause.txt').exists() or ledger.used>=5000:
                    checkpoint()
                    return
                ram=guard()
                state['minimum_free_mb']=min(state['minimum_free_mb'],ram['free_mb'])
                state['peak']=max(state['peak'],ram['peak'])
                samples=data.training(n)
                x,y=batch(samples)
                model.train()
                opt.zero_grad(set_to_none=True)
                opt.param_groups[0]['lr']=rate(n)
                cost=F.cross_entropy(model(x).transpose(1,2),y)
                grad=backwards(model,cost)
                ledger.update('alexandria',opt)
                state['step']=n
                state['spans'].extend(s for _,s in samples)
                state['logs'].append(dict(step=n,loss=cost.item(),grad=grad,lr=rate(n),
                                          tokens=int((y!=-100).sum()),rss=ram['rss']))
                if n%PLAN['interval']==0 or n==target:
                    metrics=evaluate(model,val)[0]
                    state['checks'].append(dict(step=n,**metrics))
                    gain=state['best']-metrics['bpc']
                    state['stale']=0 if gain>=PLAN['min_delta_bpc'] else state['stale']+1
                    if gain>0:
                        state.update(best=metrics['bpc'],selected=n)
                    checkpoint(gain>0)
                    print(n,metrics,'retenu',state['selected'],round(state['elapsed'],1),'s',flush=True)
                    if state['stale']>=PLAN['patience']:break
        except (MemoryError, KeyboardInterrupt, ArithmeticError, OSError):
            # Une interruption peut arriver au milieu d'AdamW. Repartir du dernier état complet.
            print('Arrêt protégé. Les pas réservés restent décomptés.',flush=True)
            raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cible',type=int,required=True,help='Étape absolue, essais compris')
    run(parser.parse_args().cible)
