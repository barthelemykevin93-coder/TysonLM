"""Deux mises en route comparables et une seule suite, bornées par le registre v037."""
import argparse
from collections import Counter
import json
import math
import os
import signal
import time
import torch
import random

from chat033 import MODELS
from conversation034 import save, read
from corpus031 import CHARS
from modele035 import ARCH, count
from .commun import OUT, SEED, LIMIT, Budget, guard, read_json, write_json, backwards, sha
from .parole import TysonParole
from .apprentissage import Curriculum, loss_data, validate
from .controle import create

RANK = ('chat','bpc','lexical','global_score')
PARENT = {'D':3000,'D36':4600,'D36L':5800}
MAX_BRANCH = 4500


def rates(step):
    warm=min(1.,step/30)
    ratio=.22+.78*(1+math.cos(math.pi*min(step/MAX_BRANCH,1)))/2
    return [(.00018 if step<=250 else .000105)*warm*ratio,.005*warm*ratio]


def priority(r):
    # Score figé avant la première mise à jour. Plus bas est meilleur.
    talk=.35*r['nll']-1.6*r['agreement']-1.25*r['hits']/46-.50*r['association']
    return r | dict(chat=talk,global_score=talk+.08*r['lexical']+.55*r['bpc'])


def stop(checks):
    if len(checks)<5:
        return ''
    initial=read_json(OUT/'parents.json')[read_json(OUT/'profil_parole.json')['parent']]
    if min(c['bpc'] for c in checks[-3:])>initial['bpc']+.5:
        return 'trois dégradations littéraires importantes'
    if checks[-1]['step']>=1400:
        tail=checks[-1]['step']-1100
        old=[c for c in checks if c['step']<=tail]
        new=[c for c in checks if c['step']>tail]
        if old and all(min(c[k] for c in new)>=min(c[k] for c in old)-.008 for k in ('chat','global_score')):
            return 'plateau de validation sur 1 100 mises à jour'
    return ''


def setup(name,data,profile,threads):
    if name not in ('melange','progressif') or not 1<=threads<=8:
        raise ValueError('Expérience ou nombre de fils invalide')
    cfg=dict(version='0.3.7',strategy=name,parent=profile['parent'],parent_sha=MODELS[profile['parent']][-1],
             chars=CHARS,architecture=ARCH,classes=data.classes,seed=SEED,threads=threads,batch=22,
             train_sha=sha(OUT/'train.json'),validation_sha=sha(OUT/'validation.json'),warmup=30,
             peak_lr=[.00018,.005],decay=[.03,.01],betas=[.9,.98],clip=1.,max_branch=MAX_BRANCH,
             data_generator='random.Random(seed*100000 + step)',dropout=0.)
    m=create(data,cfg['parent'])
    torch.set_num_threads(threads)
    old=[p for k,p in m.named_parameters() if not k.startswith('condition.')]
    opt=torch.optim.AdamW([dict(params=old,weight_decay=.03),dict(params=m.condition.parameters(),weight_decay=.01)],
                          betas=(.9,.98),foreach=True)
    return cfg,m,opt


def restore(state,m,opt,cfg,ledger):
    if (cfg!=state['config'] or m.vocab!=state['vocab'] or ledger.used<state['used'] or
        ledger.runs.get(cfg['strategy'],0)<state['step'] or state['step']!=len(state['rows']) or
        state['scheduler']!=dict(step=state['step'],rates=rates(state['step'])) or
        state['sampler']['next_seed']!=SEED*100000+state['step']+1):
        raise ValueError('État de reprise incompatible.')
    m.load_state_dict(state.pop('weights'))
    opt.load_state_dict(state.pop('optimizer'))
    torch.set_rng_state(state.pop('rng'))
    state.pop('vocab')
    if not all(torch.isfinite(p).all() for p in m.parameters()):
        raise ArithmeticError('Poids non finis')
    if [g['lr'] for g in opt.param_groups]!=rates(state['step']):
        raise ValueError('Scheduler incompatible')
    if not all(torch.isfinite(d['exp_avg']).all() and torch.isfinite(d['exp_avg_sq']).all() and
               int(d['step'])<=state['step'] for d in opt.state.values()):
        raise ValueError('Optimiseur incompatible')
    return state


def run(name,goal,threads=0):
    if not 1<=goal<=MAX_BRANCH:
        raise ValueError('Plafond de branche')
    guard()
    folder=OUT/name
    folder.mkdir(exist_ok=True)
    profile=read_json(OUT/'profil_parole.json')
    threads=threads or profile['threads']
    torch.set_num_threads(threads)
    with Budget().exclusive() as ledger:
        data=Curriculum()
        cfg,m,opt=setup(name,data,profile,threads)
        latest=folder/'last.pt'
        if latest.exists():
            state=restore(read(latest),m,opt,cfg,ledger)
            if state['stop']:
                print('Expérience arrêtée',state['stop'])
                return
        else:
            if ledger.runs.get(name):
                raise ValueError('Réservation sans état local, vérifier la reprise')
            state=dict(config=cfg,step=0,used=ledger.used,rows=[],checks=[],best={},wall=0.,cpu=0.,stop='')
        if goal-state['step']>LIMIT-ledger.used:
            raise ValueError(f'Budget insuffisant. Il reste {LIMIT-ledger.used} étapes.')
        stopping=[]
        def ask_stop(*_):
            stopping.append(True)
        signal.signal(signal.SIGINT,ask_stop)
        m.train()
        print(name, count(m),threads,'fils, départ',state['step'],'objectif',goal,'registre',ledger.runs,flush=True)
        start=time.perf_counter()
        clock=time.process_time()
        for step in range(state['step']+1,goal+1):
            try:
                res=guard()
            except (MemoryError,OSError) as exc:
                print(exc,'Reprise depuis le dernier fichier atomique',flush=True)
                break
            before=time.perf_counter()
            batch=data.draw(step,name,small=res['free_mb']<1550,batch_size=cfg['batch'])
            for g,lr in zip(opt.param_groups,rates(step)):
                g['lr']=lr
            opt.zero_grad(set_to_none=True)
            loss,details=loss_data(m,batch)
            if step>250 and not batch['book']:
                # La validation a mesuré un oubli littéraire dans les deux essais initiaux.
                # Sous-lot indépendant accumulé AVANT la même mise à jour AdamW.
                replay=data.book(step,random.Random(37000000+step),True)
                replay_loss,_=loss_data(m,replay)
                details['replay']=float(replay_loss.detach())
                loss=loss+.60*replay_loss
                batch['used'].update(replay['used'])
                batch['tokens']+=replay['tokens']
                batch['useful']+=replay['useful']
                state['adaptation']=dict(start=251,base_lr=.000105,replay_weight=.6,seed_offset=37000000)
            grad=backwards(m,loss)
            state['used']=ledger.update(name,opt)
            state['step']=step
            state['global_step']=PARENT[cfg['parent']]+step
            state['scheduler']=dict(step=step,rates=rates(step))
            state['sampler']=dict(next_seed=SEED*100000+step+1)
            state['rows'].append(dict(step=step,mission=ledger.used,loss=loss.item(),grad=grad,
                 lr=rates(step),seconds=time.perf_counter()-before,book=batch['book'],mix=batch['used'],
                 tokens=batch['tokens'],targets=batch['useful'],shape=list(batch['x'].shape),**details,**res))
            if step%25==0:
                print('Pas',step,'réservés',ledger.used,'coût',round(loss.item(),3),
                      'RAM libre',res['free_mb'],'Mo',flush=True)
            if step in (10,50,goal) or step%100==0 or stopping or (folder/'pause.txt').exists():
                result=priority(validate(m,data))
                result.update(step=step,mission=ledger.used)
                state['checks'].append(result)
                state['stop']=stop(state['checks'])
                changed=[]
                for k in RANK:
                    if result[k]<state['best'].get(k,{'score':math.inf})['score']:
                        state['best'][k]=dict(step=step,score=result[k])
                        changed.append(k)
                state['wall']+=time.perf_counter()-start
                state['cpu']+=time.process_time()-clock
                start=time.perf_counter()
                clock=time.process_time()
                print('Validation',step,{k:round(v,5) for k,v in result.items() if k!='rows'},
                      'amélioration',changed,flush=True)
                full=state | dict(weights=m.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),
                                  vocab=m.vocab)
                save(latest,full)
                for k in changed:
                    save(folder/(k+'.pt'),full)
                if step==250:
                    save(folder/'comparaison.pt',full)
                write_json(folder/'history.json',state)
                if stopping or state['stop'] or (folder/'pause.txt').exists():
                    print(state['stop'] or 'Pause demandée',flush=True)
                    break


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('strategy',choices=['melange','progressif'])
    p.add_argument('target',type=int,help='étape cible absolue dans cette trajectoire')
    p.add_argument('--threads',type=int,default=0)
    args=p.parse_args()
    run(args.strategy,args.target,args.threads)
