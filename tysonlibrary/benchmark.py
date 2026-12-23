"""TysonBench Literature. Un test final apparié, aucune sélection sur les résultats."""
from collections import defaultdict
from contextlib import closing
import json
import math
import re
import statistics
import time
import torch

from benchmark03 import distribution
from reveil.lexique import known
from .entrainer import (BEST,LAST,ROOT,PLAN,SEED,CHARS,read,base_model,guard,connect,
                        Samples,evaluate,write,digest,coverage)
from .traiter import WORD, tokenize, author_key, resources
from .echantillons import WIDTH

PROMPTS = [
    ('description','Au bord du canal, les premières lumières'),
    ('dialogue','— Tu connaissais donc mon père ? demanda la jeune femme.\n—'),
    ('continuité','Le gardien referma la grille. Une seconde clé brillait encore dans sa main.'),
    ('émotion','Elle reconnut son écriture sur la dernière enveloppe et'),
    ('action','Comme le pont commençait à céder, le cavalier'),
    ('narration','Je revins au village dix ans plus tard.'),
]
OPTIONS = dict(temperature=.78,k=24,p=.94,length=120)
SEEDS = [SEED,SEED+1]


@torch.inference_mode()
def generate(model,prompt,seed):
    rng=torch.Generator().manual_seed(seed)
    ids=list(tokenize(prompt))
    n=len(ids)
    stop='limite'
    start=time.perf_counter()
    for _ in range(OPTIONS['length']):
        logits=model(torch.tensor([ids[-model.context:]]))[0,-1]
        prob=distribution(logits,OPTIONS['temperature'],OPTIONS['k'],OPTIONS['p'])
        i=int(torch.multinomial(prob,1,generator=rng))
        ids.append(i)
        if i==0:
            stop='fin'
            break
    seconds=time.perf_counter()-start
    raw=''.join(CHARS[i] for i in ids[n:])
    words=WORD.findall(raw.lower())
    triples=list(zip(words,words[1:],words[2:]))
    return dict(prompt=prompt,seed=seed,raw=raw,tokens=len(ids)-n,seconds=seconds,stop=stop,
                words=len(words),known=sum(known(w) for w in words),
                punctuation=len(re.findall(r'[.!?…]',raw)),
                distinct=len(set(words)),triples=len(triples),repeated=len(triples)-len(set(triples)))


def results(rows):
    def total(k):return sum(r[k] for r in rows)
    return dict(lexicon_fraction=total('known')/max(1,total('words')),
                diversity=total('distinct')/max(1,total('words')),
                repeated_trigrams=total('repeated')/max(1,total('triples')),
                punctuation=total('punctuation'),words=total('words'),
                tokens_s=total('tokens')/total('seconds'))


def run():
    start=time.perf_counter()
    guard()
    torch.set_num_threads(PLAN['threads'])
    last=read(LAST)
    state=last['state']
    seen=coverage(state['spans'])
    used=last['used']
    del last
    best=read(BEST)
    if state['selected']!=best['step'] or best['plan']!=PLAN:
        raise ValueError('Meilleur checkpoint incohérent')
    model,checksum=base_model(state['parent'])
    if checksum!=state['candidates'][state['parent']]['sha256']:
        raise ValueError('Parent altéré')
    with closing(connect()) as db:
        data=Samples(db,best['catalog'])
        test=data.evaluation('test',512)
        val=data.evaluation('validation',PLAN['validation'])
        ids=set(span[1] for _,span in test)
        val_ids=set(span[1] for _,span in val)
        train_ids={x[1] for x in state['spans']}
        if ids & (train_ids|val_ids) or train_ids & val_ids:
            raise ValueError('Fuite entre les ensembles')
        authors={uid:author_key(a) for uid,a in db.execute('SELECT id,author FROM library') if uid in ids}
        total=sum(n for k in ('prose','theatre') for _,n in data.groups[k])
    report=dict(name='TysonBench Literature',test_tokens=len(test)*WIDTH,
                works=len(ids),authors=len(set(authors.values())),options=OPTIONS,seeds=SEEDS,
                digest=digest(BEST),parent=state['parent'],best_step=best['step'],last_step=state['step'],
                budget_used=used,validation_candidates=state['candidates'],test_spans=[s for _,s in test],
                train_tokens_available=total,coverage=seen['unique_library']/total,seen=seen,
                training_tokens_s=seen['total']/state['elapsed'],
                one_pass_hours=total*state['elapsed']/(seen['targets']['theatre']+seen['targets']['prose'])/3600,
                training_seconds=state['elapsed'],training_peak_mib=state['peak'])
    losses={}
    for name in ['avant','apres']:
        if name=='apres':model.load_state_dict(best['weights'],strict=True)
        guard()
        validation=evaluate(model,val)[0]
        if name=='apres' and abs(validation['bpc']-state['best'])>1e-5:
            raise ValueError('Score de validation non reproduit')
        test_metrics,losses[name]=evaluate(model,test)
        torch.set_num_threads(2)
        generations=[dict(task=kind,**generate(model,prompt,seed)) for kind,prompt in PROMPTS for seed in SEEDS]
        torch.set_num_threads(PLAN['threads'])
        report[name]=dict(validation=validation,test=test_metrics,automatic=results(generations),raw=generations)
        print(name,validation,test_metrics,report[name]['automatic'],flush=True)
    by_author=defaultdict(list)
    for (_,span),a,b in zip(test,losses['avant'],losses['apres']):
        by_author[authors[span[1]]].append((b-a)/math.log(2))
    report['delta_bpc_by_author']={k:statistics.mean(v) for k,v in by_author.items()}
    report['improved_authors']=sum(d<0 for d in report['delta_bpc_by_author'].values())
    report['seconds']=time.perf_counter()-start
    report['peak']=resources()['peak']
    print('Auteurs en progrès',report['improved_authors'],'sur',len(by_author),flush=True)
    write(ROOT/'reports/tysonbench.json',report)


if __name__=='__main__':
    run()
