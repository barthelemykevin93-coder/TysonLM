"""Évaluations figées. L'interface et les conversations de démonstration utilisent le même moteur."""
from collections import Counter
import json,sys,tempfile,time,math
from statistics import mean
from pathlib import Path
import torch
from chat033 import Engine,DEFAULTS
from evaluation035 import books,summary,outputs
from reveil.apprentissage import conditional_nll,weighted
from reveil.commun import OUT as OLD,read_json,write_json,sha
from reveil.parole import generate_many,WORD
from reveil.mesures import words,prompt
from reveil.memoire import TysonMemory
from reveil.contexte import build_prompt
from reveil.evaluer import evaluate,stats,PURE,AUG,condition
from .diagnostic import OUT,turns
from . import bench
from .entrainer import guard

FINAL=OUT/'final'
DEMOS={
    'A':['BONJOUR',"Comment tu t'appelles",'je vais bien et toi',"je m'appelle kevin et toi",'Comment je m’appelle ?'],
    'B':['Je suis en BTS.','Je révise mes cours de gestion.',"J'ai réussi mon examen !",'Merci Tyson.'],
    'C':["Mon prénom est Azélio.","Mon ami s'appelle Valen.",'Quel est mon prénom ?', 'Et le prénom de mon ami ?'],
    'D':["J'habite à Lyon.","Non, je voulais dire Brest.","Où est-ce que j'habite ?"],
    'E':['Quel est ton prénom ?', 'Tu te nommes comment au juste ?', 'Ton nom, tu me le rappelles ?', 'Et comment tu vas ?'],
    'F':['Quel est le contraire de rapide ?', "Que veut dire le mot avocat au tribunal ?",'Quel est l’infinitif de faisons ?'],
    'G':['Qui es-tu ?', 'Tu habites où ?', 'Qui est ta femme ?', 'Quel est ton travail ?']
}

def demos(e,o):
    result={}
    for k,qs in DEMOS.items():
        settings=dict(mode='augmente',profile='yasuke') if k=='G' else (AUG if k=='F' else PURE)
        hist=[]
        result[k]=[]
        for q in qs:
            p,cut,n,ctx=build_prompt(q,hist,o,settings)
            tokens=[]
            start=time.perf_counter()
            why=e.infer(p,o,tokens.append)
            text=''.join(tokens)
            result[k].append(dict(q=q,text=text,stop=why,options=o,prompt=p,sources=ctx['sources'],
                                  context=n,seconds=time.perf_counter()-start))
            hist.append(dict(message=q,answer=text,status='ok',extra=ctx))
        write_json(FINAL/'demo.json',result)


def aggregate(rows):
    n=len(rows)
    def rate(k):
        return sum(r[k] for r in rows)
    return dict(n=n,exact=rate('exact'),accepted=rate('accepted'),distinct=len({r['text'] for r in rows}),
           nll=sum(r['cost'] for r in rows)/sum(r['size'] for r in rows),retrieved=sum(bool(r['sources']) for r in rows),
           **summary(rows),internal=mean(1-len(set(t))/len(t) if t else 0
           for t in [[r['text'][i:i+4] for i in range(len(r['text'])-3)] for r in rows]),
           characters=mean(len(r['text']) for r in rows))


def disabled(model,prefixes):
    """Ablation à poids constants, jamais présentée comme une réponse de l'interface."""
    original=model.prepare
    def no_pointer(p):
        s=list(original(p))
        s[2]=torch.full_like(s[2],-100.)
        return tuple(s)
    model.prepare=no_pointer
    try:return generate_many(model,prefixes,80)
    finally:del model.prepare


def run_bench(e,o,aug):
    dst=FINAL/(e.name+('-aug' if aug else '-pur')+'.json')
    cases=list(bench.rows())
    assert sha(bench.PATH)==read_json(OUT/'selection.json')['test']
    done=read_json(dst) if dst.exists() else []
    if done and any(r['q']!=cases[i]['q'] or r['options']!=o for i,r in enumerate(done)):raise ValueError()
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        mem=TysonMemory(Path(td)/'test.sqlite3')
        for i in range(len(done),len(cases),14):
            guard()
            group=cases[i:i+14]
            ps=[]
            for j,r in enumerate(group):
                setting=dict(AUG,profile=r.get('profile','tyson')) if aug else PURE
                for key,value in r.get('notes',{}).items():
                    mem.write(i+j+1,'tyson',key,value)
                hist=turns(r['h'])
                for h in hist:h['extra']=dict(setting,profile=setting.get('profile','tyson'))
                p,cut,n,ctx=build_prompt(r['q'],hist,o,setting,mem,i+j+1)
                r.update(sources=ctx['sources'],prompt=p,options=o,used=n,cut=cut)
                ps.append(p)
            t=time.perf_counter()
            responses=generate_many(e.model,ps,80)
            dt=(time.perf_counter()-t)/len(group)
            nll=conditional_nll(e.model,ps,[r['a'] for r in group])
            s=e.model.prepare(ps)
            copy_cases=[]
            for j,(r,(a,why),(cost,size)) in enumerate(zip(group,responses,nll)):
                guess=e.model.intents[int(s[6][j].argmax())] if len(s)>6 and e.model.aux else None
                r.update(text=a,stop=why,exact=a==r['a'] and why=='fin',
                    accepted=a in [r['a'],*r['accept']] and why=='fin',cost=cost,size=size,
                    seconds=dt,guess=guess,gate=s[2][j].sigmoid().item())
                if r['a'].endswith('.') and r['a'][:-1] in WORD.findall(ps[j]):
                    copy_cases.append(r)
            if copy_cases and not aug:
                no=disabled(e.model,[r['prompt'] for r in copy_cases])
                for r,(a,stop) in zip(copy_cases,no):
                    r.update(without=a,without_exact=stop=='fin' and a==r['a'])
            done+=group
            write_json(dst,done)
    out=aggregate(done)
    cats={cat:aggregate([r for r in done if r['cat']==cat]) for cat in sorted(set(r['cat'] for r in done))}
    eligible=[r for r in done if 'without' in r]
    out['copy']=[len(eligible),sum(r['exact'] for r in eligible),sum(r['without_exact'] for r in eligible)]
    out['intents']=[sum(r['guess']==r['intent'] for r in done),sum(r['guess']!=None for r in done)]
    print(dst.name,out,flush=True)
    write_json(FINAL/(dst.stem+'-scores.json'),dict(global_stats=out,by=cats))


@torch.inference_mode()
def run(tasks):
    FINAL.mkdir(exist_ok=True)
    e=Engine()
    for task in tasks:
        name='D37' if task.startswith('D37') else 'D38'
        e.load(name)
        e.model.aux=read_json(OUT/'selection.json')['meta']['aux']
        o=dict(DEFAULTS,model=name,k=1,length=80)
        if task=='demo':demos(e,o)
        if task.startswith('D'):run_bench(e,o,task.endswith('aug'))
        if task=='historique':
            samples=outputs(e,dict(DEFAULTS,model=name))
            rows=[r for r in samples if r['options']['format']=='roles']
            write_json(FINAL/'historique.json',dict(samples=samples,chat=summary(rows)))
            write_json(FINAL/'contrastes.json',condition(e.model))
        if task=='livre':
            torch.set_num_threads(4)
            write_json(FINAL/'livre.json',books(e.model))
            torch.set_num_threads(2)
        if task in ('pur','augmente'):
            data=evaluate(e,o,PURE if task=='pur' else AUG,read_json(OLD/'tysonbench.json'),FINAL/(task+'.json'))
            metrics=stats(data)
            metrics['nll']=weighted(conditional_nll(e.model,[r['prompt'] for r in data],[r['a'] for r in data]))
            write_json(FINAL/(task+'-scores.json'),metrics)
            print(task,metrics,flush=True)
        print(task,'OK',flush=True)
if __name__=='__main__':run(sys.argv[1:])
