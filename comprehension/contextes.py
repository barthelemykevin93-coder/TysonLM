"""Ablation de l'historique, des erreurs accumulées et du guidage, sans sélection sur le test."""
import torch
from chat033 import Engine,DEFAULTS,prompt_for
from reveil.parole import generate_many
from reveil.commun import read_json,write_json
from reveil.mesures import words,prompt,agreement
from reveil.memorisation import ITEMS
from .diagnostic import OUT,turns
from .evaluer import FINAL

@torch.inference_mode()
def run():
    e=Engine()
    for model in ['D37','D38']:
        e.load(model)
        opts=dict(DEFAULTS,model=model,k=1,length=80)
        records=[r for r in read_json(OUT/'val.json') if r['h']]
        ps={}
        for r in records:
            q=r['q']
            history=r['h']
            def select(t):
                return len(set(words(q))&set(words(t[0])))
            picked=max(history[::-1],key=select)
            full=turns(history)
            for key,rows in [('brut',full),('récent',full[-1:]),('sélection',turns([picked])),
                             ('sans',[]),('utilisateur',turns([(m,'…') for m,a in history]))]:
                ps.setdefault(key,[]).append(prompt_for(q,rows,opts)[0])
            ps.setdefault('structuré',[]).append(r['prefix'])
            previous=[]
            for msg,_ in history:
                p=prompt_for(msg,previous,opts)[0]
                a=generate_many(e.model,[p],80)[0][0]
                previous+=turns([(msg,a)])
            ps.setdefault('boucle',[]).append(prompt_for(q,previous,opts)[0])
        out={}
        for key,prefixes in ps.items():
            raw=generate_many(e.model,prefixes,80)
            pairs=[dict(prompt=p,a=r['a'],text=t,stop=s,exact=t==r['a'] and s=='fin')
                   for p,r,(t,s) in zip(prefixes,records,raw)]
            out[key]=dict(exact=sum(r['exact'] for r in pairs),n=len(pairs),pairs=pairs)
        raw=generate_many(e.model,[prompt(q) for _,q,a in ITEMS],80)
        pairs=[dict(q=q,text=t,stop=s,a=a,overlap=agreement(t,a),exact=t==a and s=='fin') for (_,q,a),(t,s) in zip(ITEMS,raw)]
        out['reformulations']=dict(exact=sum(r['exact'] for r in pairs),n=len(pairs),pairs=pairs)
        write_json(FINAL/(model+'-contexte.json'),out)
        print(model,{k:(v['exact'],v['n']) for k,v in out.items()},flush=True)
if __name__=='__main__':run()
