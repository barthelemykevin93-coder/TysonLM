"""Rapport autonome, assemblé exclusivement depuis les sorties enregistrées."""
from collections import Counter
import json
from pathlib import Path
from statistics import mean

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/v037'
FINAL=OUT/'final'


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return read(FINAL/(path+'.json'))


def tally(run):
    records=run.get('rows',run.get('log'))
    return dict(steps=len(records),tokens=sum(r.get('tokens',0) for r in records),
                targets=sum(r['targets'] for r in records),peak=max(r['peak'] for r in records),
                seconds=run.get('wall',sum(r['seconds'] for r in records)),free=min(r['free_mb'] for r in records),
                cpu=run.get('cpu'),train_dt=mean(r['seconds'] for r in records))


def test_metrics(data,train):
    return dict(verbatim=sum(r['text'] in train for r in data),
                unique=len(set(r['text'] for r in data)),
                exact=sum(r['text']==r['a'] and r['stop']=='fin' for r in data),
                grammar=sum(r['text']==r['a'] and r['stop']=='fin' for r in data if r['category']=='lexique'))


def payload():
    main=read(OUT/'melange/history.json')
    alt=read(OUT/'progressif/history.json')
    diag=read(OUT/'memo20/results.json')
    selection=read(OUT/'selection.json')
    raw=[('avant','D 0.3.6 · Équilibre'),('pur','D 0.3.7 · Pur'),
         ('augmente_v2','D 0.3.7 · Augmenté'),('guide_v2','D 0.3.7 · Guidé')]
    train={r['a'] for r in read(OUT/'train.json')}
    totals={}
    comparisons={}
    for k,n in raw:
        items=rows(k)
        stats=rows(k+'_stats')
        metrics=test_metrics(items,train)
        if len(items)!=100 or metrics['exact']!=stats['exact']:
            raise ValueError('Score incohérent '+k)
        totals[n]=stats|metrics
        comparisons[n]=items
    a,b,c,d=comparisons.values()
    for x,y,z,t in zip(a,b,c,d,strict=True):
        assert x['q']==y['q']==z['q']==t['q']
        assert x['prompt']==y['prompt'] and z['prompt']==t['prompt'] and z['prompt'].endswith(y['prompt'])
    qrs={n:dict(exact=sum(r['exact'] for r in data if r['memory']),
                retrieved=sum(bool(r['sources']) for r in data if r['memory']),
                lex_exact=sum(r['exact'] for r in data if r['category']=='lexique'),
                lex_fold=sum(r['text'].casefold()==r['a'].casefold() for r in data if r['category']=='lexique'))
        for n,data in comparisons.items()}
    models={n:read(ROOT/'runs/v036'/(n+'.json')) for n in ('D','D36','D36L')}
    name='D37'
    models[name]=rows('historique')|dict(literature=rows('livre'))
    hist={n:[r for r in m['samples'] if r['options']['format']=='roles'] for n,m in models.items()}
    narrative={n:[r for r in m['samples'] if r['options']['format']=='suite'] for n,m in models.items()}
    assert all(len(r)==30 for r in hist.values())
    categories=sorted(set(r['category'] for r in b))
    percat={k:[sum(r['exact'] for r in t if r['category']==k) for t in (a,b,c,d)] for k in categories}
    mix=Counter()
    for r in main['rows']:
        mix.update(r['mix'])
    current=selection['meta']['step']
    checkpoint=next(c for c in main['checks'] if c['step']==current)
    reports={n:tally(r) for n,r in [('Mémorisation',diag),('Progressif',alt),('Mélange',main)]}
    reports['Dont modèle retenu']=tally(dict(rows=main['rows'][:current]))
    training=[[k+len(chunk),mean(r['loss'] for r in chunk)] for k in range(0,len(main['rows']),25)
               if (chunk:=main['rows'][k:k+25])]
    checks=[{k:v for k,v in c.items() if k!='rows'} for c in main['checks']]
    lex=read(OUT/'lexique.json')
    corp=read(OUT/'corpus.json')
    d=dict(raw=comparisons,historique=hist,litterature=narrative,fiction={'Tyson Yasuke':rows('personnage')})
    testfile=OUT/'tests.txt'
    tests=testfile.read_text(encoding='utf-8-sig',errors='replace') if testfile.exists() else ''
    return dict(selection=selection,datasets=d,stats=totals,percat=percat,ablation=qrs,
        checks=checks,compare=[r for r in alt['checks'] if r['step']==250][0]['global_score'],
        training=training,results=reports,best=main['best'],mix=mix,
        validation=checkpoint['rows'],contrast=rows('contrastes'),lex=lex,corp=corp,
        steps=sum(selection['consumed'].values()),demo=rows('demo'),memo=diag['checks'][-1],
        tokens=read(OUT/'tokens.json'),history={n:dict(chat=m['chat'],book=m['literature']) for n,m in models.items()},
        testlog=tests[-260:] if 'OK' in tests else 'Voir runs/v037/tests.txt pour le journal de recette.')


if __name__=='__main__':
    data=payload()
    tpl=Path(__file__).with_name('bilan.html').read_text(encoding='utf8')
    packed=json.dumps(data,ensure_ascii=False,allow_nan=False).replace('<',r'\u003c')
    path=ROOT/'rapports/V037.html'
    path.write_text(tpl.replace('__DATA__',packed),encoding='utf8')
    print(path,path.stat().st_size,data['results'],data['mix'],data['ablation'],data['percat'])
