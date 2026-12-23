"""Assemble le rapport en lecture seule à partir des mesures gelées."""
import json,sys
from pathlib import Path
from statistics import mean
R=Path(__file__).resolve().parents[1]
OUT=R/'runs/v038'
F=OUT/'final'
def load(p):return json.loads(p.read_bytes())
def main():
    selection=load(OUT/'selection.json')
    runs={}
    stats=[]
    for stem,label in [('D37-pur','D37 pur'),('D38-pur','D38 pur'),('D37-aug','D37 augmenté'),('D38-aug','D38 augmenté')]:
        runs[label]=load(F/(stem+'.json'))
        stats.append(dict(mode=label,**load(F/(stem+'-scores.json'))['global_stats']))
    meta=selection['meta']
    tests=[]
    for filename in ['initial','recheck','tests']:
        file=OUT/(filename+'.txt')
        if file.exists():tests.append(filename+' · '+' '.join(file.read_text(encoding='utf-8-sig').splitlines()[-3:]))
    grade=load(F/'lecture.json')
    assert len(grade['verdict'])==30 and all(x in [0,1] for x in grade['verdict'])
    payload=dict(meta=meta,budget=load(OUT/'budget.json'),corpus=load(OUT/'corpus.json'),
        journal=load(OUT/meta['plan']/'journal.json'),tests='\n'.join(tests),comparaison=load(OUT/'comparaison.json'),
        stats=stats,runs=runs,books=dict(avant=load(R/'runs/v037/final/livre.json')['bpc'],apres=load(F/'livre.json')['bpc']),
        hist=dict(avant=3,apres=sum(grade['verdict'])),demo=load(F/'demo.json'))
    template=Path(__file__).with_name('bilan.html').read_text(encoding='utf8')
    data=json.dumps(payload,ensure_ascii=False,allow_nan=False).replace('<',r'\u003c')
    (R/'rapports/V038.html').write_text(template.replace('__DATA__',data),encoding='utf8')
    print(len(data),payload['hist'],payload['books'])
if __name__=='__main__':main()
