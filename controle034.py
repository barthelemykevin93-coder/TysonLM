"""Mesure des réponses de référence, et contrôle par permutation des sollicitations."""
import conversation034 as c
e,docs,rows=c.init()
def permutation(records):
    prompts=[x[:n+1] for x,y,n in records]
    return [c.pair(e.codec,e.codec.decode(p),e.codec.decode(y[n:-1])) for p,(x,y,n) in zip(prompts[1:]+prompts[:1],records)]
results={}
for name in ['C','C34']:
    e.load(name)
    results[name]={s:c.score(e.model,r) for s,r in rows.items()}
    results[name]['permutation']=c.score(e.model,permutation(rows['test']))
print(results)
c.write('controle.json',results)
