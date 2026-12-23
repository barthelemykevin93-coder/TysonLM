"""Validation réservée. Aucune entrée dans les lots de l'Academy."""
from .academy import *
TEST=[
 ('mot','Au beau milieu de la biblioth','èque','aike'),
 ('orthographe','La rivière descend de la mont','agne','aigne'),
 ('accord','Ces longues routes sont encore blanc','hes','s'),
 ('conjugaison','Nous travers','ons','ent'),
 ('phrase','Le marin posa sa main sur la ','barre.','barre les'),
 ('ponctuation','Où dort le vieux capitaine','? ', ',,'),
 ('paragraphe','La lampe faiblit. La chambre devint',' sombre.',' lumineux.'),
 ('dialogue','— Où est ta sœur ?\n— Elle',' arrive.',' arrivent.')]
def evaluate(model,data,large=False):
    import torch
    from tysonlibrary.entrainer import evaluate as literature
    from tysonlibrary.benchmark import generate
    from reveil.lexique import known
    model.eval()
    stats,_=literature(model,data.evaluation('validation',160 if large else 32))
    stats['perplexite']=math.exp(stats['loss'])
    def cost(q,a):
        ids=list(tokenize(q+a))
        start=len(tokenize(q))-1
        x=torch.tensor([ids])
        return torch.nn.functional.cross_entropy(model(x[:,:-1])[0,start:],x[0,start+1:]).item()
    with torch.inference_mode():
        scores={k:[cost(q,a),cost(q,b)] for k,q,a,b in TEST}
    stats['contrastes']=scores
    stats['choix']=sum(a<b for a,b in scores.values())
    stats['accords']=sum(scores[k][0]<scores[k][1] for k in ('accord','conjugaison'))
    rows=[]
    from benchmark03 import distribution
    for i,prompt in enumerate(['Dans la cour du moulin,','— Qui frappe à cette heure ?\n—']):
        for t,k in ([(.78,24),(.95,40)] if large else [(.78,24)]):
            rng=torch.Generator().manual_seed(502+i)
            ids=list(tokenize(prompt))
            raw=''
            with torch.inference_mode():
                for j in range(90 if large else 56):
                    prob=distribution(model(torch.tensor([ids]))[0,-1],t,k,.94)
                    v=int(torch.multinomial(prob,1,generator=rng))
                    if not v:break
                    ids.append(v)
                    raw+=CHARS[v]
            rows.append(dict(prompt=prompt,seed=502+i,temp=t,k=k,p=.94,raw=raw))
    words=[w for r in rows for w in re.findall(r'[^\W\d_]+',r['raw'].lower())]
    n=max(1,len(words))
    with closing(lex.connect(lex.DB)) as db:
        forms=sum(bool(db.execute('select 1 from forms where k=?',(w,)).fetchone()) for w in words)
    ends=sum(len(re.findall('[.!?…]',r['raw'])) for r in rows)
    stats.update(generations=rows,lexique=sum(map(known,words))/n,formes=forms/n,
        ponctuation=ends,frontieres=sum(r['raw'].rstrip().endswith(('.','!','?','…')) for r in rows)/len(rows),
        longueur=len(words)/ends if ends else None,diversite=len(set(words))/n,
        repetition=sum(a==b for a,b in zip(words,words[1:]))/n)
    stats['inconnus']=1-stats['lexique']
    stats['linguistique']=.6*stats['lexique']+.3*stats['choix']/8+.1*stats['frontieres']-stats['repetition']
    stats['equilibre']=stats['linguistique']-.5*stats['bpc']
    return stats

def adapt(state,metrics,config):
    old=state['metrics']
    decisions=[]
    delta=config['gain']
    if metrics['equilibre']>old['equilibre']+delta:
        state['flat']=0
        if state['mode']=='Curriculum' and metrics['bpc']<=old['bpc']+.02 and metrics['choix']>=5 and metrics['lexique']>=.7:
            state['level']=min(5,state['level']+1)
            decisions.append('niveau '+str(state['level']))
    else:state['flat']+=1
    if state['flat']==config['patience']:
        state['factor']=max(.25,state['factor']*.7)
        decisions.append('taux réduit')
    mix=(config['levels'][state['level']-1] if state['mode']=='Curriculum' else config['modes'][state['mode']]).copy()
    if metrics['bpc']>old['bpc']+.03:
        i=max(range(1,4),key=mix.__getitem__)
        shift=min(10,mix[i])
        mix[0]+=shift
        mix[i]-=shift
        decisions.append('renfort littéraire')
    elif metrics['inconnus']>old['inconnus']+.06 or metrics['repetition']>.1:
        mix[0]-=min(8,mix[0])
        mix[2]+=100-sum(mix)
        decisions.append('renfort lexical')
    state.update(metrics=metrics,mix=mix)
    return decisions
