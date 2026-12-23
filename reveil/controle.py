"""Tests de structure et profil sur les vrais lots sans appel de l'optimiseur."""
from statistics import median
import torch
from time import perf_counter
from .apprentissage import *
from .commun import backwards
from modele035 import count
from .parole import CONTROL


def create(data,name):
    torch.manual_seed(SEED)
    engine=Engine()
    engine.load(name)
    m=TysonParole(data.vocab,data.classes)
    missing,unexpected=m.load_state_dict(engine.model.state_dict(),strict=False)
    assert not unexpected and all(k.startswith('condition.') for k in missing)
    assert count(m)-count(m.condition)==count(engine.model)==2969423
    return m


def baseline(data):
    engine=Engine()
    torch.set_num_threads(4)
    base={}
    for name in ['D36','D36L','D']:
        engine.load(name)
        base[name]=validate(engine.model,data)
        print(name,{k:v for k,v in base[name].items() if k!='rows'},flush=True)
    write_json(OUT/'parents.json',base)
    return min(base,key=lambda k:base[k]['global_score'])


def check_model(m,data):
    b=data.supervised([0,31,53,next(i for i,s in enumerate(data.slots) if s>=0)])
    x,y=b['x'],b['y']
    assert (x[:,0]==CHARS.index(' ')).all()
    for i,r in enumerate(b['indices']):
        expected=project(data.rows[r]['a'])+'\t'
        assert codec().decode(y[i][y[i]!=-100])==expected
        assert torch.equal(x[i,1:len(expected)],y[i,:len(expected)-1])
    state=m.condition(b['features'])
    logits=m.dialogue(x,state)
    assert torch.allclose(logits.exp().sum(-1),torch.ones_like(y).float(),atol=1e-5)
    changed=x.clone()
    changed[:,6:]=CHARS.index('z')
    assert torch.allclose(m.dialogue(changed,state)[:,:6],logits[:,:6],atol=1e-5)
    cost,aux=loss_data(m,b)
    norm=backwards(m,cost)
    for layer in (m.token.weight,m.head.weight,m.condition.gate.weight,m.condition.code.weight,
                  m.condition.ptr.weight,m.condition.bag.weight,m.condition.tail):
        assert torch.isfinite(layer.grad).all() and layer.grad.abs().max().item()>0
    print('Masque, gradients et causalité',float(cost.detach()),norm,aux,flush=True)


def profile():
    guard()
    data=Curriculum()
    name=baseline(data)
    m=create(data,name)
    check_model(m,data)
    result=[]
    print(name,count(m),len(m.vocab),m.classes,flush=True)
    for n in (2,4,6,8,8,6,4,2):
        torch.set_num_threads(n)
        times=[]
        for i in [3,5,11,15,19]:
            b=data.draw(i,'melange')
            start=perf_counter()
            m.zero_grad(set_to_none=True)
            loss,_=loss_data(m,b)
            g=backwards(m,loss)
            times.append(perf_counter()-start)
        result.append(dict(threads=n,seconds=times[1:],**guard()))
    scores = {n:median(t for r in result if r['threads']==n for t in r['seconds']) for n in (2,4,6,8)}
    print(scores,flush=True)
    write_json(OUT/'profil_parole.json',dict(parent=name,classes=m.classes,vocab=len(m.vocab),params=count(m),
                trials=result,median=scores,threads=min(scores,key=scores.get)))


if __name__=='__main__':
    profile()
