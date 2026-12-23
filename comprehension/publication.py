"""Publie uniquement la meilleure validation de la trajectoire retenue."""
from conversation034 import read,save
from reveil.commun import read_json,write_json,sha
from .diagnostic import OUT
from .modele import Understanding
from .bench import PATH

def publish():
    plan=read_json(OUT/'comparaison.json')['winner']
    state=read(OUT/plan/'best.pt')
    s=state['state']
    cfg=s['config']
    assert cfg['train']==sha(OUT/'train.json') and cfg['validation']==sha(OUT/'val.json')
    assert s['step']==read_json(OUT/plan/'journal.json')['selected']
    model=Understanding(state['vocab'],cfg['classes'],cfg['intents'])
    model.load_state_dict(state['weights'])
    assert sum(p.numel() for p in model.parameters())==cfg['params']
    path=OUT/'D38.pt'
    if path.exists():raise FileExistsError(path)
    meta=dict(cfg,step=s['step'])
    save(path,dict(meta=meta,weights=state['weights'],vocab=model.vocab))
    assert read(path)['meta']==meta
    write_json(OUT/'selection.json',dict(meta=meta,test=sha(PATH),budget=read_json(OUT/'budget.json'),
        digest=sha(path),features=len(model.vocab),role='Understanding',classes=model.classes,params=cfg['params']))
    print(plan,s['step'],sha(path))
if __name__=='__main__':publish()
