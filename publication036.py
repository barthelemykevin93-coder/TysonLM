"""Figer les poids retenus d'après la validation seule puis vérifier leurs empreintes."""
from reference036 import OUT,write
from entrainement036 import CFG,read,save
from donnees036 import sha,CHARS
from modele035 import ARCH,TysonD
import torch,json

def publish():
    state=json.loads((OUT/'history.json').read_bytes())
    used=json.loads((OUT/'budget.json').read_bytes())
    if not (used==CFG['limit'] or state['stop']) or state['rows'][-1]['step']!=used:
        raise RuntimeError('Sélection non terminée')
    published={}
    steps={}
    model=TysonD()
    for metric,name,title in [('global_score','D36','Équilibre'),('conversation','D36C','Dialogue'),('lit','D36L','Littérature')]:
        chosen=min(state['checks'],key=lambda r:r[metric])['step']
        ck=read(OUT/(metric+'.pt'))
        if ck['state']['checks'][-1]['step']!=chosen or ck['scheduler']['step']!=chosen:
            raise ValueError(metric)
        model.load_state_dict(ck['weights'],strict=True)
        if ck['meta']['chars']!=CHARS or ck['meta']['architecture']!=ARCH or not all(torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError('Checkpoint invalide')
        if chosen in steps:
            published[steps[chosen]]['roles'].append(title)
            continue
        path=OUT/(name+'.pt')
        meta=ck['meta']|dict(branch=name,selected=metric,step=chosen)
        if not path.exists():
            save(path,dict(meta=meta,weights=ck['weights']))
        exported=read(path)
        if exported['meta']!=meta or not all(torch.equal(v,exported['weights'][k]) for k,v in ck['weights'].items()):
            raise ValueError('Export précédent incompatible')
        published[name]=dict(step=chosen,roles=[title],digest=sha(path))
        steps[chosen]=name
    write('selection.json',published)
    print(published)

if __name__=='__main__':
    torch.set_num_threads(2)
    publish()
