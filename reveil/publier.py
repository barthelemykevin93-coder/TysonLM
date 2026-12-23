"""Publie une sélection faite uniquement sur validation (fichiers d'inférence sans exemples)."""
from pathlib import Path
from pprint import pformat
import argparse
import torch
from conversation034 import read,save
from modele035 import ARCH,count
from .commun import OUT,sha,read_json,write_json
from .parole import TysonParole
from .entrainer import RANK


def publish(name,metric='global_score'):
    path=OUT/name/(metric+'.pt')
    if metric not in RANK or name not in ('melange','progressif'):
        raise ValueError('Sélection non autorisée')
    state=read(path)
    cfg=state['config']
    step=state['step']
    truth=read_json(OUT/name/'history.json')
    if (truth['best'][metric]['step']!=step or cfg['train_sha']!=sha(OUT/'train.json')
        or cfg['validation_sha']!=sha(OUT/'validation.json') or cfg['strategy']!=name):
        raise RuntimeError('Validation ou configuration incohérente')
    model=TysonParole(state['vocab'],cfg['classes'])
    model.load_state_dict(state['weights'])
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ArithmeticError('Poids non finis')
    meta=dict(branch='D37',version='0.3.7',architecture=ARCH,params=count(model),chars=cfg['chars'],
              classes=cfg['classes'],parent=cfg['parent'],parent_sha=cfg['parent_sha'],step=step,
              global_step=state['global_step'],selection=metric,strategy=name,features=len(model.vocab))
    export=OUT/'D37.pt'
    if export.exists():
        raise FileExistsError('Export déjà présent, conserver la version gelée.')
    save(export,dict(weights=model.state_dict(),vocab=model.vocab,meta=meta))
    model.load_state_dict(read(export)['weights'])
    record=dict(D37=dict(digest=sha(export),role='Conversation',params=count(model),step=step,
                          classes=cfg['classes'],features=len(model.vocab)))
    registry=Path(__file__).with_name('versions.py')
    part=registry.with_suffix('.tmp')
    part.write_text('"""Export D37, sélection sur validation."""\nRELEASE = '+pformat(record)+'\n',encoding='utf8')
    part.replace(registry)
    write_json(OUT/'selection.json',dict(meta=meta,registry=record,metric=metric,source=sha(path),
               test=sha(OUT/'tysonbench.json'),consumed=read_json(OUT/'budget.json')))
    print(record)


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('strategy',choices=['melange','progressif'])
    args.add_argument('--metric',choices=RANK,default='global_score')
    a=args.parse_args()
    publish(a.strategy,a.metric)
