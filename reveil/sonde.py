"""Sonde du goulot d'étranglement neuronal sur fiches de validation, jamais sur TysonBench."""
from collections import Counter
import sys
import torch
from conversation034 import read
from .apprentissage import Curriculum, TysonParole
from .commun import OUT,write_json
from .parole import generate_many


def unpack(path):
    s=read(path)
    m=TysonParole(s['vocab'],s['config']['classes'])
    m.load_state_dict(s.pop('weights'))
    return m.eval().requires_grad_(False)


@torch.inference_mode()
def measure(folder,checkpoint):
    torch.set_num_threads(4)
    d=Curriculum()
    m=unpack(OUT/folder/(checkpoint+'.pt'))
    tags={i:r['a'] for i,r in zip(d.labels,d.rows) if i}
    tags[0]='[copie]'
    rows=[]
    for group,ps,aa in [('validation',d.prefixes,d.answers),
                        ('train',[r['prefix'] for r in d.rows[::13]],[r['a'] for r in d.rows[::13]])]:
        _,logits,g,_,_,_=m.prepare(ps)
        probs=(logits/.5).softmax(-1)
        p,classes=probs.max(-1)
        expected=[tags[c] for c in classes.tolist()]
        print(group, 'classe connue',sum(t in aa for t in tags.values()), 'maximum moyen',p.mean().item(),
              'classe exacte',sum(t==a for t,a in zip(expected,aa)),len(aa))
        if group=='validation':
            outs=generate_many(m,ps)
            for i,r in enumerate(d.val):
                rows.append(dict(q=r['q'],a=r['a'],nearest=expected[i],p=float(p[i]),
                                 gate=float(g[i].sigmoid()),text=outs[i][0]))
            for r in rows[:25]:
                print(r['q'][:27],r['nearest'],round(r['p'],2),round(r['gate'],2),r['text'][:36])
            write_json(OUT/folder/'sonde.json',rows)


if __name__=='__main__':
    measure(*sys.argv[1:])
