"""Sondes supplémentaires de développement. Elles ne constituent jamais le test final."""
import sys
import tempfile
from pathlib import Path
import torch
from chat033 import DEFAULTS
from .sonde import unpack
from .commun import OUT,write_json
from .parole import generate_many
from .memoire import TysonMemory
from .contexte import build_prompt

CHECK=[
    ('social','Hey toi, comment ça va ce matin ?'),
    ('social','Ça roule Tyson ?'),
    ('social','Salut, ça fait un moment !'),
    ('social','Bonsoir, t’es toujours là ?'),
    ('identite','Dis-moi un peu qui tu es.'),
    ('identite','Tu es une machine ou un être humain ?'),
    ('presentation',"Bonjour, moi je m'appelle Méryl."),
    ('presentation',"Je m'appelle Férys."),
    ('rappel',"Je m'appelle Férys.|Enchanté !|Tu as retenu mon prénom ?"),
    ('rappel',"Mon prénom est Élyvan.|Enchanté !|Je travaille dans un magasin.|C'est bien.|Est-ce que tu connais mon prénom ?"),
    ('rappel',"J'habite à Staval.|Entendu.|Où est-ce que je vis ?"),
    ('rappel',"Je préfère le lilas au jaune. Quelle couleur est-ce que je préfère ?"),
    ('correction',"J'habite à Ruvin.|Très bien.|Finalement je vis à Olmes.|Je vois.|Quelle est ma ville ?"),
    ('suivi',"Salut !|Salut ! Quoi de neuf ?|Ça va super ! Et de ton côté ?"),
    ('suivi',"Merci de m'avoir aidé aujourd'hui."),
    ('suivi',"J'ai réussi à avoir 18 en français !"),
    ('suivi',"Je suis content de ma journée de travail."),
    ('suivi',"J'ai envie de partager ma journée avec toi."),
    ('mémoire',"Est-ce que tu as mon prénom en mémoire ?"),
    ('mémoire',"Tu me redis dans quelle ville j'habite ?"),
    ('mémoire',"Quelle couleur me plaît le plus ?"),
    ('mémoire',"J'ai un animal, tu sais lequel ?"),
    ('lexique','Quel est le contraire de rapide ?'),
    ('lexique','Que veut dire chronomètre ?'),
    ('lexique','Conjugue danser au présent avec nous.'),
    ('lexique','Donne un synonyme de tranquille.'),
    ('fiction','Tu es de quelle origine ?'),
    ('fiction','Tu habites dans quel quartier ?'),
    ('fiction','Qui est ta femme ?'),
    ('fiction','Qui est Flame Will ?')]


@torch.inference_mode()
def development(fname,checkpoint):
    torch.set_num_threads(3)
    path=OUT/fname
    m=unpack(path/(checkpoint+'.pt'))
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        mem=TysonMemory(Path(tmp)/'demo.db')
        for k,v in [('Prénom','Élyvan'),('Ville','Staval'),('Couleur','lilas'),('Animal','cochon')]:
            mem.write(1,'tyson',k,v)
        ps=[]
        for kind,q in CHECK:
            fields=q.split('|')
            previous=[dict(status='ok',message=x,answer=y) for x,y in zip(fields[::2],fields[1::2])]
            opts=dict(DEFAULTS,model='D36')
            mode={} if kind not in ('mémoire','lexique','fiction') else dict(mode='augmente',
                 profile='yasuke' if kind=='fiction' else 'tyson',lexicon=kind=='lexique',memory=kind=='mémoire')
            p,*rest=build_prompt(fields[-1],previous,opts,mode,mem,1)
            ps.append(p)
        outputs=generate_many(m,ps)
        _,z,g,ptr,*_=m.prepare(ps)
        rows=[dict(category=k,q=q,prefix=p,text=t,stop=s,gate=float(a),confidence=float(b),copy=float(c))
              for (k,q),p,(t,s),a,b,c in zip(CHECK,ps,outputs,g.sigmoid(),(z/.5).softmax(-1).amax(1),
                                             ptr.softmax(-1).amax(1))]
        for r in rows:
            print(r['q'][-29:],round(r['gate'],2),round(r['confidence'],2),r['text'])
        write_json(path/'developpement.json',rows)


if __name__=='__main__':
    development(*sys.argv[1:])
