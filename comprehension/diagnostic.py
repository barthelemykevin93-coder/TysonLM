"""Relecture locale des messages fournis. Pas d'accès à chat_local."""
import sys
import torch
from chat033 import Engine,DEFAULTS,prompt_for
from reveil.parole import CHARS,INDEX,generate_many
from reveil.commun import OUT as OLD,write_json
from reveil.apprentissage import conditional_nll
OUT=OLD.parent/'v038'
MESSAGES=['BONJOUR',"Comment tu t'appelles",'je vais bien et toi',"je m'appelle kevin et toi"]
REC=['Salut ! Quoi de neuf ?','Ça va, merci ! Et toi ?','Super ! Tu me racontes ?','— Encqu— — — Tu a de ssais es soinse sais urvens tord ?']
QUESTIONS=MESSAGES+['Bonjour.',"Comment tu t'appelles ?",'Qui es-tu ?', "Je m'appelle Kevin.",'Quel est mon prénom ?','Quelle est ta couleur préférée ?', "J'aime les films.",'Tu te souviens de ce que je viens de dire ?', 'Comment tu vas ?', 'Tu me racontes une histoire ?']
GOOD=list(zip(MESSAGES,['Salut !','Je suis TysonLM.','Bien aussi !','Enchanté !']))+[('Je regarde des films.','Quel genre ?')]
NOISE=[("Les feuilles bougent.","Il y a du vent."),("Ça chauffe.","Ouvre la fenêtre."),("Il est tard.","Bonne nuit !")]
def turns(h):
    return [dict(status='ok',message=x,answer=y) for x,y in h]
@torch.inference_mode()
def run(name):
    e=Engine()
    for model in ([name] if name!='D37' else ['A+','C','C34','D','D36','D36L','D37']):
        e.load(model)
    m=e.model
    opts=dict(DEFAULTS,model=name,k=1,length=80)
    cases=[]
    actual=[]
    def add(q,h,kind):
        p,cut,n=prompt_for(q,turns(h),opts)
        cases.append(dict(q=q,kind=kind,n=n,p=p,size=len(p)))
        return p
    for i,q in enumerate(MESSAGES):
        p=add(q,actual,'session')
        out=[]
        e.infer(p,opts,out.append)
        actual.append((q,''.join(out)))
        print(i+1,len(p),repr(actual[-1][1]),flush=True)
    for q in QUESTIONS:
        for kind,h in [('vide',[]),('un',GOOD[3:4]),('deux',GOOD[3:]),('complet',GOOD),('hors_sujet',NOISE),
                       ('contradiction',GOOD+[("Erreur, mon nom est Luce.","Pardon.")]),('mélangé',GOOD[::2]+GOOD[1::2]),
                       ('tronqué',GOOD+NOISE*4),('observé',list(zip(MESSAGES,REC))[:3]),('généré',actual[:3]),('idéal',GOOD[:3])]:
            add(q,h,kind)
    for i in range(0,len(cases),12):
        batch=cases[i:i+12]
        ps=[c['p'] for c in batch]
        s=m.prepare(ps)
        probs=m.dialogue(torch.full((len(batch),1),INDEX[' ']),s)[:,0].exp()
        generations=generate_many(m,ps,80)
        for j,(c,(a,stop)) in enumerate(zip(batch,generations)):
            c.update(text=a,stop=stop,first=dict(zip(CHARS,probs[j].tolist())),gate=float(s[2][j].sigmoid()),
                     group=int(s[1][j].argmax()),concentration=float((s[1][j]/.5).softmax(-1).max()))
        for candidate in [REC[1],"Je m'appelle TysonLM.",REC[0]]:
            for c,(v,n) in zip(batch,conditional_nll(m,ps,[candidate]*len(batch))):
                c.setdefault('costs',{})[candidate]=v/n
    write_json(OUT/(name+'-diagnostic.json'),cases)
    for q in QUESTIONS[:4]:
        print(q,[(r['kind'],r['text'][:25],round(r['concentration'],2)) for r in cases if r['q']==q and r['kind'] in ('session','vide','idéal','observé')])
if __name__=='__main__':
    run(sys.argv[1])
