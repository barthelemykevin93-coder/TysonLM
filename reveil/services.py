"""Actions documentaires, profil et notation. Les fonctions ne lancent aucune inférence."""
from .memoire import profiles,scope,FEEDBACK
from .contexte import request_term
from .lexique import search

COMMANDS={'/memoriser':'create','/mémoriser':'create','/corriger':'correct','/oublier':'forget',
          '/memoires':'list','/mémoires':'list','/memoire':'switch','/mémoire':'switch'}
LEX={'/lexique':'','/definition':'définition','/définition':'définition','/synonymes':'synonyme',
     '/conjuguer':'conjugaison','/contraire':'contraire','/classe':'catégorie'}


def docs(h,cid,profile,req):
    scope(profile)
    if cid is not None:
        h.turns(cid)
    raw=req.get('query','')
    if not isinstance(raw,str) or len(raw)>1024:
        raise ValueError('Requête documentaire invalide.')
    fields=raw.strip().split(maxsplit=1)
    cmd=fields[0].lower() if fields else ''
    arg=fields[1].strip() if len(fields)>1 else ''
    if cmd=='/profil':
        return dict(document='fiche',profile=profiles()[profile])
    if cmd in COMMANDS:
        return notes(h,cid,profile,COMMANDS[cmd],arg,req.get('confirm'))
    if cmd.startswith('/') and cmd not in LEX:
        raise ValueError('Commande inconnue. Utiliser /lexique, /memoires ou /profil.')
    if cmd in LEX:
        action,word=LEX[cmd],arg
    else:
        action,word=request_term(raw)
    if not word:
        raise ValueError('Donne un mot, une expression ou une classe.')
    pos=req.get('pos','')
    if action=='catégorie':
        word,pos='',word
    return dict(document='lexique',action=action,info=search(word,pos=pos))


def notes(h,cid,profile,action,arg='',confirm=False):
    m=h.notes
    scope(profile)
    if cid is not None:
        h.turns(cid)
    if action in ('create','correct'):
        label,sep,value=arg.partition('=')
        if not sep:
            items=arg.split(maxsplit=1)
            if len(items)!=2:
                raise ValueError("Écrire par exemple /memoriser prénom = Noa")
            label,value=items
        if cid is None:
            if action=='correct':
                raise ValueError('Cette conversation ne contient aucune mémoire.')
            cid=h.create('Mes mémoires')
        m.write(cid,profile,label,value,action=='correct')
    elif action=='forget':
        m.forget(cid,profile,arg)
    elif action=='clear':
        m.clear(cid,profile,confirm)
    elif action=='switch':
        if arg not in ('on','off'):
            raise ValueError('Choisir /memoire on ou /memoire off.')
        if cid is None:
            cid=h.create('Mes mémoires')
        m.toggle(cid,profile,arg=='on')
    elif action!='list':
        raise ValueError('Commande de mémoire invalide.')
    return dict(document='memoire',chat=cid,scope=scope(profile),change=action,
                enabled=m.enabled(cid,profile) if cid else True,notes=m.list(cid,profile) if cid else [])


def feedback(h,cid,req):
    row=next((r for r in h.turns(cid) if r['id']==req['turn']),None)
    if not row:
        raise ValueError('Échange introuvable.')
    r=h.ratings.record(row,req.get('category'),req.get('correction',''))
    return dict(stored=r,training=False)
