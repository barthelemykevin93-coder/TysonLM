"""Modes de service. Les consultations ne passent jamais pour des sorties du modèle."""
from contextlib import closing
from functools import lru_cache
import re
from corpus031 import CHARS, project
from chat033 import prompt_for, MODELS, FORMATS
from .lexique import key, plain, search, connect, DB
from .memoire import profile_context, scope, tokens

DEFAULT_FEATURES = dict(mode='pur',profile='tyson',memory=False,lexicon=False,guide=False)
DOCS = 'direct'
AUG = 'augmente'


def features(raw=None):
    if raw is not None and (not isinstance(raw,dict) or set(raw)-set(DEFAULT_FEATURES)):
        raise ValueError('Options de contexte inconnues.')
    f=DEFAULT_FEATURES | (raw or {})
    if f['mode'] not in ('pur',AUG,DOCS) or not all(type(f[k])==bool for k in ('memory','lexicon','guide')):
        raise ValueError('Mode invalide.')
    scope(f['profile'])
    if f['mode']=='pur' and (f['profile']!='tyson' or f['lexicon'] or f['memory'] or f['guide']):
        raise ValueError('Le mode pur exclut les sources et les fiches de personnage.')
    if f['guide'] and (not f['lexicon'] or f['mode']!=AUG):
        raise ValueError('Le guidage nécessite TysonLex en mode augmenté.')
    return f


def request_term(q):
    text=key(q).strip(' ?!.,;«»"')
    for kind,rx in [
        ('synonyme',r'synonyme(?:s)? (?:de |du mot |pour |d\')'),
        ('contraire',r'(?:contraire|antonyme|opposé) (?:de |du mot |pour |d\')'),
        ('infinitif',r"infinitif (?:de |du mot |d')"),
        ('pluriel',r"pluriel (?:de |du mot |d')"),
        ('conjugaison',r"(?:conjugue(?:r)? |conjugaison (?:de |du verbe |d'))"),
        ('définition',r"(?:défini[rs] |définition (?:de |du mot |d')|que (?:veut dire|signifie) |explique (?:le mot |l'expression )|c'est quoi |(?:qu'est-ce qu'|qu'est-ce que ))")
    ]:
        match=re.search(rx,text)
        if match:
            term=re.sub(r"^(?:(?:le mot|le verbe|une?|la|le|des) |l')",'',text[match.end():])
            term=re.split(r" au présent| avec nous| en français|, c'est| s'il te plaît",term)[0].strip(' «»"')
            if term and len(term)<=80:
                return kind,term
    return '',text


def lexical_context(q):
    kind,term=request_term(q)
    if not kind:
        return None
    d=search(term,fuzzy=False)
    label=kind.capitalize()
    value=''
    if kind=='contraire' and d['antonyms']:
        value=d['antonyms'][0]
    elif kind=='synonyme' and d['synonyms']:
        value=next((x for row in d['synonyms'] for x in row['terms'] if x), '')
    elif kind=='infinitif':
        value=next((r['lemma'] for r in d['forms'] if r['pos']=='verbe'),'')
    elif kind=='pluriel':
        value=next((r['form'] for r in d['flexions'] if r['number']=='pluriel' and r['pos']=='nom'),'')
    elif kind=='conjugaison' and {'nous','present'}<=tokens(q):
        label='Présent, nous'
        value=next((r['form'] for r in d['flexions'] if r['mood']=='indicatif' and
                    r['tense']=='présent' and r['number']=='pluriel' and r['person']=='1'),'')
    elif kind=='définition' and d['entries']:
        best=min(d['entries'],key=lambda x:(x['pos']!='nom',x['pos']!='verbe'))
        label=best['lemma']
        value=best['senses'][0]
    if value:
        text=f'[{label} : {value[:160]}]'
        return dict(source='TysonLex',term=term,text=text,resource=kind)
    return None


def build_prompt(q,previous,opts,settings,mem=None,cid=None):
    f=features(settings)
    if f['mode']==AUG and f['memory'] and mem and not mem.enabled(cid,f['profile']):
        # Exclure aussi les anciens tours alimentés par les notes désactivées.
        f['memory']=False
    if f['mode']==DOCS:
        raise ValueError('La consultation est documentaire.')
    # Empêcher qu’un échange augmenté ou un autre univers contamine la référence pure.
    def compatible(t):
        prev=t.get('extra') or DEFAULT_FEATURES
        return prev['profile']==f['profile'] and prev['mode']==f['mode'] and (
            f['mode']=='pur' or (prev.get('scope',scope(f['profile']))==scope(f['profile'])
            and not (prev.get('memory') and not f['memory']) and not(prev.get('lexicon') and not f['lexicon'])))
    rows=[t for t in previous if compatible(t)]
    base,cut,_=prompt_for(q,[],opts)
    docs=[]
    if f['mode']==AUG:
        from comprehension import documents
        modern=opts['model']=='D38'
        if f['memory'] and mem:
            notes=documents.relevant(mem,cid,f['profile'],q) if modern else mem.relevant(cid,f['profile'],q)
            for r in notes:
                label=r['label'][0].upper()+r['label'][1:]
                docs.append(dict(source='TysonMemory',text=f"[{label} : {r['value']}]"))
        if f['lexicon']:
            item=documents.lexical_context(q) if modern else lexical_context(q)
            if item:
                docs.append(item)
        context=profile_context(f['profile'],q)
        if context:
            docs.insert(0 if modern else len(docs),dict(source='Fiche locale',text=context))
    width=MODELS[opts['model']][0]
    extra=''
    included=[]
    for d in docs:
        s=project(d['text']+'\n')
        if len(extra+s+base)<=width:
            included.append(d)
            extra+=s
    # En cas de manque de place, ne supprimer que des tours entiers.
    p,_,n=prompt_for(q,rows,opts)
    while n and len(extra+p)>width:
        keep=[t for t in rows if t['status']=='ok' and t['answer']][1-n:] if n>1 else []
        p,_,n=prompt_for(q,keep,opts)
    if len(extra+p)>width or not p.endswith(base):
        raise ValueError('Dépassement du contexte')
    meta=f|dict(scope=scope(f['profile']),sources=included,dropped=len(docs)-len(included))
    return extra+p,cut,n,meta


@lru_cache(maxsize=2048)
def next_letters(prefix):
    if not prefix or len(prefix)>32:
        return ()
    with closing(connect(DB)) as db:
        cols=db.execute('SELECT DISTINCT substr(k,?,1) FROM words WHERE k>=? AND k<? LIMIT 100',
                        (len(prefix)+1,prefix,prefix+'\U0010ffff'))
        return tuple(r[0] for r in cols)


def lexical_bias(logits,text,boost=.9):
    """Bonus uniquement, aucun caractère interdit. Ne touche jamais les noms en majuscule."""
    m=re.search(r'[^\W\d_]+$', text)
    if not m or len(m[0])<2 or not m[0].islower():
        return logits
    after=next_letters(key(m[0]))
    if not after:
        return logits
    chars={c for c in after if c in CHARS}
    if '' in after:
        chars.update(' .,?!\t')
    out=logits.clone()
    out[[CHARS.index(c) for c in chars]]+=boost
    return out
