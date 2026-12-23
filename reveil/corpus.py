"""Préparation v037. Ne lit ni les échanges personnels ni les retours de l'interface."""
from collections import Counter
from contextlib import closing
from difflib import SequenceMatcher
from itertools import chain
import json
import random
import re
import unicodedata

from corpus031 import CHARS, project, BASE
from donnees035 import manual, works, key
from donnees036 import build as historical
from evaluation036 import heldout
from .commun import OUT, DATA, ROOT, SEED, read_json, write_json, sha
from .lexique import DB, connect, plain
from .mesures import prompt, words
from .memorisation import ITEMS

BANKS = {'quotidien':'social','questions':'social','langue':'lexique',
         'grammaire':'grammaire','narration':'littérature'}
SLOTS = {
    'nm':'Axel Bastien Jules Loïs Maud Emma Naël Samia Sofiane Aline Alice Camille Lina Léo Anne Hugo Mehdi Marc Rose Ada Lila Tom Léa Jules Rayan Louis Éloïse Inès Amine Mali Romain Julie Florent Alba Jean Axel Félix Marine Lise Joël Léon Ava Zoé Tessa Maxime Sofia Éric Lisa Tony',
    'vw':'Brest Nantes Grenoble Limoges Cahors Metz Rennes Lille Angers Lorient Rouen Nice Arras Caen Agen Lyon Dijon Orléans Blois Paris Marseille Avignon Reims Pau Toulouse Nancy Bordeaux Annecy Amiens Valence Tours Vannes Lyon Bourges Chartres Nîmes Laval Rodez Sète Poitiers',
    'cd':'rouge jaune vert bleu noir gris blanc violet rose marron mauve beige turquoise',
    'ab':'lapin chat chien hamster poisson canard rat cheval mouton renard furet panda singe tigre koala serpent pigeon lézard lion loup dauphin castor blaireau lama',
    'op':'crayon stylo livre carnet téléphone verre bol marteau sac cahier pinceau pull chargeur ballon chapeau fauteuil peigne vélo cube disque ticket clavier cahier portefeuille manteau ruban coussin casque porteclé',
}
FIXED = {'@bonjour':'Enchanté !', '@lieu':'Ça te plaît ?', '@moi':'Je suis TysonLM, une IA locale.'}


def lines(name,sep='|'):
    for row in (DATA/(name+'.txt')).read_text(encoding='utf8').splitlines():
        if row.startswith('#'):
            continue
        parts = [unicodedata.normalize('NFC',s.strip()) for s in row.split(sep)]
        if any(not p or not p.isprintable() or 'Moi :' in p or 'TysonLM :' in p or '\ufffd' in p for p in parts):
            raise ValueError(row)
        yield parts


def reserved(name):
    for category,family,q,a,*extra in lines(name,';'):
        if len(extra)>1 or not len(q.split('|'))%2 or len(prompt(q)+project(a))>512:
            raise ValueError(q)
        yield dict(category=category,family=family,q=q,a=a,memory=extra[0] if extra else '')


def clean(q):
    return key(plain(q))


def sample(kind,family,q,a,source,meta='',slot=False):
    p = project(meta+'\n')+prompt(q) if meta else prompt(q)
    if not a.strip() or len(p+project(a))>512 or '\t' in p+a or p.count('\nTysonLM : ')!=q.count('|')//2+1:
        raise ValueError((q,a))
    if slot and not re.fullmatch(r'[\w-]+\.',a):
        raise ValueError(a)
    return dict(kind=kind,family=family,q=q,a=a,source=source,prefix=p,slot=slot)


def authored():
    for bank,kind in BANKS.items():
        seen=set()
        for family,a,*qs in lines(bank):
            if family in seen or not qs:
                raise ValueError(family)
            seen.add(family)
            for q in qs:
                yield sample(kind,bank+'.'+family,q,a,bank)
    for family,*turns in lines('suivis'):
        if len(turns)%2 or not 4<=len(turns)<=12:
            raise ValueError(family)
        for i in range(0,len(turns),2):
            yield sample('littérature' if turns[0].startswith('—') else 'social',
                         'suivis.'+family,'|'.join(turns[:i+1]),turns[i+1],'suivis')


def variables():
    rng = random.Random(SEED)
    for family,which,*parts in lines('variables'):
        source = '|'.join(parts)
        for _ in range(4):
            args={}
            for pair,choices in SLOTS.items():
                args.update(zip(pair,rng.sample(list(dict.fromkeys(choices.split())),2)))
            context,_,q = source.format(**args).rpartition('~')
            is_copy = which not in FIXED
            a = args[which]+'.' if is_copy else FIXED[which]
            yield sample('contexte','variables.'+family,q,a,'variables',context,is_copy)


def frequencies():
    # Fréquence Zipf disponible dans l'extraction, départage alphabétique.
    with closing(connect(DB)) as db:
        return [dict(r) for r in db.execute("""SELECT k AS mot,max(freq) AS zipf FROM entries
            WHERE freq>0 AND length(k)>=2 AND pos IN ('nom','verbe','adjectif','adverbe','pronom personnel',
            'préposition','article défini','article indéfini','conjonction','interjection')
            GROUP BY k ORDER BY zipf DESC,k LIMIT 10000""")]


def lexical():
    """Exercices ancrés dans les flexions, sans inventer les analyses manquantes."""
    with closing(connect(DB)) as db:
        for i,r in enumerate(db.execute("""SELECT f.lemma,f.form FROM forms f
            WHERE f.mood='indicatif' AND f.tense='présent' AND f.person='1' AND f.number='pluriel'
            AND f.form LIKE '%ons' AND length(f.lemma)>=4 AND f.lemma<>f.form AND f.pos='verbe'
            AND f.lemma NOT IN ('être','avoir','aller','boire')
            GROUP BY f.lemma ORDER BY max(f.freq) DESC,f.lemma LIMIT 100""")):
            v,form = r
            if v not in set(("pouvoir devoir voir dire vouloir faire savoir espérer parler mettre prendre "
                    "rappeler penser oublier vivre attendre venir demander laisser connaître passer souhaiter "
                    "noter trouver aimer rester croire travailler appeler donner continuer essayer chercher "
                    "arrêter revenir commencer proposer tenir arriver jeter retrouver partir regarder admettre "
                    "partager rendre comprendre remercier imaginer utiliser garder suivre entendre offrir compter "
                    "recevoir apprendre jouer reprendre accepter entrer marcher perdre rencontrer inviter sortir "
                    "payer préparer soutenir reconnaître").split()):
                continue
            q = (f"Conjugue {v} au présent avec nous.", f"Au présent, nous ... ({v}).",
                 f"Donne la forme du verbe {v} avec nous au présent.")[i%3]
            hint = f"[Présent, nous : {form}]"
            a = form
            yield sample('grammaire','lexique.conjuguer',q,a+'.','flexions',hint,True)
        for i,(mot,opposite) in enumerate(db.execute('SELECT k,other FROM opposite ORDER BY k,other')):
            if not opposite.isalpha() or not mot.isalpha() or mot in ('sombre','clair','lent','rapide'):
                continue
            q = (f"Le contraire de {mot}, c'est quoi ?" if i%2 else f"Un antonyme pour {mot} ?")
            yield sample('lexique','lexique.contraire',q,opposite+'.','opposés',f'[Contraire : {opposite}]',True)


def older():
    docs,sets = historical()
    seen = {s:set() for s in ('train','val','test')}
    for s,groups in manual().items():
        for _,_,turns in groups+(docs if s=='train' else []):
            for q,a in turns:
                seen[s].add(clean(q))
    for s,groups in sets.items():
        for _,q,_,p,_ in groups:
            seen[s].update((clean(q),clean(p)))
    for row in read_json(ROOT/'runs/v035/pairs.json'):
        seen[row['split']].add(clean(row['user']))
    for row in read_json(ROOT/'contrastes035.json'):
        seen['test'].update(clean(row[j]) for j in (1,2,4,5))
    seen['test'].update(clean(r['q']) for r in heldout())
    return seen


def validate(train,val,test):
    if {r['family'] for r in val}&{r['family'] for r in test}:
        raise ValueError('Famille de test partagée')
    if set(Counter(r['category'] for r in test).values())!={10} or len(test)!=100:
        raise ValueError('TysonBench incomplet')
    sig = [{clean(r['q']) for r in group} for group in (train,val,test)]
    if any(len(s)!=len(rows) for s,rows in zip(sig,(train,val,test))):
        raise ValueError('Doublon de dialogue')
    for i,group in enumerate(sig):
        for other in sig[i+1:]:
            if group&other:
                raise ValueError(f'Fuite de dialogue {group&other}')
    if (sig[1]|sig[2])&older()['train']:
        raise ValueError(f'Déjà vu historiquement {(sig[1]|sig[2])&older()["train"]}')
    # Les substitutions quasi identiques dans des gabarits longs doivent rester groupées.
    hits = []
    for r in val+test:
        a = clean(r['q'])
        if len(a)<15:
            continue
        matcher=SequenceMatcher(None,'',a,autojunk=False)
        for b in sig[0]:
            if min(len(a),len(b))<.84*max(len(a),len(b)):
                continue
            matcher.set_seq1(b)
            if matcher.quick_ratio()>=.92 and matcher.ratio()>=.92:
                hits.append((a,b))
    if hits:
        raise ValueError(f'Quasi-doublons à revoir {hits}')


def build():
    val,test=list(reserved('validation')),list(reserved('tysonbench'))
    old=older()
    blocked=old['val']|old['test']|{clean(q) for row in ITEMS for q in row[:2]}
    used,removed,train = set(),[],[]
    for r in chain(authored(),variables(),lexical()):
        k=clean(r['q'])
        if k in blocked or k in used:
            removed.append(dict(q=r['q'],reason='réservé' if k in blocked else 'doublon'))
            continue
        used.add(k)
        train.append(r)
    validate(train,val,test)
    frequent=frequencies()
    vocab=Counter(w for r in train for w in words(r['q']+' '+r['a']))
    stats = dict(train=len(train),val=len(val),test=len(test),families=len({r['family'] for r in train}),
                 unique_targets=len({r['a'] for r in train}),multiturn=sum('|' in r['q'] for r in train),
                 source=Counter(r['source'] for r in train),kind=Counter(r['kind'] for r in train),
                 vocabulary=len(vocab),questions=sum(len(r['prefix']) for r in train),
                 targets=sum(len(project(r['a']))+1 for r in train),
                 tiers={n:sum(w['mot'] in vocab for w in frequent[:n]) for n in (500,1000,3000,5000,10000)},
                 removed=removed, old_overlap=len(used&old['train']),heldout=Counter(r['category'] for r in test))
    stats['authored']=sum(r['source'] in {*BANKS,'suivis'} for r in train)
    stats['authored_groups']=len({r['family'] for r in train if r['source'] in {*BANKS,'suivis'}})
    stats['templates']=len(list(lines('variables')))
    stats['hashes']={p.name:sha(p) for p in sorted(DATA.glob('*.txt'))}
    for path,rows in [('train',train),('validation',val),('tysonbench',test),('frequences',frequent)]:
        write_json(OUT/(path+'.json'),rows)
    write_json(OUT/'corpus.json',stats)
    print({k:v for k,v in stats.items() if k not in ('hashes','removed')})
    print('Écartés',len(removed))


if __name__=='__main__':
    build()
