"""TysonLex en lecture seule. Pas de connexion externe, pas de réécriture automatique."""
from contextlib import closing
from difflib import SequenceMatcher
from functools import lru_cache
import json
from pathlib import Path
import re
import sqlite3
import unicodedata

DATA = Path(__file__).parent / 'donnees'
DB = DATA.parents[1] / 'runs' / 'v037' / 'tysonlex.sqlite3'
SYN = DB.with_name('mythes.sqlite3')
SYN_SOURCE = 'Frédéric Labbé · myThes 2.3 · LGPL 2.1 ou ultérieure'
MORPH_SOURCE = 'Mot Valide · Lexique 3.83, wordfreq · CC BY-SA 4.0'


def key(w):
    return ' '.join(unicodedata.normalize('NFC',w).casefold().replace('’',"'").replace('‑','-').split())


def plain(w):
    return ''.join(t for t in unicodedata.normalize('NFD',key(w)) if not unicodedata.combining(t)).replace('œ','oe')


def connect(path):
    db = sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA query_only=ON')
    db.execute('PRAGMA cache_size=-4096')
    return db


def _select(db,table,column,value):
    return [dict(r) for r in db.execute(f'SELECT * FROM {table} WHERE {column}=? ORDER BY freq DESC',(value,))]


def similar(db, w):
    word = plain(w)
    if len(word)<3:
        return []
    found = {}
    for fld,frag in [('fold',word[:2]),('back',word[::-1][:2])]:
        rows = db.execute(f"""SELECT k,fold,freq FROM words
          WHERE {fld}>=? AND {fld}<? AND n BETWEEN ? AND ? ORDER BY freq DESC LIMIT 600""",
            (frag,frag+'\U0010ffff',len(word)-2,len(word)+2))
        for r in rows:
            ratio = SequenceMatcher(None,word,r['fold'],autojunk=False).ratio()
            if ratio>=.68:
                found[r['k']] = (ratio,r['freq'] or 0)
    return sorted(found,key=found.get,reverse=True)[:8]


def compound(db, text):
    bits = re.sub(r"^j'",'',text).split()
    if len(bits)>2 and bits[0] in ('je','tu','il','elle','on','nous','vous','ils','elles'):
        bits = bits[1:]
    if len(bits)!=2:
        return []
    aux = _select(db,'forms','k',bits[0])
    part = _select(db,'forms','k',bits[1])
    results=[]
    for a in aux:
        if a['lemma'] not in ('avoir','être') or a['mood']!='indicatif':
            continue
        tense = {'présent':'passé composé','imparfait':'plus-que-parfait','futur':'futur antérieur'}.get(a['tense'])
        for p in part:
            if tense and p['mood']=='participe' and p['tense']=='passé':
                row = dict(form=text,lemma=p['lemma'],pos='verbe',mood='indicatif',tense=tense,
                           person=a['person'],number=a['number'],aux=a['lemma'],hypothesis=True)
                if row not in results:
                    results.append(row)
    return results


def search(term, *, pos='', fuzzy=True, accent=True, limit=30):
    """Les rapprochements de graphie et les analyses composées sont signalés."""
    if not isinstance(term,str) or not isinstance(pos,str) or not 1<=limit<=150:
        raise ValueError('Recherche lexicale invalide.')
    w, pos = key(term), key(pos)
    if len(w)>100 or len(pos)>60 or not (w or pos):
        raise ValueError('Chercher un mot ou une classe grammaticale.')
    with closing(connect(DB)) as db:
        mode = 'exact'
        if not w:
            entries = [dict(r) for r in db.execute(
                'SELECT * FROM entries WHERE pos=? ORDER BY freq DESC,k LIMIT ?', (pos,limit))]
            forms = []
            mode='catégorie'
        else:
            entries,forms = (_select(db,t,'k',w) for t in ('entries','forms'))
            if not entries and not forms:
                parts = compound(db,w)
                if parts:
                    mode, forms = 'temps composé possible', parts
                elif re.match(r"^(?:l|d|s|j|n|m|t|c|qu)'..+",w):
                    w = w.split("'",1)[1]
                    mode = 'élision'
                    entries,forms = (_select(db,t,'k',w) for t in ('entries','forms'))
            if accent and not forms and not entries:
                mode = 'accents approchés'
                entries,forms = (_select(db,t,'fold',plain(w)) for t in ('entries','forms'))
            seen = {e['k'] for e in entries}
            for form in forms:
                k=key(form['lemma'])
                if k not in seen:
                    entries.extend(_select(db,'entries','k',k))
                    seen.add(k)
            if pos:
                entries = [e for e in entries if e['pos']==pos]
                forms = [f for f in forms if f['pos']==pos]
        lemmas = list(dict.fromkeys([r['k'] for r in entries]+[key(r['lemma']) for r in forms]+([w] if w else [])))
        opposite, flex, syn = [],[],[]
        if w:
            with closing(connect(SYN)) as sd:
                for k in lemmas:
                    opposite.extend(r[0] for r in db.execute('SELECT other FROM opposite WHERE k=?',(k,)))
                    flex.extend([dict(r) for r in db.execute(
                        "SELECT * FROM forms WHERE l=? AND (?='' OR pos=?) ORDER BY mood,tense,number,person",(k,pos,pos))])
                    for r in sd.execute('SELECT * FROM syn WHERE k=?',(k,)):
                        if not pos or plain(r['pos'])==plain(pos):
                            syn.append(dict(lemma=r['lemma'],pos=r['pos'],terms=json.loads(r['terms'])))
        suggestions=[]
        if not entries and not forms and not syn and not opposite:
            mode='absent'
            suggestions=similar(db,w) if fuzzy else []
        for e in entries:
            e['senses']=json.loads(e['senses'])
        return dict(term=term,mode=mode,entries=entries[:limit],forms=forms,flexions=flex,
                    synonyms=syn,antonyms=opposite,suggestions=suggestions,
                    sources=dict(synonyms=SYN_SOURCE,forms=MORPH_SOURCE,antonyms='TysonLex · rédaction originale'))


@lru_cache(maxsize=8192)
def known(w):
    with closing(connect(DB)) as db:
        return db.execute('SELECT 1 FROM words WHERE k=?',(key(w),)).fetchone() is not None
