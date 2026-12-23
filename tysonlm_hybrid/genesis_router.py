import re, sys, unicodedata
from pathlib import Path
from contextlib import closing
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from comprehension.documents import lexical_context
from tysonlibrary import recherche

def norm(s):
    return ' '.join(re.findall(r'[^\W_]+',''.join(c for c in unicodedata.normalize('NFKD',s.lower()) if not unicodedata.combining(c))))

def intent(q):
    p=norm(q)
    if re.match(r'^(reecris|reformule|ameliore|corrige)\b',p): return 'edition'
    if re.match(r'^(ecris|invente|imagine|redige|compose)\b',p) and re.search(r'\b(scene|histoire|poeme|fiction|recit|dialogue)\b',p): return 'creation'
    if re.search(r'\b(definition|signifie|synonyme|antonyme|conjugue)\b',p): return 'langue'
    return 'factuel'

def evidence(question):
    mode=intent(question)
    if mode in ('creation','edition'): return []
    q=norm(question); out=[]
    if mode=='langue':
        lex=lexical_context(question)
        if lex and 'ancienne orthographe' not in norm(lex['text']): out.append(('TysonLex',lex['text']))
    with closing(recherche.connect()) as db:
        # Match complete titles in the question, never isolated author names as themes.
        works=[dict(r) for r in db.execute('SELECT id,title,author FROM works')]
        matches=[w for w in works if len(norm(w['title'] or ''))>=5 and (' '+norm(w['title'])+' ') in (' '+q+' ')]
        if matches:
            longest=max(len(norm(w['title'])) for w in matches)
            matches=[w for w in matches if len(norm(w['title']))==longest]
        else:
            matches=[w for w in works if len(norm(w['author'] or ''))>=5 and all(x in q.split() for x in norm(w['author']).split())]
        if not matches: return out
        stop=set('dans quel quelle roman oeuvre livre auteur apparait comment represente humaine humain explique appuie toi sur ta bibliotheque les des une est qui que nom personnage victor hugo'.split())
        for w in matches[:12]: stop.update(norm(w['title']).split()); stop.update(norm(w['author'] or '').split())
        words=list(dict.fromkeys(x for x in q.split() if len(x)>3 and x not in stop))[:8]
        if not words: return out
        ids=[w['id'] for w in matches]; marks=','.join('?' for _ in ids)
        query=' OR '.join('"'+x+'"' for x in words)
        sql=f"SELECT w.id,w.title,w.author,p.seq,p.section,snippet(search,0,'[',']',' … ',40) passage FROM search JOIN passages p ON p.rid=search.rowid JOIN works w ON w.id=p.id WHERE search MATCH ? AND w.id IN ({marks}) ORDER BY bm25(search) LIMIT 3"
        for r in db.execute(sql,[query,*ids]):
            out.append(('Alexandria',f"[A:{r['id']}:{r['seq']}] {r['author']} - {r['title']} | {r['section']} | {r['passage']}"))
    return out

def temperature(q,default):
    return {'creation':0.75,'edition':0.45,'langue':0.25}.get(intent(q),min(default,0.35))

def limit(q):
    return {'creation':640,'edition':160,'langue':320}.get(intent(q),384)
