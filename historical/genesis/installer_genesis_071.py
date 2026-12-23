from pathlib import Path
import sys, shutil, datetime, re, json, subprocess
root=Path.cwd(); h=root/'tysonlm_hybrid'; t=root/'tysontrainer'
paths=[h/'chat.py',h/'genesis_router.py',t/'rebirth.py']
chat,old,trainer=[p.read_text(encoding='utf-8-sig') for p in paths]
if 'VERSION = "0.7"' not in chat: raise SystemExit('Version 0.7 requise; aucun changement.')
router=r'''import re, sys, unicodedata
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
        works=[dict(r) for r in db.execute('SELECT id,title,author FROM library')]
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
        sql=f"SELECT w.id,w.title,w.author,p.seq,p.section,snippet(search,0,'[',']',' … ',40) passage FROM search JOIN passages p ON p.rid=search.rowid JOIN library w ON w.id=p.id WHERE search MATCH ? AND w.id IN ({marks}) ORDER BY bm25(search) LIMIT 3"
        for r in db.execute(sql,[query,*ids]):
            out.append(('Alexandria',f"[A:{r['id']}:{r['seq']}] {r['author']} - {r['title']} | {r['section']} | {r['passage']}"))
    return out

def temperature(q,default):
    return {'creation':0.75,'edition':0.45,'langue':0.25}.get(intent(q),min(default,0.35))

def limit(q):
    return {'creation':640,'edition':160,'langue':320}.get(intent(q),384)
'''
# Preserve conversation continuity but avoid unrelated history for standalone creative requests.
chat=chat.replace('VERSION = "0.7"','VERSION = "0.7.1"').replace('v0.7 - GENESIS','v0.7.1 - GENESIS').replace('v0.7,','v0.7.1,')
def patch(s,a,b):
    if s.count(a)!=1: raise RuntimeError('Ancre absente ou ambigue: '+a)
    return s.replace(a,b)
chat=patch(chat,'    passages = rag.search(prompt, limit=4)','    passages = [] if genesis.intent(prompt) in ("creation", "edition") else rag.search(prompt, limit=4)')
chat=patch(chat,'    knowledge = retrieve_knowledge(prompt)','    knowledge = [] if genesis.intent(prompt) in ("creation", "edition") else retrieve_knowledge(prompt)')
chat=patch(chat,'    budget = 1400','    budget = min(1100, 2048 - genesis.limit(prompt) - 96)')
chat=patch(chat,'    if not personal_question(prompt):\n        for pair in reversed(pairs):','    if not personal_question(prompt) and genesis.intent(prompt) not in ("creation", "edition"):\n        for pair in reversed(pairs):')
chat=patch(chat,'        temperature = choose_temperature(prompt)','        temperature = genesis.temperature(prompt, choose_temperature(prompt))')
chat=patch(chat,'                max_tokens=384,','                max_tokens=genesis.limit(prompt),')
chat=chat.replace('<= 1200:', '<= 950:')
# Correct false positives in the existing narrow factual checks, not a general semantic evaluator.
anchor='def diagnostic():'
trainer=patch(trainer,anchor,'''def factual_check(q, answer, expected):
 if not expected: return None
 a=norm(answer)
 if 'frollo' in norm(q):
  return bool(re.search(r'notre[ -]dame\\s+de\\s+paris',a)) and not any(x in a for x in ('miserables','javert','jean valjean'))
 return expected in a

'''+anchor)
trainer=patch(trainer,'(expected in norm(answer)) if expected else None','factual_check(q,answer,expected)')
for p,s in zip(paths,[chat,router,trainer]): compile(s,str(p),'exec')
# Run source-level tests without loading the model or modifying databases.
ns={'__file__':str(paths[1])}; sys.path.insert(0,str(root)); exec(compile(router,str(paths[1]),'exec'),ns)
assert ns['intent']('Écris une scène originale')=='creation'
assert ns['intent']('Améliore cette phrase')=='edition'
assert ns['evidence']('Écris une scène littéraire')==[]
results=ns['evidence']('Comment Victor Hugo représente-t-il la misère humaine dans Les Misérables ?')
assert all('miserables' in ns['norm'](v.split('|')[0]) for k,v in results if k=='Alexandria')
print('Sources test:',json.dumps(results,ensure_ascii=False))
ns2={'__file__':str(paths[2]),'__name__':'test_rebirth'}; exec(compile(trainer,str(paths[2]),'exec'),ns2)
assert not ns2['factual_check']('Claude Frollo ?', 'Les Misérables, curé de Notre-Dame', 'notre-dame')
assert ns2['factual_check']('Claude Frollo ?', 'Notre-Dame de Paris', 'notre-dame')
backup=h/('backup_071_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S')); backup.mkdir()
for p in paths: shutil.copy2(p,backup/p.name)
try:
 for p,s in zip(paths,[chat,router,trainer]):
  tmp=p.with_suffix('.tmp071'); tmp.write_text(s,encoding='utf-8'); tmp.replace(p)
except Exception:
 for p in paths: shutil.copy2(backup/p.name,p)
 raise
print('GENESIS 0.7.1 installe. Sauvegarde:',backup)
print('Tests de routage et evaluation OK. Lancement du benchmark isole...')
subprocess.run([sys.executable,'-X','utf8','-m','tysontrainer.rebirth','benchmark'],cwd=root,check=True)
