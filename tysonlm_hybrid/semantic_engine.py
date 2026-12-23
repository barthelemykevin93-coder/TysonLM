
from pathlib import Path
import sqlite3, re, sys, json, hashlib, time
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'tysonlibrary'/'indexes'/'bibliotheque.db'
INDEX=ROOT/'semantic_index.sqlite3'
MODEL=None
_engine=None

def engine():
    global _engine, MODEL
    if _engine is None:
        from fastembed import TextEmbedding
        available={x['model'] for x in TextEmbedding.list_supported_models()}
        choices=['intfloat/multilingual-e5-small','sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2','intfloat/multilingual-e5-base','intfloat/multilingual-e5-large','BAAI/bge-m3']
        MODEL=next((x for x in choices if x in available),None)
        if MODEL is None: raise RuntimeError('Aucun modèle multilingue compatible dans FastEmbed.')
        _engine=TextEmbedding(model_name=MODEL,cache_dir=str(ROOT/'semantic_models'),threads=4)
    return _engine

def source():
    return sqlite3.connect(SOURCE.resolve().as_uri()+'?mode=ro',uri=True)

def index():
    db=sqlite3.connect(INDEX)
    db.execute('CREATE TABLE IF NOT EXISTS vectors(rid INTEGER PRIMARY KEY, digest TEXT NOT NULL, vec BLOB NOT NULL)')
    db.execute('CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY,v TEXT NOT NULL)')
    return db

def normalized(values):
    import numpy as np
    a=np.asarray(list(values),dtype=np.float32)
    if a.ndim!=2 or not np.isfinite(a).all(): raise ValueError('Vecteurs invalides')
    return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)

def encode(texts,query=False):
    e=engine()
    return normalized(e.query_embed(texts) if query else e.passage_embed(texts))

def signature():
    st=SOURCE.stat()
    return json.dumps([MODEL,st.st_size,st.st_mtime_ns,'v1'])

def build(limit=None):
    engine(); sig=signature(); start=time.monotonic()
    with source() as src, index() as db:
        old=db.execute("SELECT v FROM meta WHERE k='signature'").fetchone()
        if old and old[0]!=sig: raise RuntimeError('Bibliothèque ou modèle modifié : renommer semantic_index.sqlite3 avant reconstruction.')
        db.execute("INSERT OR REPLACE INTO meta VALUES('signature',?)",(sig,)); db.commit()
        total=src.execute('SELECT count(*) FROM passages p JOIN works w ON w.id=p.id').fetchone()[0]
        done={r[0] for r in db.execute('SELECT rid FROM vectors')}
        cursor=src.execute('SELECT p.rid,p.body FROM passages p JOIN works w ON w.id=p.id ORDER BY p.rid')
        added=0
        while True:
            rows=cursor.fetchmany(64)
            if not rows: break
            rows=[r for r in rows if r[0] not in done and r[1] and r[1].strip()]
            if limit is not None: rows=rows[:max(0,limit-added)]
            if not rows:
                if limit is not None and added>=limit: break
                continue
            arr=encode([r[1] for r in rows]); assert len(arr)==len(rows)
            db.executemany('INSERT OR REPLACE INTO vectors VALUES(?,?,?)',[(r[0],hashlib.sha256(r[1].encode()).hexdigest(),v.astype('<f4').tobytes()) for r,v in zip(rows,arr)])
            db.commit(); added+=len(rows)
            print(f'Index : {len(done)+added}/{total} | {time.monotonic()-start:.1f} s',flush=True)
            if limit is not None and added>=limit: break
        return len(done)+added,total

def search(q,k=5,mode="fusion"):
    import numpy as np
    if not INDEX.exists(): return 'Index absent. Lancez semantic_engine.py --build.'
    engine(); qv=encode([q],True)[0]
    with index() as db, source() as src:
        old=db.execute("SELECT v FROM meta WHERE k='signature'").fetchone()
        if not old or old[0]!=signature(): return 'Index absent ou périmé.'
        best=[]; count=0
        cur=db.execute('SELECT rid,vec FROM vectors')
        while True:
            rows=cur.fetchmany(2048)
            if not rows: break
            mat=np.stack([np.frombuffer(r[1],dtype='<f4') for r in rows]); scores=mat@qv
            best=sorted(best+[(float(v),r[0]) for v,r in zip(scores,rows)],reverse=True)[:80]; count+=len(rows)
        words=list(dict.fromkeys(re.findall(r'[^\W_]+',q.lower())))[:20]
        lex=[]
        if words:
            match=' OR '.join('"'+w+'"' for w in words if len(w)>2 and w not in {'les','des','une','dans','pour','avec','que','qui','sur','par','est','pas'})
            if match: lex=[r[0] for r in src.execute('SELECT p.rid FROM search JOIN passages p ON p.rid=search.rowid JOIN works w ON w.id=p.id WHERE search MATCH ? ORDER BY bm25(search) LIMIT 80',(match,))]
        ranks={}
        for ids in ([r[1] for r in best],lex):
            for i,rid in enumerate(ids,1): ranks[rid]=ranks.get(rid,0)+1/(60+i)
        total=src.execute('SELECT count(*) FROM passages p JOIN works w ON w.id=p.id').fetchone()[0]
        out=[f'Recherche hybride : {count}/{total} passages vectorisés. Les scores ne prouvent pas la pertinence.']
        candidates=sorted(ranks,key=ranks.get,reverse=True)[:80]
        base=candidates[:]
        try:
            from reranker_engine import rank
            rows=[]
            for rid in candidates:
                row=src.execute('SELECT body FROM passages WHERE rid=?',(rid,)).fetchone()
                if row and row[0]: rows.append((rid,row[0]))
            if mode != "base":
                neural=rank(q,rows)
                from semantic_fusion import blend
                candidates=neural if mode=="neural" else blend(base,neural)
                out.append("Mode : "+mode+" (scores non calibrés).")
            else:
                out.append("Mode : recherche hybride sans reclassement.")
        except Exception as exc:
            out.append('Reclassement indisponible, recherche hybride conservée : '+str(exc))
        for rid in candidates[:k]:
            r=src.execute('SELECT w.author,w.title,p.section,p.seq,p.body FROM passages p JOIN works w ON w.id=p.id WHERE p.rid=?',(rid,)).fetchone()
            if r: out.append(f'[A:{rid}] {r[0]} — {r[1]} | {r[2]} | passage {r[3]}\n{r[4][:1200]}')
        return '\n\n'.join(out)

def route(prompt):
    if prompt.startswith('/semantic_compare '):
        q=prompt[len('/semantic_compare '):].strip()
        return '\n\n'.join('=== '+mode+' ===\n'+search(q,3,mode) for mode in ('base','neural','fusion'))
    m=re.match(r'^\s*(?:/semantic\s+|recherche sémantique\s*:\s*|trouve des passages (?:sur|évoquant)\s+)(.+)$',prompt,re.I|re.S)
    return search(m[1].strip()) if m else None

if __name__=='__main__':
    if '--build' in sys.argv:
        print('Indexation terminée :',build())
    elif '--pilot' in sys.argv:
        print('Index pilote :',build(128)); print(search('la douleur de perdre un être aimé'))
    else: print(search(' '.join(sys.argv[1:]) or 'la solitude'))
