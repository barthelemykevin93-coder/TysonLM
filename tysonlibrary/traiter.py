"""Alexandria. Sélection, contrôle et indexation incrémentale, une œuvre par transaction."""
from .catalogue import ROOT,META,ET,Counter,space,year,norm,tag,read,write,digest
from corpus031 import CHARS,WORD,project,sha
from collections import defaultdict
from contextlib import ExitStack,closing
import json,re,sqlite3,sys,unicodedata,zipfile,zlib,time,shutil,hashlib,psutil
from pathlib import Path
DB=ROOT/'indexes/bibliotheque.db'
TOK=sha(json.dumps(CHARS,ensure_ascii=False).encode())
INDEX={ord(c):i for i,c in enumerate(CHARS)}
BLOCK=65536
PRIORITY='notredamedeparis lecomtedemontecristo lestroismousquetaires vingtansapres germinal lassommoir nana labetehumaine aubonheurdesdames leperegoriot eugeniegrandet illusionsperdues splendeursetmiseresdescourtisanes belami unevie pierreetjean lehorla madamebovary leducationsentimentale lerougeetlenoir l achartreusedeparme vingtmillelieuessouslesmers voyageaucentredelaterre letourdumondeenquatrevingtsjours lilemysterieuse michelstrogoff arsenelupin lemysteredelachambrejaune lefantomedelopera cyranodebergerac candide zadig leslettrespersanes lesconfessions lestravailleursdelamer ducoted echezswann legrandmeaulnes lamareaudiable latulipenoire'.replace(' l ach',' lach').replace('ducoted e','ducotede').split()
KEYS='hugo dumas zola balzac maupassant verne flaubert stendhal sand moliere racine corneille lafontaine voltaire diderot rousseau montesquieu chateaubriand gautier musset vigny baudelaire rimbaud verlaine proust anatolefrance franceanatole daudet rostand leblanc leroux mirbeau merimee nerval sue feval'.split()
def open_db(path=DB):
    db=sqlite3.connect(path)
    db.row_factory=sqlite3.Row
    db.executescript("""
    PRAGMA foreign_keys=ON;
    PRAGMA cache_size=-16000;
    PRAGMA temp_store=FILE;
    CREATE TABLE IF NOT EXISTS works(id TEXT PRIMARY KEY,title TEXT,author TEXT,period TEXT,genre TEXT,
      split TEXT,source TEXT,tokens INTEGER,signature TEXT UNIQUE,record TEXT,normalized TEXT);
    CREATE TABLE IF NOT EXISTS chunks(id TEXT REFERENCES works,seq INTEGER,data BLOB,PRIMARY KEY(id,seq)) WITHOUT ROWID;
    CREATE TABLE IF NOT EXISTS rejected(id TEXT PRIMARY KEY,reason TEXT);
    CREATE TABLE IF NOT EXISTS held(id TEXT PRIMARY KEY,reason TEXT);
    CREATE VIEW IF NOT EXISTS library AS SELECT * FROM works WHERE id NOT IN (SELECT id FROM held);
    CREATE VIRTUAL TABLE IF NOT EXISTS lexicon USING fts5vocab(search,'row');
    CREATE TABLE IF NOT EXISTS passages(rid INTEGER PRIMARY KEY,id TEXT REFERENCES works,section TEXT,seq INTEGER,body TEXT);
    CREATE INDEX IF NOT EXISTS sections ON passages(id,seq);
    CREATE VIRTUAL TABLE IF NOT EXISTS search USING fts5(body,content='passages',content_rowid='rid',tokenize='unicode61 remove_diacritics 2');
    CREATE TABLE IF NOT EXISTS fingerprints(value INTEGER,id TEXT,PRIMARY KEY(value,id)) WITHOUT ROWID;
    CREATE TABLE IF NOT EXISTS configs(key TEXT PRIMARY KEY,value TEXT);
    """)
    db.execute('INSERT OR IGNORE INTO configs VALUES(?,?)',('tokenizer',TOK))
    if db.execute('SELECT value FROM configs WHERE key=?',('tokenizer',)).fetchone()[0]!=TOK:raise ValueError('Tokenizer différent')
    db.commit()
    return db
def author_key(name):
    return norm(' '.join(reversed(name.split(','))))
def group(r):
    s=author_key(r['author'])
    if 'maupassant' in s:return 'test'
    if 'flaubert' in s:return 'validation'
    if any(w in s for w in ['victorhugo','alexandredumas','emilezola','marcelproust','sandgeorge','georgesand','gastonleroux','leblancmaurice','mauriceleblanc','alainfournier']):return 'train'
    # Les coauteurs et anonymes ne sont pas retenus comme auteurs inédits.
    if len(r['authors'])>1 or 'anonym' in s:return 'train'
    return ('test','validation')[z] if (z:=zlib.crc32(s.encode())%10)<2 else 'train'
def classify(r):
    title=norm(r['title'])
    g=norm(' '.join(r['genres']))
    if r['source']=='pg':return r['genre']
    if r['source']=='fre':
        for k,v in [('tragicomed','Tragi-comédie'),('traged','Tragédie'),('comed','Comédie'),('opera','Opéra'),('drame','Drame')]:
            if k in g:return v
        return 'Théâtre'
    if title in ('candide','zadig','micromegas'):return 'Conte philosophique'
    if title.startswith('lettres'):return 'Épistolaire'
    for k,v in [('policier','Policier'),('fantastique','Fantastique'),('autobiograph','Autobiographie'),('aventure','Aventure'),('historique','Roman historique'),('naturaliste','Naturalisme'),('psychologique','Roman psychologique'),('realiste','Réalisme'),('sciencefiction','Science-fiction'),('anticipation','Science-fiction'),('nouvelle','Nouvelle'),('conte','Conte'),('jeunesse','Jeunesse'),('epistolaire','Épistolaire')]:
        if k in g:return v
    return 'Roman'
def eligibility(r):
    if r['status']!='admissible':return False
    if fragment(r):return False
    if r['status']!='admissible' or r['translator'] is None and r['source']=='pg' and r['original']!='fr':return False
    if r['source']=='anr':
        if not (r['license']=='CC0-1.0' and r['death'] and r['death']<=1940):return False
        if 'saint-exup' in r['author'].lower() or 'apollinaire' in r['author'].lower():return False
    if r['source']=='fre' and r['license']!='CC BY-NC-SA 4.0':return False
    if r['source']=='rom' and not r['license'].startswith('domaine public'):return False
    if r['source']=='pg' and not r.get('verified'):return False
    if r['source'] not in ['rom','anr','fre','pg']:return False
    if re.search(r'(?i)\b(?:traduit|traduite|traduction|volume|tome|fragment|extrait|recueil|inachevé|anthologie|livraison|première partie|seconde partie|deuxième partie|iii|ii|iv|vi|vii|viii|ix)\b',r['title']):return False
    return True
def fragment(r):
    return bool(re.search(r'(?i)(?:\s+|\()([ivxl]+|[0-9]{1,2})\)?\s*(?:$|:)|\bsuite et fin\b',r['title']) or
                r['source']=='anr' and len(r['raw'])==1 and re.search(r'(?i)_(?:[ivxl]+|[0-9]{1,2})\.xml$',r['raw'][0]))

def clean(node):
    if tag(node.tag) in ('note','fw','pb','figure','reg','corr','expan','del','index','bibl','refNote'):return ''
    if tag(node.tag)=='lb':return ' '
    return (node.text or '')+''.join(clean(child)+(child.tail or '') for child in node)
def parse(raw):
    if b'<!ENTITY' in raw or len(raw)>15000000:raise ValueError('XML non accepté')
    root=ET.fromstring(raw.decode('utf-8-sig'))
    body=next((x for x in root.iter() if tag(x.tag)=='body'),None)
    if body is None:raise ValueError('corps absent')
    blocks=[]
    def walk(x):
        t=tag(x.tag)
        if t in ('note','fw','pb','figure','bibl','byline','trailer'):return
        if t in ('head','p','l','speaker','stage','ab','label','item','salute','signed','dateline','opener','closer','epigraph','argument') and not (t=='p' and len(x) and any(tag(c.tag) in ('p','l') for c in x)):
            s=space(clean(x))
            if s and not re.fullmatch(r'[-—]?\s*\d{1,4}\s*[-—]?',s):blocks.append((t,s))
            return
        if t=='div':
            typ=x.get('type','')
            heading=x.get('title') or ''
            if not any(tag(c.tag)=='head' for c in x) and (heading or typ in ('chapter','part','act','scene')):
                blocks.append(('head',space(heading) or typ+' '+x.get('n','')))
        if x.text and x.text.strip():blocks.append(('p',space(x.text)))
        for c in x:
            walk(c)
            if c.tail and c.tail.strip():blocks.append(('p',space(c.tail)))
    walk(body)
    return blocks
def assemble(volumes):
    paragraphs=[]
    sections=[]
    pos=0
    prev=''
    duplicates=0
    lines=0
    speeches=0
    for v,blocks in enumerate(volumes):
        if len(volumes)>1:sections.append((pos,'Volume '+str(v+1)))
        for t,p in blocks:
            p=unicodedata.normalize('NFC',p.strip())
            if not p:continue
            if prev==p and (len(p)>220 or t=='head'):
                duplicates+=1
                continue
            if t=='head':sections.append((pos,p[:230]))
            if t not in ('head','speaker'):lines+=1
            if t=='speaker' or p.startswith(('—','–','- ','«')):speeches+=1
            paragraphs.append(p)
            pos+=len(p)+2
            prev=p
    txt='\n\n'.join(paragraphs)
    if len(txt)<3500 or txt.count('\ufffd')>len(txt)/4000 or txt.count('Ã©')>4 or '*** START OF' in txt:raise ValueError('texte insuffisant ou corrompu')
    if len(re.findall(r'\b(?:le|la|une|les|et|de|je|des|du|un|en|que|est|il|ne|ma|qui|vous)\b',txt[:18000].lower()))<25:raise ValueError('langue non confirmée')
    return txt,sections,duplicates,min(1,speeches/max(1,lines))
def anchors(s):
    # Fenêtres ancrées sur des mots courants, stables sous décalage d'édition.
    words=space(s.lower().replace('’',"'"))
    return sorted({zlib.crc32(a.encode()) for a in re.findall(r' (?:que|dans|vous|mais|pour|elle) (.{72})',words)})[:200]
def scan_duplicates(db,samples):
    if len(samples)<8:return
    q='SELECT id,count(*) n FROM fingerprints WHERE value IN ('+','.join('?'*len(samples))+') GROUP BY id ORDER BY n DESC LIMIT 1'
    hit=db.execute(q,samples).fetchone()
    if hit and hit[1]>=max(6,len(samples)*.32):raise ValueError('quasi-doublon '+hit[0])
def chunks(s,sec):
    label='Ouverture'
    start=0
    for end,nxt in [*sec,(len(s),'')]:
        while start<end:
            cut=min(start+7300,end)
            if cut<end:
                stop=s.rfind('\n\n',start+2500,cut)
                if stop!=-1:cut=stop+2
            yield label,s[start:cut]
            start=cut
        label=nxt
def tokenize(s):
    return project(s).translate(INDEX).encode('latin1')
def ingest(db,r,volumes,rawsha):
    uid=r['id']
    title=norm(r['title'].split(':')[0])
    # Deux pièces françaises homonymes, signées d'Ouzicourt et Vigé, sont distinctes de Shakespeare.
    if r['id'] in ('pg-18143','pg-18179'):title+='shakespeare'
    if not title or db.execute('SELECT 1 FROM works WHERE normalized=?',(title,)).fetchone():raise ValueError('titre déjà retenu ou ambigu')
    s,sec,dupes,dialogue=assemble(volumes)
    signature=sha(s.encode())
    if db.execute('SELECT 1 FROM works WHERE signature=?',(signature,)).fetchone():raise ValueError('texte identique')
    fp=anchors(s)
    scan_duplicates(db,fp)
    # Contrôler aussi les éditions reprises sous forme de chapitres.
    parts=list(chunks(s,sec))
    markers=[zlib.crc32(p.strip().encode()) for _,p in parts if len(p.strip())>500]
    unique=set(markers)
    if len(markers)-len(unique)>max(1,.1*len(markers)):raise ValueError('sections dupliquées')
    if unique:
        hits=sum(db.execute('SELECT COUNT(*) FROM fingerprints WHERE value IN ('+','.join('?'*len(b))+')',b).fetchone()[0]
            for i in range(0,len(unique),300) if (b:=[-1-k for k in sorted(unique)[i:i+300]]))
        if hits>=max(1,len(unique)*.1):raise ValueError('passages communs')
    tok=tokenize(s)
    counts=Counter(m[0] for m in WORD.finditer(s.lower()))
    n=sum(counts.values())
    if n<550 or len(counts)<100:raise ValueError('trop court')
    genre=classify(r)
    record=dict(r,genre=genre,raw_sha256=rawsha,sha256=signature,tokens_sha256=sha(tok),tokenizer=TOK,
        chars=len(s),words=n,types=len(counts),diversity=len(counts)/n,dialogue=dialogue,tokens=len(tok),
        damaged=s.count('\ufffd'),exclude_windows='~FFFD~',
        split=group(r),status='indexé',sections=sec,paragraphs=s.count('\n\n')+1,duplicates=dupes,
        chapters=sum(bool(re.search(r'(?i)^(chapitre|chapter)\b',t)) for _,t in sec),
        scenes=sum(bool(re.search(r'(?i)^sc[eè]ne\b',t)) for _,t in sec))
    with db:
        db.execute('INSERT INTO works VALUES(?,?,?,?,?,?,?,?,?,?,?)',(uid,r['title'],r['author'],r['period'],genre,record['split'],r['source'],len(tok),signature,json.dumps(record,ensure_ascii=False),title))
        db.executemany('INSERT INTO fingerprints VALUES(?,?)',((k,uid) for k in fp+[-1-k for k in unique]))
        db.executemany('INSERT INTO chunks VALUES(?,?,?)',((uid,i//BLOCK,zlib.compress(tok[i:i+BLOCK],1)) for i in range(0,len(tok),BLOCK)))
        for seq,(label,p) in enumerate(parts):
            rid=db.execute('INSERT INTO passages(id,section,seq,body) VALUES(?,?,?,?)',(uid,label,seq,p)).lastrowid
            db.execute('INSERT INTO search(rowid,body) VALUES(?,?)',(rid,p))
    return record
def order(rows):
    groups=defaultdict(list)
    for r in rows:
        a=author_key(r['author'])
        p=norm(r['title'])
        priority=0 if any(p.startswith(k) for k in PRIORITY) else 1 if any(w in a for w in KEYS) else 2
        groups[a].append((priority,r))
    pool=[]
    for a,items in groups.items():
        for i,(p,r) in enumerate(sorted(items,key=lambda t:(t[0],t[1]['id']))):
            pool.append((0 if p==0 else i//(15 if p==1 else 2)+1,p,r['id'],r))
    return [r for _,_,_,r in sorted(pool)]
def resources():
    p=psutil.Process().memory_info()
    ram=psutil.virtual_memory().available
    if ram<600000000 or shutil.disk_usage(ROOT).free<4000000000:raise OSError('Ressources insuffisantes')
    return dict(peak=p.peak_wset,free=ram)
def run(target=1300):
    import msvcrt
    start=time.perf_counter()
    if not META.exists():
        from .catalogue import scan
        scan()
    allrows=read(META)
    with closing(open_db()) as db,ExitStack() as stack:
        lock=stack.enter_context((ROOT/'manifests/index.lock').open('a+b'))
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        archives={k:stack.enter_context(zipfile.ZipFile(ROOT/'raw'/(k+'.zip'))) for k in ('anr','fre','rom')}
        done={x[0] for x in db.execute('SELECT id FROM works UNION SELECT id FROM rejected')}
        totals=Counter(x[0] for x in db.execute('SELECT source FROM library'))
        ordered={k:order([r for r in allrows if r['source']==k and eligibility(r) and r['id'] not in done]) for k in archives}
        # Alterner les provenances même si le traitement est interrompu avant le palier.
        rank={'rom':.15,'fre':.44,'anr':.41}
        todo=sorted(((i+totals[k])/rank[k],k,r) for k,items in ordered.items() for i,r in enumerate(items))
        prev=sum(totals.values())
        print('Départ',prev,'candidats',len(todo),flush=True)
        for i,(_,k,r) in enumerate(todo):
            if sum(totals.values())>=target or (ROOT/'pause.txt').exists():break
            if i%10==0:res=resources()
            uid=r['id']
            try:
                raw=[archives[k].read(n) for n in r['raw']]
                ingest(db,r,[parse(b) for b in raw],[sha(b) for b in raw])
            except (ValueError,ET.ParseError,UnicodeError,zipfile.BadZipFile) as e:
                with db:db.execute('INSERT OR REPLACE INTO rejected VALUES(?,?)',(uid,str(e)))
                continue
            totals[k]+=1
            n=sum(totals.values())
            if n%50==0 or n==1:
                info=dict(count=n,by=totals,elapsed=round(time.perf_counter()-start,2),start=prev,**res)
                print(info,flush=True)
                write(ROOT/'reports/progression.json',info)
        with (ROOT/'reports/traitements.jsonl').open('a',encoding='utf8') as f:
            f.write(json.dumps(dict(count=sum(totals.values()),by=totals,start=prev,elapsed=time.perf_counter()-start,**resources()))+'\n')
        print(totals,flush=True)
if __name__=='__main__':run(int(sys.argv[1]) if len(sys.argv)>1 else 1300)
