"""Exercices tirés des seules œuvres d'entraînement et de TysonLex."""
from pathlib import Path
import json,re,random,collections,math
from contextlib import closing
from reveil import lexique as lex
from tysonlibrary.traiter import tokenize, CHARS,author_key
from tysonlibrary.acquerir import write

HOME=Path(__file__).resolve().parent
CACHE=HOME/'academy.json'
def prepare(db,data):
    if CACHE.exists():
        rows=json.loads(CACHE.read_bytes())
        if any(data.catalog[r[2]][1]!='train' for r in rows if r[2]):raise ValueError('Source Academy')
        return rows
    rows=[]
    freq=collections.Counter()
    seen=set()
    for uid,_ in data.groups['prose']+data.groups['theatre']:
        for seq,text in db.execute('select seq,body from passages where id=? and length(body)>800 order by seq limit 4',(uid,)):
            for s in re.split(r'(?<=[.!?])\s+',text):
                if not re.fullmatch(r'[A-ZÀÉÈÇÎÔÙ][^.!?\n\d]{25,115}[.!?]',s) or s in seen or '~' in ''.join(CHARS[i] for i in tokenize(s)):continue
                if any(c in s for c in '«»()[]_'):continue
                seen.add(s)
                freq.update(re.findall('[a-zà-öø-ÿœ]{4,}',s.lower()))
                kind='subordonnée' if re.search(r'\b(que|qui|dont|quand)\b',s) else 'coordonnée' if re.search(r'\b(et|mais|ou)\b',s) else 'courte' if len(s)<55 else 'longue'
                rows.append(['phrase',s,uid,seq,kind])
                break
    with closing(lex.connect(lex.DB)) as d,closing(lex.connect(lex.SYN)) as syn:
        for w,n in freq.most_common(1600):
            if n<2 or not d.execute('select 1 from words where k=?',(w,)).fetchone():continue
            def add(q,a,kind):
                if a and len(q+a)<125 and not any(x in q+a for x in '\t\n�'):
                    rows.append([q,a,None,n,kind])
            add('Complète '+w[:-2]+'… : ',w,'terminaison')
            if w!=lex.plain(w):add('Orthographe de '+lex.plain(w)+' : ',w,'accent')
            f=d.execute('select * from forms where k=? order by freq desc limit 1',(w,)).fetchone()
            if f:
                tags=' '.join(filter(None,[f[k] for k in ('pos','mood','tense','person','gender','number')]))
                add(f['lemma']+' ('+tags+') : ',w,'flexion')
            e=d.execute('select senses from entries where k=? order by freq desc limit 1',(w,)).fetchone()
            if e:
                for s in json.loads(e[0])[:1]:
                    if isinstance(s,str) and 12<len(s)<85:add('Un sens de '+w+' : ',s,'définition')
            e=syn.execute('select terms from syn where k=? limit 1',(w,)).fetchone()
            if e and json.loads(e[0]):add('Synonyme possible de '+w+' : ',json.loads(e[0])[0],'synonyme')
    write(CACHE,rows)
    return rows

class School:
    def __init__(self,db,data):
        rows=prepare(db,data)
        self.sent=[r for r in rows if r[2]]
        self.words=[r for r in rows if not r[2]]
        self.data=data
        self.db=db
        self.auth={}
        for uid,a,g,p in db.execute("select id,author,genre,period from library where split='train'"):
            self.auth[uid]=(author_key(a),g,p)
        self.groups={}
        for k in ('prose','theatre'):
            groups=collections.defaultdict(list)
            for pair in data.groups[k]:groups[self.auth[pair[0]][0]].append(pair)
            self.groups[k]=list(groups.values())

    def draw(self,k,rng,level,length):
        from tysonlibrary.echantillons import window
        if k in (0,3):
            groups=self.groups['prose' if k==0 else 'theatre']
            for _ in range(60):
                uid,n=rng.choice(rng.choice(groups))
                start=rng.randrange(8,n-length-8)
                b=window(self.db,uid,start-8,length+17)
                if CHARS.index('~') in b or 0 in b:continue
                return b[8:-8],0,(uid,start+1,length)
            raise ValueError('Fenêtres corrompues')
        if k==1:
            _,s,uid,seq,kind=rng.choice(self.sent)
            if level<3 and len(s)>80:s=rng.choice(self.sent)[1]
            if rng.random()<.35:
                m=rng.choice(list(re.finditer(r'\b\w+\b',s)))
                q=s[:m.start()]+'…'+s[m.end():]+' : '
                a=m.group()
                return tokenize(q+a+'\t'),len(tokenize(q))-1,None
            return tokenize(s+'\t'),0,None
        q,a,_,_,_=self.words[rng.randrange(max(1,len(self.words)*level//5))]
        return tokenize(q+a+'\t'),len(tokenize(q))-1,None
