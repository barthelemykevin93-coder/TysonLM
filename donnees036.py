"""Exemples natifs et paires symétriques. Aucun accès à la base de chat."""
from collections import Counter
import json, random
from entrainement035 import Stream,CHARS,Codec,ROOT,OUT as OLD,BASE,sha,project,sequences,batch
from donnees035 import manual,key
from conversation034 import parse
from donnees import normalize
from reference036 import OUT,write

DIALOG=ROOT/'dialogues036.txt'
PAIRS=ROOT/'paires036.txt'
def codec():
    return Codec(dict(kind='char',pieces=CHARS))

def read_pairs(path=PAIRS):
    sets={'train':[],'val':[],'test':[]}
    families=set()
    for line in path.read_text(encoding='utf8').splitlines():
        s,f,q,a,p,b=[normalize(x.strip()) for x in line.split(';')]
        if f in families or key(q)==key(p) or key(a)==key(b):
            raise ValueError(f)
        families.add(f)
        for t in (q,a,p,b):
            if not t or not t.isprintable() or 'Moi :' in t or 'TysonLM :' in t:
                raise ValueError(t)
        if '|' in a+b or any(len(u.split('|')) not in (1,3) or '' in u.split('|') for u in (q,p)):
            raise ValueError(f)
        sets[s].append((f,q,a,p,b))
    return sets

def target(c,q,a):
    parts=q.split('|')
    turns=list(zip(parts[::2],parts[1::2]+[a]))
    row=list(sequences(c,turns))[-1]
    if len(parts)==3 and c.decode(row[0]).count('Moi : ')!=2:
        raise ValueError('Contexte perdu')
    return row

def symmetric(c,row):
    _,q,a,p,b=row
    return [target(c,u,v) for u,v in [(q,a),(p,a),(p,b),(q,b)]]

def build():
    dialogs=parse(DIALOG.read_text(encoding='utf8').splitlines())['train']
    sets=read_pairs()
    c=codec()
    owners={}
    def register(s,q):
        sig=key(q)
        if owners.setdefault(sig,s)!=s:
            raise ValueError('Fuite '+q)
    for s,docs in manual().items():
        for _,_,turns in docs:
            for q,a in turns:
                register(s,q)
    for r in json.loads((OLD/'pairs.json').read_bytes()):
        register(r['split'],r['user'])
    for row in json.loads((ROOT/'contrastes035.json').read_bytes()):
        for i in [1,2,4,5]:
            register('test',row[i])
    for _,_,turns in dialogs:
        for q,a in turns:
            register('train',q)
    for s,rows in sets.items():
        for f,q,a,p,b in rows:
            register(s,q)
            register(s,p)
    return dialogs,sets

def fingerprint():
    return {p.name:sha(p) for p in (DIALOG,PAIRS,OLD/'data.json',OLD/'last.pt',ROOT/'contrastes035.json')}

class Corpus(Stream):
    def __init__(self):
        super().__init__()
        c=codec()
        docs,pairs=build()
        self.new=[r for _,_,turns in docs for r in sequences(c,turns)]
        self.short['train'].extend(self.new)
        self.ranks={s:[symmetric(c,row) for row in pairs[s]] for s in ('train','val')}
        self.stats=dict(added=len(docs),multiturn=sum(len(t)>1 for _,_,t in docs),
                        categories=dict(Counter(cat for cat,f,_ in docs)),
                        contrasts={s:len(rows) for s,rows in pairs.items()},
                        total_short_turns=len(self.short['train']),literary_pairs=len(self.pairs['train']),
                        literary_tokens=sum(self.lengths),hashes=fingerprint())
        for name,rows in [('new',self.new),('conditional',[x for r in self.ranks['train'] for x in r[::2]])]:
            n=sum(len(x) for x,y,j in rows)
            a=sum(len(y)-j for x,y,j in rows)
            self.stats[name]=dict(rows=len(rows),tokens=n,active=a,maxlen=max(len(x) for x,y,j in rows))
        self.validation[1]=batch(self.pairs['val'][::16][:12],'B')
        self.valrank=[batch([x for r in self.ranks['val'][i:i+2] for x in r],'B') for i in range(0,len(self.ranks['val']),2)]

    def draw(self,i,mode,small):
        rng=random.Random(360000+i)
        # 10 cases par cycle. Les formes jumelées restent toujours dans le même lot.
        j=(i-1)%10
        if j==3 or (j==8 and mode=='mixte'):
            data=[x for r in rng.sample(self.ranks['train'],1 if small else 2) for x in r]
            kind='contraste'
        elif j==6 or (j==1 and mode=='mixte'):
            data=rng.sample(self.short['train'],2 if small else 4)
            kind='court'
        elif j==9 or (mode=='base' and j==4):
            data=rng.sample(self.pairs['train'],1 if small else 3)
            kind='roman'
        else:
            t=512 if i%11==0 else 256 if i%3==0 else 128
            lines=[]
            for doc in rng.choices(self.docs,self.lengths,k=max(1,(256 if small else 512)//t)):
                p=rng.randrange(len(doc)-t)
                lines.append((doc[p:p+t],doc[p+1:p+t+1],0))
            data=lines
            kind='texte'
        x,y=batch(data,'B')
        return kind,x,y,sum(len(x) for x,y,j in data)

if __name__=='__main__':
    data=Corpus()
    write('corpus.json',data.stats)
    print(data.stats)
