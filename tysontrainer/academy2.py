import unicodedata
from tysonlibrary.traiter import tokenize, CHARS
VERSION = 2

def corrupt(s,rng):
    a=unicodedata.normalize('NFD',s)
    variants=[''.join(c for c in a if unicodedata.category(c)!='Mn'),s[0].lower()+s[1:],s.rstrip('.!?')]
    pos=[i for i in range(1,len(s)-1) if s[i-1:i+2].isalpha()]
    if pos:
        i=rng.choice(pos)
        variants.append(s[:i]+s[i+1:])
    variants=[v for v in variants if v and v!=s]
    return rng.choice(variants) if variants else None

def exercise(sentences,rng,length=128):
    for _ in range(30):
        a=rng.choice(sentences)[1].strip()
        if not 15<=len(a)<=55: continue
        d=corrupt(a,rng)
        if not d: continue
        q='Corrige : '+d+' : '
        prefix=tokenize(q)
        b=tokenize(q+a+chr(9))
        if len(b)>length or len(b)<=len(prefix) or not b.startswith(prefix) or CHARS.index('~') in b or 0 in b[:-1]: continue
        return b,len(prefix)-1,None
    return None
