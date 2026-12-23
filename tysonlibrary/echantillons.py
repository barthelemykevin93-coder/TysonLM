"""Fenêtres déterministes. Les entrées SQLite ne sont décompressées qu'à la demande."""
from collections import Counter, defaultdict
import hashlib
import json
import random
import zlib
from .traiter import ROOT, BLOCK, INDEX, author_key, tokenize
from .rapport import named

WIDTH = 128
SEED = 26012
AUX = ROOT.parent/'runs/v037/train.json'


def window(db, uid, start, size):
    if start < 0 or not 1 <= size <= 513:
        raise ValueError('Fenêtre invalide')
    lo = start // BLOCK
    end = start+size
    hi = (end-1)//BLOCK
    blocks = db.execute('SELECT seq,data FROM chunks WHERE id=? AND seq BETWEEN ? AND ? ORDER BY seq',
                        (uid,lo,hi))
    data = b''.join(zlib.decompress(b) for _, b in blocks)
    data = data[start%BLOCK:start%BLOCK+size]
    if len(data)!=size:
        raise ValueError('Fenêtre incomplète '+uid)
    return data


class Samples:
    def __init__(self,db,frozen=None):
        self.db = db
        self.groups = defaultdict(list)
        self.catalog = {}
        # Une extension ultérieure de l'index ne change pas la population d'un essai repris.
        people = defaultdict(set)
        candidates = []
        for (text,) in db.execute('SELECT record FROM library ORDER BY id'):
            r = json.loads(text)
            uid = r['id']
            if frozen is not None and uid not in frozen:
                continue
            self.catalog[uid] = [r['tokens_sha256'],r['split'],r['source']]
            if r['split']=='train':
                category = 'theatre' if r['source']=='fre' else 'prose'
                self.groups[category].append((uid,r['tokens']))
            for a in r['authors']:
                people[author_key(a)].add(r['split'])
            if r['split']!='train' and len(r['authors'])==1 and named(r['author']):
                candidates.append((r['split'],author_key(r['author']),uid,r['tokens']))
        if frozen is not None and self.catalog!=frozen:
            raise ValueError('Instantané de bibliothèque différent')
        for split,author,uid,n in candidates:
            if len(people[author])==1:
                self.groups[split].append((uid,n))
        # Deux catégories publiques du fichier d'entraînement historique, aucune conversation privée.
        for r in json.loads(AUX.read_bytes()):
            if r['kind'] not in ('social','lexique','grammaire'):continue
            data = tokenize(r['prefix']+r['a']+'\t')
            if 25<=len(data)<=WIDTH+1 and INDEX[ord('~')] not in data:
                key='social' if r['kind']=='social' else 'langue'
                self.groups[key].append((hashlib.sha256(data).hexdigest(),data))
        if not all(self.groups[k] for k in ('prose','theatre','social','langue','test','validation')):
            raise ValueError('Ensemble vide')

    def draw(self,rng,key):
        for _ in range(100):
            uid,n = rng.choice(self.groups[key])
            if isinstance(n,bytes):return n,[key,uid,0,len(n)-1]
            # Marge pour ne pas commencer ni finir à l'intérieur d'un échappement Unicode.
            start = rng.randrange(8,n-WIDTH-8)
            data = window(self.db,uid,start-8,WIDTH+17)
            if INDEX[ord('~')] in data or 0 in data:
                continue
            return data[8:-8],[key,uid,start,WIDTH]
        raise ValueError('Trop de symboles hors alphabet')

    def training(self,step):
        rng = random.Random(SEED+step)
        kinds = ['prose']*6+['theatre','social','langue']
        if step%5<3:kinds.append('langue')
        return [self.draw(rng,k) for k in kinds]

    def evaluation(self,split,n):
        rng = random.Random(SEED-1 if split=='validation' else SEED-2)
        return [self.draw(rng,split) for _ in range(n)]


def coverage(spans):
    counts, intervals = Counter(),defaultdict(list)
    for k,uid,start,n in spans:
        counts[k]+=n
        if k in ('prose','theatre'):
            intervals[uid].append((start+1,start+n+1))
    unique=0
    for blocks in intervals.values():
        end=0
        for a,b in sorted(blocks):
            unique+=max(0,b-max(end,a))
            end=max(b,end)
    return dict(targets=dict(counts),total=sum(counts.values()),unique_library=unique,works=len(intervals))
