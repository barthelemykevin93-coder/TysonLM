"""Données, masques et évaluation de développement. Ne charge jamais TysonBench."""
from collections import Counter, defaultdict
from statistics import mean
from time import perf_counter
import math
import random

import torch
from torch.nn import functional as F
from chat033 import Engine, DEFAULTS, MODELS
from corpus031 import CHARS, BASE, project
from donnees035 import works
from donnees036 import codec
from .commun import OUT, SEED, read_json, write_json, guard, sha
from .mesures import prompt, nll, agreement, example, greedy
from .parole import (INDEX, VOCAB, encode, collate, make_vocab, generate_many,
                    TysonParole, MARK)

# Le mélange désigne des cibles non masquées. Les fréquences de lots sont corrigées
# d'après leur longueur et le nombre d'occurrences utiles par famille.
KINDS = ('social','contexte','lexique','grammaire','littérature')
MIX = (.35,.20,.15,.10,.20)
LEARN = [(.24,.07,.17,.24,.28), (.24,.09,.31,.16,.20), (.51,.12,.13,.09,.15),
         (.32,.39,.09,.08,.12), (.44,.19,.09,.07,.21)]


def schedule(strategy,step):
    return MIX if strategy=='melange' or step>250 else LEARN[(step-1)//50]


def dec_batch(answers):
    seq=[torch.tensor([INDEX[ch] for ch in ' '+project(a)+'\t']) for a in answers]
    if not answers or any(not a or '\t' in a or len(a)>501 for a in answers):
        raise ValueError('Réponse invalide')
    length=max(len(s) for s in seq)-1
    x=torch.zeros((len(seq),length),dtype=torch.long)
    y=torch.full_like(x,-100)
    for i,ids in enumerate(seq):
        x[i,:len(ids)-1]=ids[:-1]
        y[i,:len(ids)-1]=ids[1:]
    return x,y


def score_tokens(m,x,y,state):
    return F.nll_loss(m.dialogue(x,state).transpose(1,2),y,reduction='none')


def loss_data(m,b):
    if b['book']:
        return F.cross_entropy(m(b['x']).transpose(1,2),b['y']),{}
    state=m.condition(b['features'])
    _,raw,gate,pointer,_,_=state
    x,y=b['x'],b['y']
    costs=score_tokens(m,x,y,state)
    # Pondération par ligne, le premier caractère doit dépendre de la question.
    target=(costs.sum(1)+1.5*costs[:,0])/((y!=-100).sum(1)+1.5)
    intent=F.cross_entropy(raw,b['labels'])
    slot=b['copy']>=0
    switch=F.binary_cross_entropy_with_logits(gate,slot.float())
    select=F.cross_entropy(pointer[slot],b['copy'][slot]) if slot.any() else raw.new_zeros(())
    return (target.mean()+.27*intent+.13*switch+.15*select,
            dict(nll=float(costs.detach().sum()/b['useful']),group=float(intent.detach()),
                 gate=float(switch.detach()),pointer=float(select.detach())))


class Curriculum:
    def __init__(self):
        self.rows=read_json(OUT/'train.json')
        self.val=read_json(OUT/'validation.json')
        self.prefixes=[prompt(item['q']) for item in self.val]
        self.answers=[item['a'] for item in self.val]
        self.vocab=make_vocab([r['prefix'] for r in self.rows])
        # Une étiquette numérique de supervision auxiliaire pour des réalisations équivalentes.
        # Aucun texte cible dans le vocabulaire auxiliaire ni dans l'export.
        labels={a:i+1 for i,a in enumerate(sorted(set(r['a'] for r in self.rows if not r['slot'])))}
        self.classes=len(labels)+1
        self.groups=defaultdict(list)
        self.enc=[]
        self.lengths=[]
        self.slots=[]
        self.labels=[]
        for i,r in enumerate(self.rows):
            self.groups[r['kind']].append(i)
            f=encode(r['prefix'],self.vocab)
            ptr=-1
            if r['slot']:
                ptr=next((j for j,(word,*_) in enumerate(f[1]) if word+'.'==r['a']),-1)
                if ptr<0:
                    raise ValueError(r)
            self.slots.append(ptr)
            self.labels.append(0 if r['slot'] else labels[r['a']])
            self.enc.append(f)
            self.lengths.append(len(project(r['a']))+1)
        self.costs={k:mean(self.lengths[i] for i in v) for k,v in self.groups.items()}
        self.docs=[]
        self.books=[]
        for work in works():
            if work['split']=='test':
                continue
            path=BASE/'prepares'/(work['id']+'.ids')
            if sha(path)!=work['ids_sha256']:
                raise ValueError('Source littéraire altérée')
            doc=torch.frombuffer(bytearray(path.read_bytes()),dtype=torch.uint8)
            if work['split']=='train' and len(doc)>512:
                self.docs.append(doc)
            elif work['split']=='validation':
                self.books.append(torch.stack([doc[j:j+65].long() for j in range(10,640011,10000)
                                               if j+65<=len(doc)]))
        if not self.books:
            raise ValueError('Sans validation littéraire')
        self.doc_sizes=list(map(len,self.docs))

    def supervised(self,idx):
        x,y=dec_batch([self.rows[i]['a'] for i in idx])
        return dict(book=False,x=x,y=y,features=collate([self.enc[i] for i in idx]),
                    labels=torch.tensor([self.labels[i] for i in idx]),
                    copy=torch.tensor([self.slots[i] for i in idx]),
                    tokens=sum(len(self.rows[i]['prefix'])+self.lengths[i]-1 for i in idx),
                    used=Counter({k:sum(self.lengths[i] for i in idx if self.rows[i]['kind']==k) for k in KINDS}),
                    useful=int((y!=-100).sum()),indices=idx)

    def book(self,step,rng,small):
        t=256 if step%5==1 else 128
        n=1 if small else 256//t
        lines=[]
        for doc in rng.choices(self.docs,self.doc_sizes,k=n):
            pos=rng.randrange(len(doc)-t)
            lines.append(doc[pos:pos+t+1])
        ids=torch.stack(lines).long()
        return dict(book=True,x=ids[:,:-1],y=ids[:,1:],tokens=n*t,useful=n*t,
                    used=Counter({'littérature':n*t}),indices=[])

    def draw(self,step,strategy,small=False,batch_size=22):
        rng=random.Random(SEED*100000+step)
        proportions=schedule(strategy,step)
        # 60 % des cibles littéraires dans les livres historiques, le reste en narration courte.
        book_rate=proportions[-1]*.60
        target=proportions[:-1]+(proportions[-1]-book_rate,)
        weights=[f/self.costs[k] for k,f in zip(KINDS,target)]
        b=batch_size//2 if small else batch_size
        expected=b*sum(target)/sum(weights)
        chance=(book_rate*expected)/(book_rate*expected+(1-book_rate)*(128 if small else 256))
        if rng.random()<chance:
            return self.book(step,rng,small)
        indices=[]
        for k in rng.choices(KINDS,weights,k=b):
            i=rng.choice(self.groups[k])
            while i in indices:
                i=rng.choice(self.groups[k])
            indices.append(i)
        return self.supervised(indices)

    @torch.inference_mode()
    def literature(self,m):
        vals=[]
        for b in self.books:
            for a in b.split(16):
                vals.append((F.cross_entropy(m(a[:,:-1]).transpose(1,2),a[:,1:]).item(),len(a)))
        return sum(v*n for v,n in vals)/sum(n for v,n in vals)/math.log(2)


@torch.inference_mode()
def conditional_nll(m,prefixes,answers):
    if not isinstance(m,TysonParole):
        c=codec()
        return nll(m,[example(c,p,a) for p,a in zip(prefixes,answers,strict=True)])
    values=[]
    for i in range(0,len(prefixes),16):
        ps=prefixes[i:i+16]
        state=m.prepare(ps)
        x,y=dec_batch(answers[i:i+16])
        costs=score_tokens(m,x,y,state)
        values.extend(zip(costs.sum(1).tolist(),(y!=-100).sum(1).tolist()))
    return values


def weighted(pairs):
    return sum(a for a,n in pairs)/sum(n for a,n in pairs)


@torch.inference_mode()
def validate(m,data):
    m.eval()
    prefixes,answers=data.prefixes,data.answers
    values=conditional_nll(m,prefixes,answers)
    foil=conditional_nll(m,prefixes[13:]+prefixes[:13],answers)
    results=(generate_many(m,prefixes) if isinstance(m,TysonParole) else greedy(m,codec(),prefixes,56))
    rows=[]
    for r,(a,n),(b,_),(text,reason) in zip(data.val,values,foil,results,strict=True):
        rows.append(dict(q=r['q'],a=r['a'],category=r['category'],text=text,reason=reason,
                    exact=text==r['a'] and reason=='fin',agreement=agreement(text,r['a']),delta=b-a,loss=a/n))
    tok=weighted(values)
    lit=data.literature(m)
    lex=mean(r['loss'] for r in rows if r['category'] in ('lexique','grammaire'))
    hits=sum(r['exact'] for r in rows)
    similarity=mean(r['agreement'] for r in rows)
    condition=mean(r['delta']>0 for r in rows)
    # Mot à mot et appariement sont des indices de validation, pas des notes de pertinence.
    conversation=tok-.95*similarity-.75*hits/len(rows)-.6*condition
    result=dict(nll=tok,bpc=lit,lexical=lex,hits=hits,agreement=similarity,association=condition,
                chat=conversation,global_score=conversation+.2*lex+.7*lit,rows=rows)
    if not all(math.isfinite(x) for k,x in result.items() if k!='rows'):
        raise ArithmeticError('Validation non finie')
    m.train()
    return result
