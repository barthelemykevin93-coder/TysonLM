"""D37. Encodeur de question appris, préfixe continu pour D et distribution de copie.

Aucune réponse textuelle, classe-to-texte, règle de salutation ni base de conversations
dans ce module. À l'inférence seuls importent le préfixe, les poids et le vocabulaire.
"""
from collections import Counter
import math
import re
import unicodedata
import torch
from torch import nn
from torch.nn import functional as F
from corpus031 import CHARS
from modele035 import ARCH, TysonD

MARK = '\nTysonLM : '
USER = 'Moi : '
VOCAB = len(CHARS)
INDEX = {t:i for i,t in enumerate(CHARS)}
WORD = re.compile(r"[^\W_]+",re.UNICODE)
DIM = 128
CONTROL = 4
HIDDEN = ARCH['dim']


def norm(t):
    return ''.join(c for c in unicodedata.normalize('NFD',t.casefold()) if not unicodedata.combining(c))


def split(prefix):
    if not prefix.endswith(MARK) or not 1<=len(prefix)<=512:
        raise ValueError('Préfixe de dialogue invalide')
    parts=prefix[:-len(MARK)].split(USER)
    doc=parts[0] if len(parts)>1 else ''
    body=parts[-1]
    memory=WORD.findall(doc)
    query=WORD.findall(body)
    history=[]
    for part in parts[1:-1]:
        user,_,bot=part.partition(MARK)
        history.extend([(1,WORD.findall(user)),(2,WORD.findall(bot))])
    return memory,history,query


def signals(prefix):
    memory,history,query=split(prefix)
    features=Counter()
    q=list(map(norm,query))
    for w in set(q):
        features['w'+w]=1.
        t='^'+w+'$'
        for n in (3,4):
            for i in range(len(t)-n+1):
                features['g'+t[i:i+n]]=.27
    for a,b in zip(q,q[1:]):
        features['b'+a+' '+b]=.84
    if memory:
        features['d'+norm(memory[0])]=1.8
    for kind,old in history[-2:]:
        for w in old:
            features[str(kind)+norm(w)]=.5 if len(q)<5 else .12
    if '?' in prefix[:-len(MARK)].rsplit(USER,1)[-1]:
        features['?']=.32
    features['*']=.12
    return features


def make_vocab(texts):
    df=Counter()
    labels=set()
    for prefix in texts:
        df.update(signals(prefix).keys())
        labels.update('w'+norm(w) for w in WORD.findall(prefix))
    labels.update(k for k,n in df.items() if n>=2)
    labels.add('*')
    return {k:[i+1,max(.4,min(2.6,math.sqrt(math.log((len(texts)+2)/(df[k]+1)))))]
            for i,k in enumerate(sorted(labels))}


def encode(prefix,vocab):
    """Les indices des candidats viennent du préfixe seul, sans les cibles."""
    memory,history,q=split(prefix)
    feats=[]
    for k,v in sorted(signals(prefix).items()):
        if k in vocab:
            ix,scale=vocab[k]
            feats.append((ix,v*scale))
    candidates=[]
    for role,ws in [(3,memory),*history,(0,q)]:
        for i,w in enumerate(ws):
            ids=[vocab.get('w'+norm(ws[j]),(0,))[0] if 0<=j<len(ws) else 0
                 for j in (i-3,i-2,i-1,i,i+1,i+2)]
            flags=[float(role==r) for r in range(4)]
            flags.extend([float(w[0].isupper()),float(w.isdigit()),float(i==0),
                          float(i==len(ws)-1),float(w in q),len(w)/16,i/len(ws)])
            candidates.append((w,ids,flags))
    return feats,candidates


def collate(data):
    """Indice 0 réservé au padding. La dernière dimension contient la position dans le mot."""
    b=len(data)
    offsets,idx,scale=[],[],[]
    n=max(1,max(len(c) for _,c in data))
    width=max(1,max((len(w) for _,c in data for w,_,_ in c),default=1))
    ids,flags,chars,lens=[],[],[],[]
    for features,candidates in data:
        offsets.append(len(idx))
        for i,v in features:
            idx.append(i)
            scale.append(v)
        pad=n-len(candidates)
        ids.append([v for w,v,f in candidates]+[[0]*6]*pad)
        flags.append([f for w,v,f in candidates]+[[0.]*11]*pad)
        lens.append([len(w) for w,_,_ in candidates]+[0]*pad)
        chars.append([[INDEX[t] for t in w]+[0]*(width-len(w)) for w,_,_ in candidates]+[[0]*width]*pad)
    return (torch.tensor(idx,dtype=torch.long),torch.tensor(offsets),torch.tensor(scale,dtype=torch.float),
            torch.tensor(ids),torch.tensor(flags),torch.tensor(chars),torch.tensor(lens))


class Condition(nn.Module):
    def __init__(self,n,classes):
        super().__init__()
        self.bag=nn.EmbeddingBag(n+1,DIM,mode='sum',padding_idx=0)
        self.head=nn.Linear(DIM,classes,bias=False)
        self.norm=nn.LayerNorm(DIM)
        self.code=nn.Linear(classes,CONTROL*HIDDEN,bias=False)
        self.skip=nn.Linear(DIM,CONTROL*HIDDEN,bias=False)
        self.gate=nn.Linear(DIM,1)
        self.window=nn.Embedding(n+1,20,padding_idx=0)
        self.k=nn.Linear(20*6+11,80)
        self.q=nn.Linear(DIM,80)
        self.ptr=nn.Linear(80,1)
        self.tail=nn.Parameter(torch.zeros(2,VOCAB))
        nn.init.normal_(self.code.weight,std=.14)
        nn.init.normal_(self.bag.weight,std=.03)
        nn.init.normal_(self.window.weight,std=.08)
        with torch.no_grad():
            self.window.weight[0].zero_()
            self.gate.bias.fill_(-2.)

    def forward(self,data):
        idx,offsets,scale,neighbors,flags,chars,lens=data
        pooled=self.norm(self.bag(idx,offsets,per_sample_weights=scale))
        raw=F.linear(F.normalize(pooled),F.normalize(self.head.weight))*22.
        mixture=(raw/.5).softmax(-1)
        code=self.code(mixture)+.018*self.skip(pooled)
        prefix=F.layer_norm(code.view(-1,CONTROL,HIDDEN),(HIDDEN,))*.068
        k=self.k(torch.cat((self.window(neighbors).flatten(2),flags),-1))
        pointer=self.ptr(torch.tanh(k+self.q(pooled).unsqueeze(1)*.25)).squeeze(-1)
        pointer=pointer.masked_fill(lens==0,-1e4)
        gate=self.gate(pooled).squeeze(1).masked_fill(lens.max(-1).values==0,-1e4)
        return prefix,raw,gate,pointer,chars,lens

    def copy_distribution(self,state,steps):
        """Chaque position copie la lettre correspondante, puis apprend les symboles de fin."""
        _,_,_,pointer,chars,lens=state
        t=torch.arange(steps)
        p=pointer.softmax(-1).unsqueeze(-1)
        dst=F.pad(chars[:,:,:steps],(0,max(0,steps-chars.size(2)))).transpose(1,2)
        weights=p*(t<lens.unsqueeze(-1))
        values=p.new_zeros((len(lens),steps,VOCAB)).scatter_add_(2,dst,weights.transpose(1,2))
        tail=(self.tail*28.).softmax(-1)
        for mask,suffix in [(t==lens.unsqueeze(-1),tail[0]),(t>lens.unsqueeze(-1),tail[1])]:
            values=values+(p*mask).sum(1).unsqueeze(-1)*suffix
        return values


class TysonParole(TysonD):
    """Le chemin texte natif de D reste accessible via forward. Aucun changement de ses identifiants."""
    def __init__(self, feature_vocab, classes):
        super().__init__()
        self.vocab=feature_vocab
        self.classes=classes
        self.condition=Condition(len(feature_vocab),classes)

    def prepare(self,prefixes):
        return self.condition(collate([encode(p,self.vocab) for p in prefixes]))

    def dialogue(self,x,state):
        """x[0] est le dernier espace du rôle. Pour t>0, x[t] est la lettre émise à t-1."""
        prefix,_,gate,*_=state
        if not 1<=x.size(1)<=self.context-CONTROL:
            raise ValueError('Longueur de réponse hors contexte')
        t=torch.arange(x.size(1)+CONTROL)
        z=self.token(x)+.58*prefix[:,-1:]
        hidden=torch.cat((prefix,z),dim=1)+self.position(t)
        scores=self.head(self.norm(self.blocks(hidden)[:,CONTROL:]))
        direct=scores.softmax(-1)
        ptr=self.condition.copy_distribution(state,x.size(1))
        w=gate.sigmoid()[:,None,None]
        return ((1.-w)*direct+w*ptr).clamp_min(1e-30).log()


def prepare_decode(model,prefix,role=True):
    if role and isinstance(model,TysonParole) and prefix.endswith(MARK):
        return model.prepare([prefix])
    return None


def last_logits(model,ids,state,n):
    if state is None:
        return model(torch.tensor([ids[-model.context:]],dtype=torch.long))[0,-1]
    x=torch.tensor([ids[-(n+1):]],dtype=torch.long)
    return model.dialogue(x,state)[0,-1]


@torch.inference_mode()
def generate_many(m,prefixes,limit=56,size=16):
    result=[]
    for start in range(0,len(prefixes),size):
        group=prefixes[start:start+size]
        state=m.prepare(group)
        history=torch.full((len(group),1),INDEX[' '],dtype=torch.long)
        answer=[[] for _ in group]
        finished=set()
        for i in range(limit):
            scores=m.dialogue(history,state)[:,-1]
            if not torch.isfinite(scores).all():
                raise ArithmeticError('Distribution non finie')
            ids=scores.argmax(-1)
            for j,word in enumerate(ids.tolist()):
                if word==INDEX['\t']:
                    finished.add(j)
                if j not in finished:
                    answer[j].append(CHARS[word])
            if len(finished)==len(group):
                break
            history=torch.cat([history,ids[:,None]],1)
        result.extend((''.join(a),'fin' if j in finished else 'limite') for j,a in enumerate(answer))
    return result
