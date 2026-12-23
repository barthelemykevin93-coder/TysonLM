"""D38. Adaptation de D37 sans table de réponses à l'inférence."""
import re
from collections import Counter
import torch
from torch import nn
from torch.nn import functional as F
from reveil.parole import (TysonParole,Condition,CONTROL,HIDDEN,DIM,norm,signals,
    split,encode,collate,WORD,MARK,USER)


def features(p,vocab,spans=False):
    weighted,words=encode(p,vocab)
    memory,hist,q=split(p)
    # D37 ne distingue pas deux occurrences identiques lors de tours différents.
    distances=[]
    for role,ws in [(3,memory),*hist,(0,q)]:
        distances.extend([len(distances)]*len(ws))
    now=len(distances)-len(q)
    qnorm=set(map(norm,q))
    for j,(w,ids,f) in enumerate(words):
        # Traits indépendants de la cible. Voisinage des mots communs à la question.
        def hit(delta):
            k=j+delta
            return float(0<=k<now and norm(words[k][0]) in qnorm)
        f.extend([min(1.,(now-distances[j])/64),j/max(1,len(words)),float(norm(w) in qnorm),
                  *(hit(d) for d in (-5,-4,-3,-2,-1,1,2,3,4,5))])
    if spans and memory:
        # Ajouter des séquences candidates issues exclusivement de la zone documentaire.
        # La porte et la position restent apprises, aucune règle de réponse.
        for label,text in re.findall(r'\[([^:\]\n]+) : ([^\]\n]+)\]',p.split(USER)[0]):
            text=text.strip().rstrip('.')
            parts=WORD.findall(label)
            if not parts or not text or len(text)>120 or len(WORD.findall(text))<2:
                continue
            flags=[0.,0.,0.,1.,float(text[0].isupper()),0.,0.,0.,0.,min(len(text)/16,4.),0.]
            flags.extend([1.,0.,float(any(norm(w) in qnorm for w in parts)),2.,0.,0.,0.,0.,0.,0.,0.,0.,2.])
            tokens=[vocab.get('w'+norm(w),(0,))[0] for w in parts[-3:]]
            words.append((text,[0]*(3-len(tokens))+tokens+[0]*3,flags))
    # Atténuer le bruit du tour antérieur, conserver le contexte des réponses elliptiques.
    extra=signals(p)
    for k in list(extra):
        if k[0] in '12':
            extra[k]*=.65 if len(q)<=3 else .22
        if k[0]=='b':
            extra[k]*=1.35
    if hist:
        extra['@h']=.8
    for w in memory[:2]:
        extra['@d'+norm(w)]=1.6
    return [(vocab[k][0],v*vocab[k][1]) for k,v in sorted(extra.items()) if k in vocab],words


def pack(items):
    # Le collateur historique conserve ses 11 indicateurs initiaux.
    orig=[(f,[(w,i,t[:11]) for w,i,t in candidates]) for f,candidates in items]
    data=list(collate(orig))
    width=data[4].size(1)
    data[4]=torch.tensor([[t for _,_,t in c]+[[0.]*24]*(width-len(c)) for _,c in items])
    return tuple(data)


class Orientation(Condition):
    def __init__(self,n,classes,intents):
        super().__init__(n,classes)
        self.intent=nn.Linear(DIM,intents)
        self.detail=nn.Linear(13,80,bias=False)
        self.local=nn.Sequential(nn.Conv1d(31,48,5,padding=2),nn.GELU(),
                                 nn.Conv1d(48,80,5,padding=2))
        self.match=nn.Linear(DIM,80)
        nn.init.zeros_(self.detail.weight)
        nn.init.zeros_(self.local[-1].weight)
        nn.init.zeros_(self.local[-1].bias)

    def forward(self,data):
        idx,offsets,scale,neighbors,flags,chars,lens=data
        z=self.bag(idx,offsets,per_sample_weights=scale)
        pooled=self.norm(F.dropout(z,.10,self.training))
        raw=F.linear(F.normalize(pooled),F.normalize(self.head.weight))*22.
        mixture=(raw/(.38 if self.training else .14)).softmax(-1)
        code=self.code(mixture)+.018*self.skip(pooled)
        prefix=F.layer_norm(code.view(-1,CONTROL,HIDDEN),(HIDDEN,))*.068
        emb=self.window(neighbors)
        k=self.k(torch.cat((emb.flatten(2),flags[:,:,:11]),-1))+self.detail(flags[:,:,11:])
        seq=torch.cat([emb[:,:,3],flags[:,:,:11]],-1).transpose(1,2)
        k=k+self.local(seq).transpose(1,2)
        query=self.q(pooled).unsqueeze(1)
        pointer=self.ptr(torch.tanh(k+query*.25)).squeeze(-1)
        pointer=pointer+(k.tanh()*self.match(pooled).unsqueeze(1)).sum(-1)/8
        pointer=pointer.masked_fill(lens==0,-1e4)
        gate=self.gate(pooled).squeeze(1).masked_fill(lens.max(-1).values==0,-1e4)
        return prefix,raw,gate,pointer,chars,lens,self.intent(pooled),pooled

    def copy_distribution(self,state,steps):
        # Une distribution de mot cohérente au lieu de lettres de candidats mélangés.
        prefix,raw,gate,pointer,chars,lens=state[:6]
        return super().copy_distribution((prefix,raw,gate,pointer if self.training else pointer/.20,chars,lens),steps)


class Understanding(TysonParole):
    def __init__(self,vocab,classes,intents,spans=False):
        super().__init__(vocab,classes)
        self.condition=Orientation(len(vocab),classes,len(intents))
        self.intents=intents
        self.spans=spans

    def prepare(self,prefixes):
        return self.condition(pack([features(p,self.vocab,self.spans) for p in prefixes]))

    def inherit(self,old):
        if any(self.vocab[k][0]!=v[0] for k,v in old.vocab.items()):
            raise ValueError('Indices historiques déplacés')
        new=self.state_dict()
        for k,v in old.state_dict().items():
            if new[k].shape==v.shape:
                new[k].copy_(v)
            elif k=='condition.code.weight':
                new[k][:,:v.size(1)].copy_(v)
            elif k in ['condition.bag.weight','condition.window.weight','condition.head.weight']:
                new[k][:v.size(0)].copy_(v)
            else:
                raise ValueError(k)
