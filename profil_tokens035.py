"""Coût du calcul avant et arrière par caractère. Aucune mise à jour des poids."""
from statistics import median
import torch,time
from donnees035 import works, BASE, CHARS, project, fit
from modele035 import TysonD, SEED, write, resources

def profile():
    torch.set_num_threads(4)
    texts=[]
    for w in works():
        if w['split']=='train':
            texts.append(project((BASE/'prepares'/(w['id']+'.txt')).read_text(encoding='utf8')[:6000]))
    results={}
    for kind in ('char','bpe','unigram'):
        resources()
        codec=fit(texts,list(CHARS),kind,128)
        ids=[codec.encode(t[:256]) for t in texts[:4]]
        x=torch.nn.utils.rnn.pad_sequence(ids,batch_first=True,padding_value=-100)
        inputs=x[:,:-1].clamp_min(0)
        torch.manual_seed(SEED)
        m=TysonD(len(codec.pieces))
        runs=[]
        for _ in range(6):
            start=time.perf_counter()
            m.zero_grad(set_to_none=True)
            loss=torch.nn.functional.cross_entropy(m(inputs).transpose(1,2),x[:,1:])
            loss.backward()
            runs.append(time.perf_counter()-start)
        results[kind]=dict(seconds=median(runs[1:]),characters=sum(len(t[:256]) for t in texts[:4]),
                           length=inputs.shape[1],vocabulary=len(codec.pieces))
    print(results)
    write('token_time.json',results)

if __name__=='__main__':
    profile()
