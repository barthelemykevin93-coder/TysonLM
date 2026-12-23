"""Expérience isolée sur vingt cas. Aucun poids de cette copie ne sera publié."""
import random
from statistics import mean
from time import perf_counter
import torch
from torch.nn import functional as F
from conversation034 import batch, read, save
from chat033 import Engine, MODELS
from modele035 import ARCH
from .commun import OUT, SEED, Budget, guard, backwards, read_json, write_json
from .mesures import example, greedy, nll, agreement, prompt

# (question exacte, reformulation réservée, cible). Les deux séries restent hors du cursus principal.
ITEMS = [
    ('Coucou, petit robot !','Hé, salut le robot !','Coucou !'),
    ("Mon nom est Paco.","Moi, c'est Paco.","Enchanté, Paco."),
    ('Quelle couleur a le rubis ?','De quelle couleur est un rubis ?','Rouge.'),
    ('Quelle couleur a le citron mûr ?','De quelle couleur est un citron mûr ?','Jaune.'),
    ('Qui aboie ?','Quel animal fait ouaf ?','Le chien.'),
    ('Qui miaule ?','Quel animal fait miaou ?','Le chat.'),
    ('À quoi sert une clé ?','Que fait-on avec une clé ?','À ouvrir.'),
    ('Avec quoi coupe-t-on le papier ?','Que faut-il pour découper du papier ?','Des ciseaux.'),
    ('Combien font deux plus un ?','Un plus deux, ça fait combien ?','Trois.'),
    ('Combien font deux plus deux ?','Si je double deux, ça donne quoi ?','Quatre.'),
    ('Tu parles français ?','Peux-tu parler français ?','Oui.'),
    ('Tu vis dans la mer ?','Est-ce que tu habites sous la mer ?','Non.'),
    ('Quand déjeunes-tu ?','Tu déjeunes à quelle heure ?','À midi.'),
    ('Tu lis quoi ce soir ?','Quelle est ta lecture de ce soir ?','Un roman.'),
    ('Je préfère le thé au lait. Ma boisson ?','Entre le lait et le thé, je choisis le thé. Mon choix ?','Le thé.'),
    ('Je préfère le lait au thé. Ma boisson ?','Je choisis le lait plutôt que le thé. Mon choix ?','Le lait.'),
    ('Je pars à Nice.|Entendu.|Où vais-je ?','Direction Nice.|Bien.|Où est-ce que je pars ?','À Nice.'),
    ('Je pars à Metz.|Entendu.|Où vais-je ?','Direction Metz.|Bien.|Où est-ce que je pars ?','À Metz.'),
    ('Qui est là ?','Qui se trouve derrière la porte ?','Mina.'),
    ('Où est la tasse ?','La tasse, elle est où ?','Sur la table.'),
]
NAME = 'memo20'
PATH = OUT / NAME


def assess(m, codec, col):
    m.eval()
    prefixes = [prompt(t[col]) for t in ITEMS]
    expected = [t[2] for t in ITEMS]
    rows = [example(codec,q,a) for q,a in zip(prefixes,expected)]
    # Même réponse, autre question. Les paires adjacentes incluent des contrastes minimaux.
    other = [example(codec,prefixes[j^1],a) for j,a in enumerate(expected)]
    pos,neg = nll(m,rows),nll(m,other)
    generated = greedy(m,codec,prefixes,limit=28)
    cases = []
    for i,(text,stop) in enumerate(generated):
        cases.append(dict(q=ITEMS[i][col],expected=expected[i],text=text,stop=stop,
                          exact=text==expected[i] and stop=='fin',words=agreement(text,expected[i]),
                          nll=pos[i][0],margin=neg[i][0]-pos[i][0]))
    m.train()
    return dict(loss=sum(a for a,n in pos)/sum(n for a,n in pos),
                exact=sum(c['exact'] for c in cases), words=mean(c['words'] for c in cases),
                preference=sum(c['margin']>0 for c in cases), margin=mean(c['margin'] for c in cases),
                eos=sum(c['stop']=='fin' for c in cases), cases=cases)


def run(ledger, maximum=400):
    guard()
    PATH.mkdir(exist_ok=True)
    e = Engine()
    e.load('D36')
    m = e.model.requires_grad_(True).train()
    torch.manual_seed(SEED)
    threads = read_json(OUT/'cpu.json')['threads']
    torch.set_num_threads(threads)
    cfg = dict(parent=MODELS['D36'][-1],architecture=ARCH,chars=e.codec.pieces,seed=SEED,
               data=ITEMS,batch=10,lr=.0006,warmup=10,weight_decay=.01,threads=threads)
    rows = [example(e.codec,prompt(q),a) for q,_,a in ITEMS]
    opt = torch.optim.AdamW(m.parameters(), lr=cfg['lr'], betas=(.9,.98),weight_decay=cfg['weight_decay'])
    path = PATH/'last.pt'
    if path.exists():
        state = read(path)
        if state['config']!=cfg or state['used']>ledger.used:
            raise ValueError('Reprise non conforme')
        m.load_state_dict(state['weights'])
        opt.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        log,checks = state['log'],state['checks']
        if checks[-1]['train']['exact']>=18:
            print('Objectif atteint, aucune mise à jour supplémentaire.')
            return
    else:
        log, checks = [], [dict(step=0,train=assess(m,e.codec,0))]
    print('Départ',checks[-1]['train']['loss'],flush=True)
    for i in range(len(log)+1,maximum+1):
        res = guard()
        start = perf_counter()
        x,y = batch(random.Random(SEED+i).sample(rows,cfg['batch']),'B')
        opt.param_groups[0]['lr'] = rate = cfg['lr']*min(1,i/cfg['warmup'])
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(m(x).transpose(1,2),y)
        norm = backwards(m,loss)
        count = ledger.update(NAME,opt)
        log.append(dict(step=i,mission=count,loss=loss.item(),lr=rate,norm=norm,slots=x.numel(),
                        targets=int((y!=-100).sum()),seconds=perf_counter()-start,**res))
        if i%25==0 or i in (5,maximum):
            result = assess(m,e.codec,0)
            checks.append(dict(step=i,train=result))
            print(i, result['loss'],result['exact'],result['preference'],flush=True)
            stop = result['exact']>=18 or i==maximum
            if stop:
                checks[-1]['paraphrase'] = assess(m,e.codec,1)
                print('Reformulations',checks[-1]['paraphrase']['exact'],flush=True)
            state = dict(config=cfg,log=log,checks=checks,used=count,global_step=4600+i,
                         scheduler=dict(step=i,lr=rate),sampler=dict(next_seed=SEED+i+1))
            save(path,state|dict(weights=m.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state()))
            write_json(PATH/'results.json',state)
            if stop:
                break


if __name__=='__main__':
    with Budget().exclusive() as ledger:
        run(ledger)
