"""Tests CPU de D. Aucune étape d’optimisation."""
import json, tempfile, unittest, socket
from unittest.mock import patch
import torch
from chat033 import Engine,DEFAULTS,History,respond,prompt_for
from donnees035 import extract,key,manual
from entrainement035 import SEED,OUT,ROOT,Stream,TysonD,CHARS,get,count,read,sequences,batch
from evaluation035 import probes,make_prompt

class GenerationD(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e=Engine()
        cls.e.load('D')
        cls.data=Stream()

    @classmethod
    def tearDownClass(cls):
        del cls.e,cls.data

    def test_architecture(self):
        self.assertEqual(count(self.e.model),2969423)
        self.assertEqual(self.e.model.context,512)
        self.assertEqual(len(self.e.codec.pieces),143)
        self.assertEqual(self.e.codec.pieces,CHARS)

    def test_causalite(self):
        a=torch.arange(512).remainder(143)
        b=a.clone()
        b[310:]=22
        with torch.no_grad():
            y=self.e.model(torch.stack([a,b]))
        self.assertEqual(y.shape,(2,512,143))
        self.assertTrue(torch.allclose(y[0,:310],y[1,:310],atol=2e-5))
        self.assertTrue(torch.isfinite(y).all())

    def test_gradients(self):
        torch.manual_seed(SEED)
        model=TysonD()
        x,y=batch(self.data.short['train'][:3],'B')
        torch.nn.functional.cross_entropy(model(x).transpose(1,2),y).backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
        self.assertGreater(norm.item(),0)

    def test_extraction(self):
        lines='— Premier texte.\n\n--Deuxième.\n— Autre.\nIl sourit.\n— Dernier.'
        self.assertEqual(list(extract(lines)),[(0,'Premier texte.','Deuxième.')])

    def test_splits(self):
        books={}
        unique=set()
        for row in get('pairs.json'):
            self.assertEqual(books.setdefault(row['source'],row['split']),row['split'])
            # Une confirmation peut reprendre la question avec un point final.
            signatures={key(row[role]) for role in ('user','assistant')}
            self.assertFalse(signatures & unique)
            unique.update(signatures)
        self.assertGreater(len(self.data.pairs['train']),2000)

    def test_probes(self):
        self.assertEqual(len(list(probes())),48)
        questions={key(q) for _,_,turns in manual()['train'] for q,a in turns}
        questions.update(key(p['user']) for p in get('pairs.json') if p['split']=='train')
        for r in probes():
            self.assertNotIn(key(r['q'].split('|')[-1]),questions)
            self.assertNotEqual(r['q'],r['foil'])
            self.assertLessEqual(len(make_prompt(r['q'],DEFAULTS)+r['answer']),128)

    def test_batches(self):
        for step in (11,35,1812,2210,2234):
            kind,x,y,n=self.data.sample(step,False)
            self.assertTrue(torch.equal(x,self.data.sample(step,False)[1]))
            self.assertGreater((y!=-100).sum().item(),0)
            self.assertLessEqual(n,x.numel())
            self.assertLessEqual(x.size(1),512)
            if kind!='texte':
                self.assertTrue((y[:,0]==-100).all())

    def test_eos(self):
        x,y,k=next(sequences(self.e.codec,[('Où ?','Ici !')]))
        self.assertEqual(y[-1].item(),self.e.codec.eos)
        self.assertEqual(self.e.codec.decode(y[k:-1]),'Ici !')

    def test_budget(self):
        log=get('history.json')['log']
        self.assertLessEqual(len(log),get('budget.json'))
        self.assertLessEqual(get('budget.json'),3000)
        self.assertEqual([x['step'] for x in log],sorted(set(x['step'] for x in log)))
        self.assertEqual(read(OUT/'best.pt')['meta']['step'],min(get('history.json')['checks'],key=lambda x:x['score'])['step'])

    def test_reprise(self):
        state=read(OUT/'last.pt')
        m=TysonD()
        m.load_state_dict(state['weights'])
        opt=torch.optim.AdamW(m.parameters())
        opt.load_state_dict(state['optimizer'])
        self.assertEqual(next(iter(opt.state.values()))['step'].item(),len(state['log']))

    def test_contexte(self):
        p,cut,n=prompt_for('a'*600,[],dict(DEFAULTS,model='D'))
        self.assertTrue(cut)
        self.assertEqual(len(p),512)

    def test_comparaison_locale(self):
        from chat033 import compare
        with tempfile.TemporaryDirectory(dir=ROOT) as folder,patch.object(socket.socket,'connect',side_effect=AssertionError):
            h=History(ROOT/folder/'test.db')
            e=self.e
            respond(e,h,None,'Bonjour TysonLM.',dict(DEFAULTS,model='D',length=12),lambda _:None)
            cid=h.chats()[0]['id']
            before=h.turns(cid)
            events=[]
            compare(e,h,cid,before[0]['id'],events.append)
            self.assertEqual([r['model'] for r in events if 'model' in r],['D','C','C34','A+'])
            self.assertEqual(''.join(r.get('token','') for r in events[:events.index(next(t for t in events if 'reason' in t))]),before[0]['answer'])
            self.assertEqual(h.turns(cid),before)
            self.assertEqual(e.name,'D')
            self.assertFalse(events[-1]['stopped'])
