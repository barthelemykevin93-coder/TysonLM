import unittest,tempfile,socket
from unittest.mock import patch
import torch
from entrainement036 import CFG,restore,decision,rate,mode,rank_loss,read,losses,validate
from donnees036 import OUT,OLD,CHARS,Corpus,batch,codec,read_pairs,target
from evaluation036 import heldout,get
from chat033 import Engine,MODELS,DEFAULTS,History,respond,compare

class SuiteD(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e=Engine(2)
        cls.e.load('D36')
        cls.data=Corpus()

    def test_checkpoints(self):
        for name,entry in get('selection').items():
            self.e.load(name)
            self.assertEqual(MODELS[name][-1],entry['digest'])
            self.assertEqual(self.e.model.context,512)
            self.assertEqual(self.e.codec.pieces,CHARS)
        self.e.load('D36')

    def test_optimizer(self):
        state=read(OUT/'last.pt')
        self.e.load('D36')
        opt=torch.optim.AdamW(self.e.model.parameters())
        try:
            restore(self.e.model,opt,state,3000+len(state['state']['rows']))
            self.assertEqual(opt.param_groups[0]['lr'],rate(state['scheduler']['step']))
        finally:
            self.e.name=self.e.model=None
            self.e.load('D36')

    def test_schedule(self):
        self.assertAlmostEqual(rate(0),.000144)
        self.assertAlmostEqual(rate(250),.00024)
        self.assertAlmostEqual(rate(10000),.00005)
        self.assertLess(rate(9000),rate(8000))

    def test_sources(self):
        self.assertEqual(self.data.stats,get('corpus'))
        self.assertGreater(self.data.stats['added'],100)
        self.assertEqual(len(heldout()),48)
        self.assertEqual(len(read_pairs()['test']),12)

    def test_targets(self):
        c=codec()
        x,y,n=target(c,'Je ris.|Bien.|Que fais-je ?','Tu ris.')
        self.assertEqual(c.decode(y[n:]),'Tu ris.\t')
        self.assertEqual(c.decode(x).count('Moi : '),2)
        self.assertEqual(x[n+1],y[n])
        self.assertLess(len(x),512)

    def test_mask(self):
        _,x,y,n=self.data.draw(4,'base',False)
        z=self.e.model(x).detach().requires_grad_(True)
        costs=torch.nn.functional.cross_entropy(z.transpose(1,2),y,reduction='none')
        a,b,d=rank_loss(costs,y)
        (a+CFG['rank']*b).backward()
        self.assertEqual(z.grad[y==-100].abs().sum(),0)
        self.assertGreater(z.grad[y!=-100].abs().sum(),0)
        self.assertTrue(torch.isfinite(z.grad).all())
        for i in range(0,len(y),2):
            self.assertTrue(torch.equal(y[i][y[i]!=-100],y[i+1][y[i+1]!=-100]))

    def test_direction(self):
        y=torch.zeros((2,1),dtype=torch.long)
        _,good,d=rank_loss(torch.tensor([[1.],[3.]]),y)
        _,bad,_=rank_loss(torch.tensor([[3.],[1.]]),y)
        self.assertGreater(d.item(),0)
        self.assertLess(good,bad)

    def test_replay(self):
        for i in (1,4,7,10,3268):
            a,x,y,n=self.data.draw(i,'mixte',False)
            self.assertTrue(torch.equal(self.data.draw(i,'mixte',False)[1],x))
            self.assertTrue(torch.isfinite(losses(self.e.model,x,y,a=='contraste')[0]))

    def test_stop(self):
        base=dict(step=0,lit=2.,conversation=2.,global_score=2.,association=.5)
        self.assertEqual(decision([base,base|dict(step=1200)]),'plateau')
        self.assertFalse(decision([base,base|dict(step=1200,global_score=1.96)]))
        bad=base|dict(step=200,lit=2.2)
        self.assertFalse(decision([base,bad]))
        self.assertTrue(decision([base,bad,bad,bad]))
        self.assertEqual(mode([base,bad]),'repli')
        self.assertEqual(mode([base,base|dict(step=1000,conversation=1.9)]),'mixte')

    def test_budget(self):
        d=get('history')
        indices=[r['step'] for r in d['rows']]
        self.assertEqual(indices,sorted(set(indices)))
        self.assertLessEqual(len(indices),get('budget'))
        self.assertLessEqual(get('budget'),10000)
        self.assertEqual(d['rows'][-1]['global_step'],3000+len(indices))
        for k,r in d['best'].items():
            self.assertEqual(min(check[k] for check in d['checks']),r['value'])

    def test_literature_and_chat(self):
        a,b=get('D'),get('D36')
        for d in (a,b):
            self.assertEqual(d['literature']['chars'],621289)
            self.assertEqual(len(d['samples']),36)
            self.assertEqual(len(d['contrast']),48)
            self.assertEqual(len(d['new']),48)
            self.assertEqual(len(d['profiles']),144)
        self.assertEqual(a['probes_sha'],b['probes_sha'])
        self.assertEqual([r['question'] for r in a['samples']],[r['question'] for r in b['samples']])

    def test_hors_ligne(self):
        with tempfile.TemporaryDirectory() as td,patch.object(socket.socket,'connect',side_effect=AssertionError):
            h=History(td+'/chat.db')
            e=self.e
            respond(e,h,None,'Bonjour TysonLM',dict(DEFAULTS,model='D36',length=16),lambda _:None)
            cid=h.chats()[0]['id']
            before=h.turns(cid)
            events=[]
            compare(e,h,cid,before[0]['id'],events.append,include_new=True)
            self.assertEqual(set(r['model'] for r in events if 'model' in r),set(MODELS))
            self.assertEqual(History(h.path).turns(cid),before)
            self.assertEqual(e.name,'D36')
            self.assertEqual(before[0]['settings']['model'],'D36')
            self.assertTrue(events[-1]['done'])
