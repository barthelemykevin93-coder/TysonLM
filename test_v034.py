import unittest, tempfile
import torch
import conversation034 as c

class Conversation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e,cls.docs,cls.rows=c.init()

    def test_structure(self):
        for bad in ['train A x|question','train A x||réponse','train A x|Moi : q|r']:
            self.assertRaises(ValueError,c.parse,[bad])

    def test_leaks(self):
        for dup in ['train A x|Q|R','test A x|variante|R','val B y|Q!|autre']:
            self.assertRaises(ValueError,c.parse,['train A x|Q|R',dup])

    def test_roles(self):
        p=c.prompt_for('été',[],c.OPTIONS)[0]
        self.assertEqual(p,'Moi : été\nTysonLM : ')
        self.assertEqual(len(p),20)
        self.assertEqual(self.e.codec.decode(self.e.codec.encode(p)),p)

    def test_mask(self):
        row=c.pair(self.e.codec,'ABC','xy')
        x,y=c.batch([row],'B')
        self.assertEqual(self.e.codec.decode(x[0]),'ABCxy')
        self.assertEqual(y[0,:2].tolist(),[-100,-100])
        self.assertEqual(self.e.codec.decode(y[0,2:]),'xy\t')
        self.assertEqual(self.e.codec.decode(c.batch([row],'A')[1][0]),'BCxy\t')

    def test_gradient(self):
        x,y=c.batch(self.rows['train'][:3],'B')
        z=self.e.model(x).detach().requires_grad_(True)
        c.F.cross_entropy(z.transpose(1,2),y).backward()
        self.assertEqual(z.grad[y==-100].abs().sum(),0)
        self.assertGreater(z.grad[y!=-100].abs().sum(),0)

    def test_truncate(self):
        x,y,n=c.pair(self.e.codec,'a'*128,'oui')
        self.assertEqual(len(x),128)
        self.assertEqual(self.e.codec.decode(y[n:]),'oui\t')

    def test_save(self):
        with tempfile.TemporaryDirectory() as d:
            f=c.Path(d)/'state.pt'
            c.save(f,dict(x=self.rows['val'][0][0]))
            self.assertTrue(torch.equal(c.read(f)['x'],self.rows['val'][0][0]))

    def test_resume(self):
        if not (c.OUT/'last.pt').exists():
            self.skipTest('Avant adaptation')
        s=c.read(c.OUT/'last.pt')
        opt=torch.optim.AdamW(self.e.model.parameters())
        opt.load_state_dict(s['optim'])
        self.assertEqual(int(next(iter(opt.state.values()))['step']),s['step'])
        self.assertLessEqual(len(s['log']),300)

    def test_integration(self):
        if 'C34' not in c.MODELS:
            self.skipTest('Avant intégration')
        self.e.load('C34')
        opts=dict(c.OPTIONS,model='C34')
        out=[]
        self.e.infer(c.prompt_for('Bonjour TysonLM.',[],opts)[0],opts,out.append)
        reference=c.json.loads((c.OUT/'after.json').read_bytes())['results'][0]
        self.assertEqual(''.join(out),reference['output'])
