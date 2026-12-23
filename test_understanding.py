"""Régressions exécutables hors ligne, aucune optimisation, aucune base privée."""
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import torch
from chat033 import Engine,MODELS,DEFAULTS,prompt_for
from comprehension import bench,entrainer
from comprehension.modele import features,pack
from comprehension.diagnostic import OUT,turns
from reveil.apprentissage import dec_batch
from reveil.commun import read_json,sha
from reveil.parole import generate_many,MARK,INDEX
from conversation034 import read
from comprehension.check_docs import *
from comprehension.check_consent import *


class Integrity(unittest.TestCase):
    def test_isolation(self):
        src=[read_json(OUT/(name+'.json')) for name in ['train','val']]
        test=list(bench.rows())
        self.assertEqual(len(test),bench.summary()['n'])
        self.assertEqual(sha(bench.PATH),read_json(OUT/'selection.json')['test'])
        self.assertFalse({x['family'] for x in src[0]}&{x['family'] for x in src[1]})
        self.assertFalse({bench.key(t['q']) for t in test}&{bench.key(r['q']) for g in src for r in g})
        for group in src:
            self.assertEqual(len(group),len({r['prefix'] for r in group}))
            for r in group:
                self.assertLessEqual(len(r['prefix']),512)
                self.assertTrue(r['prefix'].endswith(MARK))
                self.assertEqual(r['turns'],r['prefix'].count(MARK))

    def test_budget(self):
        with TemporaryDirectory() as d:
            with entrainer.Ledger(d).exclusive() as ledger:
                ledger.runs['essai']=15000
                self.assertRaises(RuntimeError,ledger.update,'essai',None)

    def test_selection(self):
        s=read_json(OUT/'selection.json')
        self.assertLessEqual(sum(s['budget'].values()),15000)
        self.assertEqual(sha(OUT/'D38.pt'),MODELS['D38'][-1])
        folder=OUT/s['meta']['plan']
        checkpoint=read(folder/'last.pt')
        self.assertEqual(checkpoint['scheduler'],entrainer.rates(checkpoint['state']['step']))
        self.assertTrue(checkpoint['optimizer']['state'])
        self.assertEqual(s['meta']['step'],checkpoint['state']['selected'])
        self.assertEqual(len(checkpoint['state']['logs']),checkpoint['state']['step'])
        self.assertTrue(all(x['grad']>=0 for x in checkpoint['state']['logs']))


class Network(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e=Engine()
        cls.e.load('D38')
        cls.opts=dict(DEFAULTS,model='D38',length=80,k=1)

    def test_no_answer_leak(self):
        x,y=dec_batch(['A.','Long.'])
        self.assertEqual(x[0,:3].tolist(),[INDEX[t] for t in ' A.'])
        self.assertEqual(y[0,:3].tolist(),[INDEX[t] for t in 'A.\t'])
        self.assertTrue(y[0,3:].eq(-100).all())
        m=self.e.model
        p='Moi : Coucou'+MARK
        state=m.prepare([p,p])
        z=m.dialogue(x,state).exp()
        self.assertTrue(torch.allclose(z[0,0],z[1,0],atol=1e-5))
        self.assertTrue(torch.allclose(z.sum(-1),torch.ones_like(z[:,:,0]),atol=1e-5))
        self.assertEqual(state[6].size(1),len(m.intents))

    def test_positions(self):
        p=prompt_for('Quel nom ?',turns([['Mon nom est Loïs.','Oui.'],['Mon nom est Elya.','Oui.']]),self.opts)[0]
        record=features(p,self.e.model.vocab)
        rows=[flags for word,_,flags in record[1] if word in ['Loïs','Elya']]
        self.assertEqual(len(rows),2)
        self.assertNotEqual(rows[0][11:13],rows[1][11:13])
        self.assertIsNotNone(self.e.model.condition(pack([record])))

    def test_long_context_and_cancel(self):
        p,cut,n=prompt_for('Quel est ce nombre ?',turns([['Mon nombre est 55.','Bien.']]*22),self.opts)
        self.assertLess(n,22)
        self.assertLessEqual(len(p),512)
        self.assertTrue(p.endswith('Quel est ce nombre ?'+MARK))
        out=[]
        def stop(t):
            out.append(t)
            self.e.cancel.set()
        try:
            self.assertEqual(self.e.infer(p,self.opts,stop),'interrompu')
            self.assertEqual(len(out),1)
        finally:self.e.cancel.clear()

    def test_offline(self):
        p=prompt_for('Bonsoir Tyson',[],self.opts)[0]
        with patch('socket.create_connection',side_effect=AssertionError):
            text=[]
            self.e.infer(p,self.opts,text.append)
            self.assertEqual(''.join(text),generate_many(self.e.model,[p],80)[0][0])
