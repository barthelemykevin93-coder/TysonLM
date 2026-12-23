"""Vérifications de bout en bout avec poids publiés et données privées temporaires."""
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch, Mock

import torch
from chat033 import Engine,MODELS,DEFAULTS,History,respond,compare
from conversation034 import read
from reveil.apprentissage import Curriculum,dec_batch
from reveil.commun import OUT,Budget,read_json,sha
from reveil.entrainer import restore,setup
from reveil.controle import check_model
from reveil.parole import generate_many,encode
from reveil.contexte import build_prompt,lexical_bias
from reveil.corpus import validate
from reveil.lexique import search
from reveil.memoire import TysonMemory
from reveil.services import docs,notes,feedback


class LocalTools(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.h=History(Path(temp.name)/'test.sqlite3')

    def test_dictionary(self):
        self.assertIn('cheval',{i['lemma'] for i in search('CHEVAUX')['forms']})
        self.assertTrue(any(len(e['senses'])>1 for e in search('chat',pos='nom')['entries']))
        self.assertTrue(search("l’école")['entries'])
        self.assertIn('école',{e['lemma'] for e in search('ecole')['entries']})
        self.assertIn('chat',search('chatt')['suggestions'])
        self.assertEqual(search('Zylfionepte',fuzzy=False)['mode'],'absent')
        self.assertTrue(search('heureux')['synonyms'])
        self.assertIn('petit',search('grand')['antonyms'])
        self.assertTrue(search('',pos='verbe')['entries'])

    def test_conjugate(self):
        self.assertTrue(any(f['person']=='1' and f['number']=='pluriel'
                            and f['lemma']=='aller' for f in search('allons')['forms']))
        self.assertTrue(any(f['tense']=='passé composé' and f['lemma']=='manger'
                            for f in search("j'ai mangé")['forms']))
        self.assertNotIn('infinitif',{f['mood'] for f in search('viens')['forms']})

    def test_separation(self):
        cid=self.h.create()
        m=self.h.notes
        m.write(cid,'tyson','Prénom','Névy')
        m=TysonMemory(m.path)
        self.assertEqual(m.relevant(cid,'tyson',"Comment je m'appelle ?")[0]['value'],'Névy')
        self.assertFalse(m.relevant(cid,'tyson','Quel temps fait-il ?'))
        self.assertFalse(m.list(cid,'yasuke'))
        self.assertFalse(m.list(cid+1,'tyson'))
        m.write(cid,'yasuke','Prénom','Yasuke')
        m.write(cid,'tyson','prenom','Norin',True)
        self.assertEqual(m.list(cid,'tyson')[0]['value'],'Norin')
        self.assertRaises(ValueError,m.clear,cid,'tyson',False)
        m.toggle(cid,'tyson',False)
        self.assertFalse(m.relevant(cid,'tyson','Mon prénom ?'))
        m.forget(cid,'tyson','Prénom')
        self.assertFalse(m.list(cid,'tyson'))
        self.assertTrue(m.list(cid,'yasuke'))
        self.h.delete(cid,True)
        self.assertFalse(m.list(cid,'yasuke'))

    def test_docs(self):
        call=lambda cid,q:docs(self.h,cid,'tyson',dict(query=q))
        cid=call(None,'/memoriser ville = Nantes')['chat']
        self.assertEqual(call(cid,'/corriger ville Angers')['notes'][0]['value'],'Angers')
        self.assertTrue(call(cid,'/synonymes calme')['info']['synonyms'])
        self.assertFalse(call(cid,'/oublier ville')['notes'])
        self.assertEqual(self.h.turns(cid),[])
        self.assertEqual(call(cid,'/profil')['profile']['name'],'TysonLM')
        self.assertRaises(ValueError,call,cid,'/commandeinvalide')

    def test_modes(self):
        h=self.h
        cid=h.create()
        h.notes.write(cid,'tyson','ville','Avelor')
        o=dict(DEFAULTS,model='D37')
        s=dict(mode='augmente',memory=True)
        q="Tu connais ma ville ?"
        ctx=build_prompt(q,[],o,s,h.notes,cid)
        self.assertIn('Avelor',ctx[0])
        self.assertEqual(ctx[3]['sources'][0]['source'],'TysonMemory')
        old=dict(status='ok',message=q,answer='Avelor.',extra=ctx[3])
        h.notes.toggle(cid,'tyson',False)
        clean=build_prompt(q,[old],o,s,h.notes,cid)
        self.assertNotIn('Avelor',clean[0])
        self.assertFalse(clean[3]['memory'])
        h.notes.toggle(cid,'tyson',True)
        with patch.object(h.notes,'relevant',side_effect=AssertionError),patch('reveil.contexte.search',side_effect=AssertionError):
            self.assertNotIn('Avelor',build_prompt(q,[old],o,{},h.notes,cid)[0])
        p=build_prompt('Qui est Gwen ?',[old],o,dict(mode='augmente',profile='yasuke'))[0]
        self.assertIn('ALPHA-56',p)
        self.assertNotIn('Avelor',p)
        p,cut,n,ctx=build_prompt('X'*480+' ville ?',[],o,s,h.notes,cid)
        self.assertLessEqual(len(p),512)
        self.assertTrue(p.endswith('ville ?\nTysonLM : '))
        self.assertGreater(ctx['dropped'],0)
        self.assertRaises(ValueError,build_prompt,q,[],o,dict(mode='direct'))
        self.assertRaises(ValueError,build_prompt,q,[],o,dict(mode='pur',memory=True))

    def test_guide(self):
        scores=torch.zeros(143)
        self.assertTrue(torch.equal(lexical_bias(scores,'Zylfionepte'),scores))
        guided=lexical_bias(scores,'cheva')
        self.assertTrue(torch.isfinite(guided).all())
        self.assertGreater(float(guided.sum()),0)
        self.assertEqual(scores.sum(),0)

    def test_reserved_budget(self):
        opt=Mock()
        folder=self.h.path.parent
        with Budget(folder).exclusive() as b:
            b.runs={'essai':5000}
            self.assertRaises(RuntimeError,b.update,'autre',opt)
            opt.step.assert_not_called()


class Parole(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e=Engine()
        cls.e.load('D37')
        cls.o=dict(DEFAULTS,model='D37',length=56,k=1)

    def test_registry(self):
        self.assertEqual(set(MODELS),{'A+','C','C34','D','D36','D36L','D37'})
        self.assertEqual(sha(OUT/'D37.pt'),MODELS['D37'][-1])
        self.assertEqual(sum(p.numel() for p in self.e.model.parameters()),MODELS['D37'][2])
        self.assertEqual(self.e.model.context,512)
        self.assertTrue(all(not p.requires_grad for p in self.e.model.parameters()))

    def test_training_split(self):
        groups=[read_json(OUT/(k+'.json')) for k in ('train','validation','tysonbench')]
        validate(*groups)
        self.assertRaises(ValueError,validate,groups[0]+[groups[-1][0]],*groups[1:])
        self.assertEqual(read_json(OUT/'selection.json')['test'],sha(OUT/'tysonbench.json'))

    def test_checkpoint_reprise(self):
        profile=read_json(OUT/'profil_parole.json')
        data=Curriculum()
        cfg,m,opt=setup('melange',data,profile,profile['threads'])
        ledger=Budget()
        ledger.runs=read_json(OUT/'budget.json')
        state=restore(read(OUT/'melange/last.pt'),m,opt,cfg,ledger)
        self.assertEqual(state['step'],state['scheduler']['step'])
        self.assertTrue(opt.state)
        self.assertLessEqual(ledger.used,5000)
        check_model(m,data)
        torch.set_num_threads(2)

    def test_memo20(self):
        rows=read_json(OUT/'memo20/results.json')['checks'][-1]['train']
        self.assertEqual(rows['exact'],sum(r['text']==r['expected'] and r['stop']=='fin' for r in rows['cases']))
        self.assertGreaterEqual(rows['exact'],18)
        self.assertEqual(len(rows['cases']),20)

    def test_decodage(self):
        e=self.e
        prefix=build_prompt('Ça roule Tyson ?',[],self.o,{})[0]
        self.assertEqual(e.codec.decode(e.codec.encode(prefix)),prefix)
        def trial(opts):
            seq=[]
            why=e.infer(prefix,opts,seq.append)
            return ''.join(seq),why
        greedy=trial(self.o)
        self.assertEqual(greedy,generate_many(e.model,[prefix],limit=56)[0])
        self.assertEqual(greedy[1],'fin')
        sampling=dict(self.o,k=24,p=.93,seed=973)
        self.assertEqual(trial(sampling),trial(sampling))
        self.assertEqual(trial(dict(self.o,length=1))[1],'limite')
        self.assertEqual(self.e.model.vocab.get(''),None)

    def test_condition(self):
        ps=[build_prompt(s,[],self.o,{})[0] for s in ('Merci beaucoup !','Bonne nuit Tyson.')]
        self.assertNotEqual(*generate_many(self.e.model,ps))
        self.assertNotEqual(encode(ps[0],self.e.model.vocab)[0],encode(ps[1],self.e.model.vocab)[0])

    def test_interruption(self):
        with self.e.exclusive():
            pieces=[]
            def cancel(t):
                pieces.append(t)
                self.e.cancel.set()
            p=build_prompt('Hello !',[],self.o,{})[0]
            self.assertEqual(self.e.infer(p,self.o,cancel),'interrompu')
            self.assertEqual(len(pieces),1)

    def test_hors_ligne(self):
        with tempfile.TemporaryDirectory() as td,patch.object(socket.socket,'connect',side_effect=AssertionError):
            h=History(Path(td)/'test.db')
            cid=h.create()
            h.notes.write(cid,'tyson','Ville','Brest')
            mode=dict(mode='augmente',memory=True)
            q="Dans quelle ville j'habite ?"
            events=[]
            respond(self.e,h,cid,q,self.o,events.append,settings=mode)
            row=History(h.path).turns(cid)[0]
            self.assertIn('Brest',row['prompt'])
            self.assertEqual(row['answer'],''.join(e['token'] for e in events if 'token' in e))
            respond(self.e,h,cid,q,self.o,events.append,settings=mode,regenerate=row['id'])
            self.assertEqual(h.turns(cid)[-1]['prompt'],row['prompt'])
            feedback(h,cid,dict(turn=row['id'],category='Incorrecte',correction='Une suggestion'))
            with h.ratings.session() as db:
                r=db.execute('SELECT * FROM ratings').fetchone()
                self.assertEqual(r['original'],row['answer'])
                self.assertEqual(r['context'],row['prompt'])
                self.assertEqual(r['training'],0)
            self.assertEqual(len(h.turns(cid)),2)
