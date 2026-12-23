"""Tests v0.3. Aucune mise à jour des poids."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import json
import math

import torch

from apprentissage03 import (Run, origin, load03, batch, blocks, summed_loss, evaluate,
                             scores, profile, rate)
from benchmark03 import distribution, generate, Bigram
from corpus03 import read_source, render, build, chunks
from memoire import Memoire, Statut, TypeFiche
from tokens03 import fit


class Donnees03(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_encodages(self):
        path = self.root/"x.txt"
        for codec in ("utf-16","utf-8-sig","cp1252"):
            path.write_bytes("— L’été\r\n\r\n« Œil »".encode(codec))
            self.assertEqual(read_source(path)[0],"— L’été\n\n« Œil »")
        path.write_bytes(b" ")
        self.assertRaises(ValueError,read_source,path)

    def test_dialogue(self):
        text, turns = render('[{"text":"— Oui.","speaker":"Ana"},{"text":""},{"text":"Elle rit."}]')
        self.assertEqual((text,turns),("— Oui.\n\nElle rit.",{"Ana":1}))
        self.assertRaises(ValueError,render,'[{"text":"", "speaker":"X"}]')

    def test_partitions(self):
        entries = []
        path = self.root/"items.json"
        for i,s in enumerate(("train","validation","test","train")):
            file = self.root/f"{i}.txt"
            file.write_text("abc"[i%3]*75)
            entries.append(dict(split=s,work=str(i),path=file.name,license="test",source="test"))
        path.write_text(json.dumps(entries))
        self.assertEqual(len(build(path)[1]["duplicates"]),1)
        (self.root/"1.txt").write_text("a"*65+"suite")
        self.assertRaises(ValueError,build,path)
        (self.root/"1.txt").write_text("a"*75)
        self.assertRaises(ValueError,build,path)
        entries[1]["work"]="0"
        path.write_text(json.dumps(entries))
        self.assertRaises(ValueError,build,path)

    def test_decoupage(self):
        text = "Je reviens.\n\n— Ah ? "*7
        rows = list(chunks(text,16))
        self.assertEqual("".join(y for _,y in rows),text)
        self.assertEqual(rows[1][0],rows[0][1][-1])
        self.assertTrue(all(0<len(y)<=16 for _,y in rows))

    def test_continuites(self):
        with Memoire(self.root/"demo.sqlite3") as m:
            for world in ("matin","soir"):
                for k, kind in enumerate((TypeFiche.PERSONNAGE, TypeFiche.RELATION,TypeFiche.EVENEMENT)):
                    key = m.proposer(world,"a",kind,world,ordre=3-k)
                    m.decider(world,key,Statut.CANON)
            other = m.proposer("soir","a",TypeFiche.RELATION,"brouillon")
            m.decider("soir",other,Statut.EXCLU)
            self.assertEqual([x.texte for x in m.consulter("matin")],["matin"]*3)
            self.assertEqual(m.consulter("soir")[1].type_fiche,TypeFiche.RELATION)
            self.assertEqual(m.consulter("matin",Statut.EXCLU),[])


class Modeles03(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.docs,cls.stats = build()
        cls.old,tok,_ = origin()
        cls.codecs = {k:fit(cls.docs["train"],tok.chars,k) for k in ("char","bpe","unigram")}

    def test_codec(self):
        for codec in self.codecs.values():
            for doc in self.docs["validation"]:
                self.assertEqual(codec.decode(codec.encode(doc)),doc)
            self.assertRaises(ValueError,codec.decode,torch.tensor([-1]))
            self.assertRaises(ValueError,codec.encode,"🌙")

    def test_branches(self):
        a,b = [Run(k,"rapide",self.docs,self.stats) for k in ("A","B")]
        for p,q in zip(a.model.parameters(),self.old.parameters(),strict=True):
            self.assertTrue(torch.equal(p,q))
        self.assertNotEqual(a.model.head.out_features,b.model.head.out_features)
        self.assertEqual([n for _,n in a.train_rows],[n for _,n in b.train_rows])
        self.assertEqual(len(a.val),len(b.val))
        self.assertEqual(a.train_rows[-1][0][-1],a.codec.eos)

    def test_padding(self):
        rows = blocks(["La pluie.","Le jardin d’été."],self.codecs["char"],64)
        _,y = batch(rows)
        self.assertIn(-100,y)
        with torch.no_grad():
            separate = sum(summed_loss(self.old,[r]) for r in rows)
            torch.testing.assert_close(separate,summed_loss(self.old,rows))

    def test_decodage(self):
        logits = torch.tensor([2.,1.,0.])
        self.assertEqual(distribution(logits,1,1,1).tolist(),[1,0,0])
        self.assertEqual(distribution(logits,1,0,.2).tolist(),[1,0,0])
        for options in ((0,1,.9),(1,4,1),(1,2,-1)):
            self.assertRaises(ValueError,distribution,logits,*options)
        codec = self.codecs["char"]
        a,b = [generate(self.old,codec,"Le ",length=10) for _ in range(2)]
        self.assertEqual(a["continuation"],b["continuation"])
        with patch("benchmark03.torch.multinomial",return_value=torch.tensor([codec.eos])):
            self.assertEqual(generate(self.old,codec,"Le ")["stop"],"fin")
        self.assertRaises(ValueError,generate,self.old,self.codecs["bpe"],"La ")

    def test_bits(self):
        self.assertEqual(scores(math.log(2)*10,5,10)["bits_character"],1.)
        self.assertEqual(scores(math.log(2)*10,10,10)["bits_character"],1.)
        ref = Bigram(self.docs["train"],self.codecs["char"])
        self.assertEqual(ref.score(self.docs["validation"])["characters"],1407)

    def test_profils(self):
        for name in ("rapide","standard","approfondi"):
            cfg = profile(name)
            self.assertLess(rate(cfg,cfg["steps"]),rate(cfg,cfg["steps"]//10))

    def test_reprise_sans_mise_a_jour(self):
        for branch in ("A","B"):
            with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
                r = Run(branch,"rapide",self.docs,self.stats)
                r.directory=Path(tmp)
                r.save()
                ref = r.backward()
                m,c,s = load03(next(Path(tmp).glob("*.pt")))
                self.assertEqual(c.spec,r.codec.spec)
                self.assertEqual(s["track"]["step"],0)
                r.restore()
                self.assertEqual(ref,r.backward())
                r.meta["corpus"] = ""
                self.assertRaises(ValueError,r.restore)
