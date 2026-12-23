from pathlib import Path
from tempfile import TemporaryDirectory
import random
import unittest
from unittest.mock import patch

import torch

from corpus031 import CHARS, Overlap, project, read, render
from reseau031 import (Trial, Stream, architecture, read_manifest, split_batch, monitor,
                       BRANCHES, config, read_checkpoint, PARENT_HASH)
from modele import TysonLM


class Corpus031(unittest.TestCase):
    def test_indicateurs(self):
        from benchmark031 import indicators
        scores = indicators("— Oui ! Oui ! Oui !",{"oui"})
        self.assertEqual((scores["words"],scores["known"],scores["dialogue_marks"]),(3,3,1))
        self.assertGreater(scores["repeated"],0)

    def test_lissage(self):
        from benchmark031 import Frequency
        with patch("benchmark031.monitor"):
            ref=Frequency([dict(id="local1",split="train")])
        for n in (2,3):
            ids = [2,3,4,5]
            actual = sum(-ref.logits(ids[:i],n)[ids[i]].item() for i in range(1,len(ids)))
            self.assertAlmostEqual(ref.score(bytes(ids),n),actual)
            self.assertAlmostEqual(ref.logits(ids,n).exp().sum().item(),1.)

    def test_roleplay_exemple(self):
        from corpus031 import BASE
        import json
        rows=json.loads((BASE/"roleplay-exemple.json").read_bytes())["turns"]
        self.assertIn("Elle retourne",render(rows))
        self.assertNotIn("Je range les chaises",render(rows))

    def test_roleplay(self):
        rows = [dict(role="instruction",text="suite"),dict(role="utilisateur",text="Et ?"),
                dict(role="action",text="Il sourit."),dict(role="personnage",speaker="Luc",text="— Oui.")]
        self.assertEqual(render(rows),"Il sourit.\n\n— Oui.")
        self.assertRaises(ValueError,render,[dict(role="personnage",text="Bonjour")])

    def test_doublons(self):
        seen = Overlap()
        t = " ".join("mot"+chr(97+i//20)+chr(97+i%20) for i in range(100))
        seen.add("un","train",t)
        self.assertRaises(ValueError,seen.add,"deux","test",t.upper())
        self.assertRaises(ValueError,seen.add,"trois","test",t+" ici")

    def test_corruption(self):
        with TemporaryDirectory() as d:
            f = Path(d)/"essai.txt"
            f.write_bytes(b"abc\x00")
            self.assertRaises(ValueError,read,f)

    def test_projection(self):
        self.assertEqual(project("Été ñ"),"Été ~00F1~")
        self.assertTrue(set(project("ºñ°")).issubset(CHARS))

    def test_partitions(self):
        corpus,_ = read_manifest()
        self.assertEqual(len({x["id"] for x in corpus["works"]}),len(corpus["works"]))
        rng = random.Random(42)
        stream = Stream(corpus["works"])
        ids = [stream.get(rng,j)[0] for j in range(16)]
        for width in (64,128):
            rows = split_batch(ids,width)
            self.assertTrue(torch.equal(torch.cat([x[1:] for x,_ in rows]),torch.cat([x[1:] for x in ids])))


class Reseaux031(unittest.TestCase):
    def test_marge(self):
        with patch("reseau031.psutil.virtual_memory") as vm:
            vm.return_value.available=1_999_999_999
            self.assertRaises(MemoryError,monitor)

    def test_profils(self):
        self.assertEqual([config(n)["steps"] for n in ("diagnostic","initial","renforce","approfondi")],
                         [50,500,2000,10000])

    def test_causalite_c(self):
        torch.set_num_threads(2)
        m = TysonLM(len(CHARS),**architecture("C")).eval()
        self.assertEqual(sum(p.numel() for p in m.parameters()),648207)
        ids = torch.randint(len(CHARS),(2,128))
        with torch.no_grad():
            a = m(ids)
            ids[:,64:] = (ids[:,64:]+1)%len(CHARS)
            self.assertTrue(torch.equal(a[:,:64],m(ids)[:,:64]))

    def test_branches(self):
        trials = []
        for b in BRANCHES:
            r = Trial(b,"diagnostic")
            self.assertEqual(r.meta["params"],648207 if b=="C" else 122639)
            self.assertEqual(r.meta["parent"],PARENT_HASH if b=="A+" else None)
            trials.append(r.model.token.weight[0].detach().clone())
        self.assertFalse(torch.equal(trials[0],trials[1]))

    def test_reprise_zero(self):
        r = Trial("A0","diagnostic")
        with TemporaryDirectory() as d:
            r.directory=Path(d)
            r.track["history"]=[dict(min_available_mb=2345)]
            r.save(True)
            expected = r.rng.random()
            r.restore()
            self.assertEqual(r.rng.random(),expected)
            m,state = read_checkpoint(r.directory/"best.pt")
            self.assertTrue(torch.equal(m.head.weight,r.model.head.weight))
            r.meta["corpus"] = ""
            self.assertRaises(ValueError,r.restore)
