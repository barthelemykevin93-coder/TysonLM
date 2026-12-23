from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import json
import weakref
import socket
import time

from chat033 import Engine, History, DEFAULTS, MODELS, ROOT, prompt_for, validate, respond
from benchmark03 import generate


class ChatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e=Engine()

    def setUp(self):
        tmp=tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(tmp.cleanup)
        self.h=History(Path(tmp.name)/"test.sqlite3")

    def exchange(self,model="C",message="Bonjour TysonLM",cid=None,**args):
        events=[]
        opts=dict(DEFAULTS,model=model,**args)
        respond(self.e,self.h,cid,message,opts,events.append)
        return events[0]["chat"],events

    def test_C(self):
        self.e.load("C")
        self.assertEqual(self.e.model.context,128)
        self.assertEqual(sum(p.numel() for p in self.e.model.parameters()),648207)

    def test_A(self):
        self.e.load("A+")
        self.assertEqual(self.e.model.context,64)
        self.assertEqual(sum(p.numel() for p in self.e.model.parameters()),122639)

    def test_changement(self):
        self.e.load("A+")
        ref=weakref.ref(self.e.model)
        self.e.load("C")
        self.assertIsNone(ref())

    def test_checkpoint_altere(self):
        self.e.load("C")
        with patch.dict(MODELS,{"A+":(64,2,122639,"faux")}):
            self.assertRaisesRegex(ValueError,"SHA-256",self.e.load,"A+")
        self.assertEqual(self.e.name,"C")

    def test_encodage(self):
        prompt,_,_=prompt_for("Été à Noël… 🌙",[],DEFAULTS)
        self.assertIn("~1F319~",prompt)
        self.assertEqual(self.e.codec.decode(self.e.codec.encode(prompt)),prompt)

    def test_reel(self):
        for name in MODELS:
            cid,events=self.exchange(name)
            row=self.h.turns(cid)[0]
            text="".join(e.get("token","") for e in events)
            self.assertTrue(len(text)>0)
            self.assertEqual(text,row["answer"])
            reference = generate(self.e.model,self.e.codec,row["prompt"],length=DEFAULTS["length"])
            self.assertEqual(text,reference["continuation"])

    def test_bornes(self):
        for key,bad in (("seed",-1),("temperature",0),("temperature",float("nan")),("k",144),
                        ("length",257),("p",1.01),("k",False),("format","zzz"),("model","a")):
            self.assertRaises(ValueError,validate,dict(DEFAULTS,**{key:bad}))

    def test_contexte(self):
        for model,width in (("C",128),("A+",64)):
            for mode in ("roles","dialogue","suite"):
                p,cut,n=prompt_for("x"*500+"fin",[],dict(DEFAULTS,model=model,format=mode))
                self.assertEqual(len(p),width)
                self.assertTrue(cut)
                self.assertIn("fin",p)

    def test_reprise(self):
        cid,_=self.exchange(length=8)
        self.h.rename(cid,"Scène")
        self.h=History(self.h.path)
        self.assertEqual(self.h.chats()[0]["title"],"Scène")
        self.exchange("A+","Encore",cid,length=5)
        rows=self.h.turns(cid)
        self.assertEqual(len(rows),2)
        self.assertEqual(rows[-1]["included"],1)
        self.assertIn(rows[0]["answer"],rows[-1]["prompt"])
        self.assertEqual(rows[1]["settings"]["model"],"A+")
        self.assertTrue(rows[0]["finished"])

    def test_suppression(self):
        cid,_=self.exchange(length=1)
        self.assertRaises(ValueError,self.h.delete,cid,False)
        self.h.delete(cid,True)
        self.assertFalse(self.h.chats())
        with self.h.db() as d:
            self.assertEqual(d.execute("SELECT COUNT(*) FROM turns").fetchone()[0],0)

    def test_stop(self):
        def stop(e):
            if "token" in e:
                self.e.cancel.set()
        respond(self.e,self.h,None,"Bonjour TysonLM",DEFAULTS,stop)
        row=self.h.turns(self.h.chats()[0]["id"])[0]
        self.assertEqual((row["status"],len(row["answer"])),("interrompu",1))

    def test_erreurs(self):
        self.assertRaises(ValueError,self.exchange,message=" ")
        self.assertRaises(ValueError,self.exchange,message="abc\t")
        with self.e.exclusive():
            self.assertRaises(RuntimeError,self.exchange)
        self.assertFalse(self.h.chats())

    def test_hors_ligne(self):
        with patch.object(socket.socket,"connect",side_effect=AssertionError):
            self.exchange(length=4)

    def test_cpu_memoire(self):
        with patch("chat033.psutil.virtual_memory") as vm:
            vm.return_value.available=0
            self.assertRaises(MemoryError,self.exchange)
        self.assertEqual(next(self.e.model.parameters()).device.type,"cpu")


if __name__=="__main__":
    import psutil
    start=time.perf_counter()
    engine=Engine()
    engine.load("C")
    demo=dict(version="0.3.3",threads=engine.threads,load_s=time.perf_counter()-start)
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        h=History(Path(folder)/"demo.sqlite3")
        cid=None
        for message in ("Bonjour TysonLM","Que vois-tu ?"):
            events=[]
            respond(engine,h,cid,message,dict(DEFAULTS,length=48),events.append)
            cid=events[0]["chat"]
        demo.update(turns=h.turns(cid),peak_mib=psutil.Process().memory_info().peak_wset/2**20)
    print(json.dumps(demo,ensure_ascii=False))
    path=ROOT/"rapports/demo-chat033.json"
    with path.open("x",encoding="utf-8") as f:
        json.dump(demo,f,ensure_ascii=False,indent=2)
