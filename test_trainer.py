import unittest,random,urllib.request,threading,os
from unittest.mock import patch
from tysontrainer.engine import *
from tysontrainer.__main__ import dashboard
from tysonlibrary.echantillons import Samples
from tysonlibrary.recherche import connect
class Tests(unittest.TestCase):
    def test_pools(self):
        with closing(connect()) as db:
            data=Samples(db)
            school=School(db,data)
            ids={r[1] for r in readj(HOME.parent/'tysonlibrary/reports/tysonbench.json')['test_spans']}
            self.assertFalse(ids & set(school.auth))
            self.assertFalse(ids & {r[2] for r in school.sent})
            for mode,mix in readj(HOME/'config.json')['modes'].items():
                self.assertEqual(sum(mix),100)
                for k,v in enumerate(mix):
                    if v:
                        b,mask,span=school.draw(k,random.Random(k+v),3,128)
                        self.assertGreater(len(b)-1,mask)
                        self.assertLess(max(b),len(CHARS))
            exp=Exposure(db)
            uid=next(iter(school.auth))
            exp.add(uid,5,20)
            exp.add(uid,15,20)
            self.assertEqual(Exposure(db,exp.pack()).unique,30)
            self.assertRaises(ValueError,exp.add,next(iter(ids)),0,10)
    def test_curriculum(self):
        cfg=readj(HOME/'config.json')
        m=dict(equilibre=.5,bpc=2,lexique=.8,choix=6,repetition=0,inconnus=.2)
        s=dict(flat=0,mode='Curriculum',level=1,metrics=m)
        adapt(s,m,cfg)
        self.assertEqual(s['level'],1)
        adapt(s,m|{'equilibre':.6},cfg)
        self.assertEqual(s['level'],2)
    def test_guard(self):
        cfg=readj(HOME/'config.json')
        self.assertRaises(MemoryError,guard,cfg|{'reserve_mb':99999})
    def test_panel(self):
        with patch('webbrowser.open') as w:
            server=dashboard()
            try:
                url=w.call_args.args[0]
                self.assertIn(b'TysonTrainer',urllib.request.urlopen(url).read())
                self.assertRaises(urllib.error.HTTPError,urllib.request.urlopen,url+'/bad',b'')
                from tempfile import TemporaryDirectory
                with TemporaryDirectory() as folder,patch('tysontrainer.__main__.STOP',Path(folder)/'signal'):
                    token=re.search(b'action="/([^"]+)',urllib.request.urlopen(url).read())[1].decode()
                    urllib.request.urlopen(url+'/'+token,b'').close()
                    self.assertTrue((Path(folder)/'signal').exists())
            finally:
                server.shutdown()
                server.server_close()
