"""Contrôles reproductibles hors ligne. Aucune mise à jour des poids."""
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import unittest
from unittest.mock import patch
import zipfile
import zlib

from tysonlibrary import acquerir as ac
from tysonlibrary.traiter import (ROOT, BLOCK, open_db, assemble, parse, chunks, ingest, anchors,
                                 scan_duplicates, eligibility, read, tokenize, CHARS)
from tysonlibrary.recherche import connect, find, lexical
from tysonlibrary.echantillons import Samples, coverage, window
from tysonlibrary.rapport import verify


class Infrastructure(unittest.TestCase):
    def test_transfer(self):
        import io
        with TemporaryDirectory() as d,patch.object(ac,'ROOT',Path(d)),patch.object(ac.web,'urlopen') as net:
            for folder in ('raw','manifests','licenses'):(Path(d)/folder).mkdir()
            (Path(d)/'licenses/fre-README.md').touch()
            b=io.BytesIO()
            with zipfile.ZipFile(b,'w') as z:z.writestr('abc/a.xml',b'<TEI/>')
            raw=b.getvalue()
            (Path(d)/'raw/fre.part').write_bytes(raw[:9])
            resp=io.BytesIO(raw[9:])
            resp.status=206
            resp.headers={'Content-Range':f'bytes 9-{len(raw)-1}/{len(raw)}','Content-Length':len(raw)-9}
            net.return_value=resp
            ac.get('fre')
            self.assertEqual(net.call_args.args[0].get_header('Range'),'bytes=9-')
            ac.get('fre')
            self.assertEqual(net.call_count,1)
            p=Path(d)/'raw/fre.zip'
            self.assertEqual(p.read_bytes(),raw)
            p.write_bytes(b'bad')
            self.assertRaises(ValueError,ac.get,'fre')

    def test_license(self):
        from tysonlibrary.classiques import entries
        r=next(r for r,_ in entries() if r['translator'])
        self.assertTrue(eligibility(r))
        self.assertFalse(eligibility(dict(r,translator=None)))
        self.assertFalse(eligibility(dict(r,title='Un roman 2')))
        self.assertFalse(eligibility(dict(r,status='attente')))
        self.assertFalse(eligibility(dict(r,source='anr',license='CC0-1.0',death=1980)))
        self.assertFalse(eligibility(dict(r,source='fre',license='inconnue')))

    def test_clean(self):
        raw='<TEI><text><body><head>La mer</head><p>— J’ai <hi>rêvé</hi> !<note>éditeur</note></p><p>14</p></body></text></TEI>'
        parsed=parse(raw.encode())
        self.assertEqual(parsed,[('head','La mer'),('p','— J’ai rêvé !')])
        self.assertRaises(ValueError,parse,b'<!ENTITY a "b"><TEI/>')
        self.assertRaises(ValueError,assemble,[parsed])
        text,sec,_,_=assemble([parsed+[('p','La mer et le vent. '*650)],parsed])
        self.assertEqual(''.join(body for _,body in chunks(text,sec)),text)
        self.assertEqual(sum(s.startswith('Volume ') for _,s in sec),2)
        self.assertEqual(''.join(CHARS[t] for t in tokenize('œé☄')), 'œé~2604~' if 'œ' in CHARS else '~0153~é~2604~')

    def test_near(self):
        text=' '.join(f'dans le village {i} le dimanche, le boulanger chantait en portant ses pains devant le théâtre' for i in range(100))
        with closing(open_db(':memory:')) as db:
            db.executemany("INSERT INTO fingerprints VALUES(?,'a')",[(x,) for x in anchors(text)])
            self.assertRaises(ValueError,scan_duplicates,db,anchors('Préface différente. '+text))
            scan_duplicates(db,anchors('Autre texte.'))

    def test_spans(self):
        spans=[['theatre','a',0,128],['theatre','a',100,128],['social','b',0,50]]
        self.assertEqual(coverage(spans)['unique_library'],228)
        self.assertEqual(coverage(spans)['total'],306)


class Local(unittest.TestCase):
    def test_index(self):
        with closing(connect()) as db:
            rows=find(db,'Jean Valjean',auteur='hugo',titre='miserables',genre='historique',epoque='XIX',limit=2)
            self.assertTrue(rows and rows[0]['id']=='pg-17489')
            self.assertTrue(find(db,chapitre='livre',titre='miserables'))
            self.assertTrue(lexical(db,'marchait')['analyses'])
            self.assertEqual(find(db,'xyzz09839zzzz'),[])

    def test_embedded_blocks(self):
        with closing(connect()) as db:
            r=json.loads(db.execute("SELECT record FROM library WHERE id='pg-17489'").fetchone()[0])
            self.assertEqual(len(r['raw']),5)
            verify(db,r)
            self.assertRaises(ValueError,verify,db,dict(r,tokens_sha256='0'*64))
            pieces=[zlib.decompress(b[0]) for b in db.execute('SELECT data FROM chunks WHERE id=? AND seq<2 ORDER BY seq',(r['id'],))]
            self.assertEqual(window(db,r['id'],BLOCK-1,12),pieces[0][-1:]+pieces[1][:11])
            self.assertRaises(ValueError,window,db,r['id'],r['tokens']-1,20)

    def test_sets(self):
        with closing(connect()) as db:
            data=Samples(db)
            groups=[{u for u,n in data.groups[s]} for s in ('prose','theatre','validation','test')]
            self.assertEqual(len(set.union(*groups)),sum(map(len,groups)))
            self.assertEqual(data.training(12),Samples(db,data.catalog).training(12))
            self.assertRaises(ValueError,Samples,db,dict(data.catalog,absent='x'))
            for b,span in data.training(1):
                self.assertEqual(len(b),span[3]+1)
                self.assertNotIn(CHARS.index('~'),b)
            self.assertFalse(db.execute('SELECT signature FROM library GROUP BY signature HAVING COUNT(*)>1').fetchone())

    def test_resume_and_loss(self):
        from tysonlibrary.entrainer import batch,resume,read,LAST,rate,PLAN,evaluate,BEST
        import torch
        torch.set_num_threads(PLAN['threads'])
        x,y=batch([(b'\x02\x03\x04',None),(b'\x01\x05',None)])
        self.assertEqual(y.tolist(),[[3,4],[5,-100]])
        self.assertEqual(x.tolist(),[[2,3],[1,0]])
        ck=read(LAST)
        m,opt=resume(ck)
        self.assertTrue(opt.state)
        self.assertEqual(ck['scheduler'],rate(ck['step']+1))
        self.assertRaises(ValueError,resume,dict(ck,chars=list(reversed(ck['chars']))))
        best=read(BEST)
        m.load_state_dict(best['weights'],strict=True)
        with closing(connect()) as db:
            score,_=evaluate(m,Samples(db,best['catalog']).evaluation('validation',PLAN['validation']))
            self.assertAlmostEqual(score['bpc'],best['state']['best'],places=5)
