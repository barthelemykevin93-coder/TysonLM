"""Publie les manifestes, sans décompresser plus d'un bloc de données à la fois."""
import csv
import hashlib
import json
import re
import time
import zlib
from collections import Counter
from contextlib import closing, contextmanager
from .traiter import (ROOT, META, TOK, open_db, read, write, digest, resources, eligibility,
                      author_key, norm, group, DB)
from .classiques import entries


def named(a):
    s = author_key(a)
    return bool(s and s not in ('anonyme','anonymous','inconnu','unknown','anonymes')
                and 'divers' not in s and not s.startswith('traditions'))


def verify(db, r):
    # Relire les blocs dans l'ordre. Aucune seconde tokenisation.
    for table, field, key, size in [('chunks','data','tokens_sha256','tokens'),
                                    ('passages','body','sha256','chars')]:
        h = hashlib.sha256()
        n = 0
        for i, (seq,b) in enumerate(db.execute(f'SELECT seq,{field} FROM {table} WHERE id=? ORDER BY seq',(r['id'],))):
            if seq != i:
                raise ValueError('Bloc manquant '+r['id'])
            if field == 'body':
                n += len(b)
                h.update(b.encode())
            else:
                data = zlib.decompress(b)
                n += len(data)
                h.update(data)
        if h.hexdigest() != r[key] or n != r[size]:
            raise ValueError('Empreinte '+r['id']+' '+key)


@contextmanager
def output(path):
    tmp = path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8-sig' if path.suffix=='.csv' else 'utf8',newline='') as f:
        yield f
    tmp.replace(path)


def line(f,item):
    f.write(json.dumps(item,ensure_ascii=False)+'\n')


def run(check=True):
    start = time.perf_counter()
    m = ROOT/'manifests'
    report = ROOT/'reports/bilan.json'
    if check:
        for k in ('anr','rom','fre'):
            if digest(ROOT/'raw'/(k+'.zip')) != read(m/(k+'.json'))['sha256']:
                raise ValueError('Archive '+k)
        for rec, expected in entries():
            if [digest(ROOT/'raw'/f) for f in rec['raw']] != expected:
                raise ValueError('Source '+rec['id'])
    counts = {k:Counter() for k in ['source','genre','period','language','split','license']}
    totals, tokens, damaged = Counter(), Counter(), 0
    share = ttr = 0
    authors, titles = {}, {}
    pool = {k:set() for k in ('train','validation','test')}
    historical = {norm(x['title'].split(' (')[0]):x['split'] for x in read(ROOT.parent/'edition031/sources.json')[:10]}
    with closing(open_db()) as db,output(m/'catalogue.jsonl') as catalog,output(m/'licences.csv') as licences, \
            output(ROOT/'quarantine/attente.jsonl') as pending,output(ROOT/'metadata/reserve.jsonl') as reserve:
        if check:
            if [tuple(row) for row in db.execute('PRAGMA quick_check')] != [('ok',)]:
                raise ValueError('Base incohérente')
            print('SQLite vérifié',flush=True)
        with db:
            db.execute("DELETE FROM held WHERE reason IN ('Volume potentiellement isolé ou droits à revoir','Conflit de répartition historique','Variante de titre du même auteur')")
            for uid, data in db.execute('SELECT id,record FROM works'):
                r = json.loads(data)
                if not eligibility(dict(r,status='admissible')):
                    db.execute('INSERT OR IGNORE INTO held VALUES(?,?)',(uid,'Volume potentiellement isolé ou droits à revoir'))
                key = norm(re.sub(r'\s*\(\d{4}\)$','',r['title']).split(':')[0])
                if key in historical and r['split']!=historical[key]:
                    db.execute('INSERT OR IGNORE INTO held VALUES(?,?)',(uid,'Conflit de répartition historique'))
                if key in titles and titles[key]==author_key(r['author']):
                    db.execute('INSERT OR IGNORE INTO held VALUES(?,?)',(uid,'Variante de titre du même auteur'))
                titles[key] = author_key(r['author'])
        kept = set()
        fields = 'id title author year issued edition original language translator source url license retrieved scope sha256 split'.split()
        writer = csv.DictWriter(licences,fieldnames=fields,delimiter=';',extrasaction='ignore')
        writer.writeheader()
        for (data,) in db.execute('SELECT record FROM library ORDER BY id'):
            r = json.loads(data)
            if r['tokenizer']!=TOK or r['split']!=group(r):
                raise ValueError('Métadonnées incompatibles '+r['id'])
            if check:
                verify(db,r)
            kept.add(r['id'])
            for k,c in counts.items():
                c[r[k]] += 1
            for k in ('words','chars','tokens','paragraphs','chapters','scenes','duplicates','damaged'):
                totals[k] += r.get(k,0)
            totals['sections'] += len(r['sections'])
            tokens[r['split']] += r['tokens']
            damaged += int(bool(r.get('damaged',0)))
            share += r['dialogue']*r['paragraphs']
            ttr += r['diversity']
            for a in r['authors']:
                if named(a):
                    authors.setdefault(author_key(a),a)
                    pool[r['split']].add(author_key(a))
            r['edition'] = r['edition'].removesuffix(' · unknown').rstrip(' ·')
            r['statut_juridique'] = 'Usage local retenu selon la notice de la source, voir licence'
            line(catalog,r)
            writer.writerow(r)
            if len(kept)%100==0:resources()
        rejects = dict(db.execute('SELECT id,reason FROM rejected UNION SELECT id,reason FROM held'))
        waiting = ready = 0
        for r in read(META)+[rec for rec,_ in entries()]:
            uid=r.get('id')
            if uid in kept:continue
            if uid in rejects or not eligibility(r):
                r.update(status='attente',motif=rejects.get(uid) or ', '.join(r['reasons']) or 'édition à vérifier')
                line(pending,r)
                waiting+=1
            else:
                line(reserve,r)
                ready+=1
        if (ROOT/'raw/15458-8.zip').exists():
            line(pending,dict(id='pg-15458',motif='Volume isolé, Équilbecq',source='https://www.gutenberg.org/ebooks/15458'))
            waiting+=1
        write(ROOT/'metadata/auteurs.json',authors)
        passages = db.execute('SELECT count(*) FROM passages p JOIN library w ON p.id=w.id').fetchone()[0]
        if check:
            # FTS5 vérifie également la correspondance avec la table de contenu externe.
            with db:db.execute("INSERT INTO search(search,rank) VALUES('integrity-check',1)")
    n=len(kept)
    if not n:
        raise ValueError("Aucune œuvre retenue")
    done=sum(x.stat().st_size for x in (ROOT/'raw').iterdir() if x.is_file())
    spent=sum(read(m/'download.json').values())+sum(t['bytes'] for t in read(m/'miroir.json').values())
    d=dict(works=n,named_author_keys=len(authors),sections_notes='Titres explicites, numéros seuls non comptés comme chapitres.',
           passages=passages,volume_totals=totals,counts=counts,split_tokens=tokens,
           authors_outside_train={k:len(pool[k]-pool['train']) for k in ['validation','test']},
           damaged_works=damaged,mean_chars=round(totals['chars']/max(1,n)),mean_type_token_ratio=ttr/max(1,n),
           approximate_dialogue=share/max(1,totals['paragraphs']),pending=waiting,reserve=ready,
           raw_bytes=done,download_budget_booked=spent,index_bytes=DB.stat().st_size,tokenizer=TOK,
           checked=check,seconds=round(time.perf_counter()-start,2),**resources())
    write(report,d)
    print(n,totals,counts['split'],tokens,'attente',waiting,'réserve',ready,flush=True)
    return d


if __name__=='__main__':
    run()
