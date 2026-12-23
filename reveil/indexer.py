"""Import CSV en flux. Les définitions et le thésaurus gardent des fichiers séparés."""
import csv
import gzip
import json
import sqlite3
import time
from pathlib import Path
import psutil
from .acquisition import RAW
from .lexique import DB, SYN, key, plain, DATA

MOT = 'Mot Valide · Wiktionnaire, Lexique 3.83 et wordfreq · CC BY-SA 4.0'
MAISON = 'TysonLex · rédaction originale · CC BY-SA 4.0'
TRANSLATE = dict(singular='singulier',plural='pluriel',indicative='indicatif',subjunctive='subjonctif',
                 conditional='conditionnel',participle='participe',imperative='impératif',
                 infinitive='infinitif', present='présent',future='futur',past='passé',
                 imperfect='imparfait', m='masculin', f='féminin')
TRANSLATE['simple past']='passé simple'


def rows(name):
    with gzip.open(RAW/(name+'.csv.gz'),'rt',encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)


def entries(positions, stats):
    for r in rows('lemmas'):
        w = r['lemma']
        senses = json.loads(r['definitions'])
        if len(senses)!=int(r['sense_count']) or not all(isinstance(d,str) and d.strip() for d in senses):
            raise ValueError(w)
        stats['senses'] += len(senses)
        positions[r['pos']] = r['pos_fr']
        yield (key(w), plain(w), w, r['pos_fr'], TRANSLATE.get(r['gender'],r['gender']), r['definitions'],
               r['register'], r['domain'], r['region'], float(r['zipf_frequency'] or 0), MOT)
    for line in (DATA/'expressions.txt').read_text(encoding='utf8').splitlines():
        w,pos,meaning = line.split('|')
        stats['senses'] += 1
        yield key(w),plain(w),w,pos,'',json.dumps([meaning],ensure_ascii=False),'','','',None,MAISON


def forms(positions,stats):
    for r in rows('forms'):
        w = r['form']
        # La source a quelques étiquettes infinitif sur des formes manifestement fléchies.
        if r['mood']=='infinitive' and key(w)!=key(r['lemma']):
            stats['quarantine'] += 1
            continue
        yield (key(w),plain(w),w,key(r['lemma']),r['lemma'],positions.get(r['pos'],r['pos']),
               *(TRANSLATE.get(r[f],r[f]) for f in ('gender','number','mood','tense','person')),
               float(r['zipf_frequency']) if r['zipf_frequency'] else None)


def thesaurus():
    with (RAW/'thes_fr.dat').open(encoding='utf8') as f:
        if next(f).strip()!='UTF-8':
            raise ValueError('Encodage inattendu')
        for line in f:
            w,n=line.rstrip().rsplit('|',1)
            for _ in range(int(n)):
                pos,*terms=next(f).rstrip().split('|')
                yield key(w),w,pos.strip('()'),json.dumps(terms,ensure_ascii=False)


def dictionary(db,stats):
    positions = {'auxiliary verb':'auxiliaire'}
    db.executescript("""
    CREATE TABLE entries(k TEXT,fold TEXT,lemma TEXT,pos TEXT,gender TEXT,senses TEXT,
                         register TEXT,domain TEXT,region TEXT,freq REAL,source TEXT);
    CREATE TABLE forms(k TEXT,fold TEXT,form TEXT,l TEXT,lemma TEXT,pos TEXT,gender TEXT,
                       number TEXT,mood TEXT,tense TEXT,person TEXT,freq REAL);
    CREATE TABLE opposite(k TEXT,other TEXT,PRIMARY KEY(k,other));
    """)
    db.executemany('INSERT INTO entries VALUES (?,?,?,?,?,?,?,?,?,?,?)',entries(positions,stats))
    db.executemany('INSERT INTO forms VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',forms(positions,stats))
    for line in (DATA/'opposes.txt').read_text(encoding='utf8').splitlines():
        a,b = line.split('|')
        db.executemany('INSERT INTO opposite VALUES(?,?)',[(key(a),b),(key(b),a)])
    db.create_function('rev',1,lambda s:s[::-1])
    db.executescript("""
    CREATE INDEX lemme ON entries(k);
    CREATE INDEX deaccent ON entries(fold);
    CREATE INDEX classe ON entries(pos,freq DESC,k);
    CREATE INDEX flexion ON forms(k);
    CREATE INDEX deaccent_form ON forms(fold);
    CREATE INDEX conjugaison ON forms(l,mood,tense,person);
    CREATE TABLE words(k TEXT PRIMARY KEY,fold TEXT,back TEXT,n INTEGER,freq REAL) WITHOUT ROWID;
    INSERT INTO words SELECT k,fold,rev(fold),length(fold),max(freq) FROM
        (SELECT k,fold,freq FROM entries UNION ALL SELECT k,fold,freq FROM forms) GROUP BY k;
    CREATE INDEX fwd ON words(fold,n);
    CREATE INDEX bwd ON words(back,n);
    CREATE INDEX frequent ON words(freq DESC,k);
    ANALYZE;
    """)
    stats['distinct_lemmas'] = db.execute('SELECT count(DISTINCT k) FROM entries').fetchone()[0]
    for tab in ('entries','forms','words','opposite'):
        stats[tab] = db.execute('SELECT count(*) FROM '+tab).fetchone()[0]


def synonyms(db,stats):
    db.execute('CREATE TABLE syn(k TEXT,lemma TEXT,pos TEXT,terms TEXT)')
    db.executemany('INSERT INTO syn VALUES(?,?,?,?)',thesaurus())
    db.execute('CREATE INDEX synkey ON syn(k)')
    stats['syn_groups'] = db.execute('SELECT count(*) FROM syn').fetchone()[0]
    stats['syn_lemmas'] = db.execute('SELECT count(DISTINCT k) FROM syn').fetchone()[0]


def build():
    import hashlib
    sources = json.loads((RAW/'sources.json').read_bytes())
    for name,row in sources.items():
        with (RAW/name).open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=row['sha256']:
                raise ValueError('Source modifiée '+name)
    began = time.perf_counter()
    stats = dict(senses=0,quarantine=0,download=sum(r['bytes'] for r in sources.values()))
    for path,fn in [(DB,dictionary),(SYN,synonyms)]:
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp = path.with_suffix('.tmp')
        if tmp.exists():
            raise FileExistsError('Une construction inachevée existe '+str(tmp))
        db = sqlite3.connect(tmp)
        try:
            db.execute('PRAGMA cache_size=-12288')
            with db:
                fn(db,stats)
            if db.execute('PRAGMA integrity_check').fetchone()[0]!='ok':
                raise IOError('Index SQLite endommagé')
        finally:
            db.close()
        tmp.replace(path)
        stats[path.name] = path.stat().st_size
    stats.update(seconds=time.perf_counter()-began,peak_mib=psutil.Process().memory_info().peak_wset/2**20)
    (DB.parent/'lexique.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
    print(stats)


if __name__=='__main__':
    build()
