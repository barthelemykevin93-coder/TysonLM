"""Recherche locale. L'index de passages ne contient aucune conversation privée."""
import argparse
import json
import sqlite3
from contextlib import closing
from .traiter import DB, TOK, norm


def connect(path=DB):
    db = sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)
    db.row_factory = sqlite3.Row
    db.create_function('cle', 1, norm, deterministic=True)
    db.execute('PRAGMA cache_size=-10000')
    if db.execute("SELECT value FROM configs WHERE key='tokenizer'").fetchone()[0] != TOK:
        db.close()
        raise ValueError('Vocabulaire différent')
    return db


def find(db, phrase='', titre='', auteur='', epoque='', genre='', chapitre='', limit=6):
    fields = "w.id,w.title,w.author,w.period,w.genre,w.split,json_extract(w.record,'$.url') url"
    args, predicates = [], []
    if phrase:
        if not any(c.isalnum() for c in phrase):
            raise ValueError('Expression vide')
        fields += ",p.seq,p.section,snippet(search,0,'[',']',' … ',26) passage"
        tables = 'search JOIN passages p ON p.rid=search.rowid JOIN library w ON p.id=w.id'
        predicates.append('search MATCH ?')
        args.append('"'+phrase.replace('"','""')+'"')
    elif chapitre:
        fields += ',p.seq,p.section,substr(p.body,1,160) passage'
        tables = 'library w JOIN passages p ON p.id=w.id'
    else:
        tables = 'library w'
    for field, value in [('w.title',titre),('w.author',auteur),('w.genre',genre),('p.section',chapitre)]:
        if value:
            predicates.append('instr(cle('+field+'),?)')
            args.append(norm(value))
    if epoque:
        predicates.append('cle(w.period)=?')
        args.append(norm(epoque))
    where = ' AND '.join(predicates) or '1'
    sql = f'SELECT {fields} FROM {tables} WHERE {where} LIMIT ?'
    return [dict(r) for r in db.execute(sql, [*args, min(100,max(1,limit))])]


def lexical(db, word):
    from reveil.lexique import search, plain
    result = search(word, fuzzy=False, limit=3)
    freq = db.execute('SELECT cnt FROM lexicon WHERE term=?',(plain(word),)).fetchone()
    return dict(forme=word, occurrences_index_brut=freq[0] if freq else 0,
                lemmes=[(e['lemma'],e['pos']) for e in result['entries']],
                analyses=result['forms'][:8], flexions=result['flexions'][:8],
                sources=result['sources'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phrase', nargs='?', default='')
    for k in ('titre','auteur','epoque','genre','chapitre'):
        parser.add_argument('--'+k, default='')
    parser.add_argument('--lex',action='store_true',help='Analyser la forme avec TysonLex')
    parser.add_argument('--rares',help='Préfixe de termes rares dans l’index brut')
    parser.add_argument('--lire',help='Identifiant du texte nettoyé à lire dans l’ordre')
    parser.add_argument('--limit',type=int,default=6)
    args = vars(parser.parse_args())
    lex, prefix, uid = args.pop('lex'), args.pop('rares'), args.pop('lire')
    with closing(connect()) as db:
        if uid:
            if not db.execute('SELECT 1 FROM library WHERE id=?',(uid,)).fetchone():
                parser.error('Référence absente du catalogue actif')
            for (text,) in db.execute('SELECT body FROM passages WHERE id=? ORDER BY seq',(uid,)):
                print(text,end='')
            return
        if prefix:
            from reveil.lexique import plain, known
            s = plain(prefix)
            for row in db.execute('SELECT term,cnt FROM lexicon WHERE term>=? AND term<? AND cnt<=3 AND length(term)>4 LIMIT ?',
                                  (s,s+'\uffff',min(100,max(1,args['limit'])))):
                print(row[0], row[1], 'TysonLex' if known(row[0]) else 'à examiner')
        else:
            if lex:
                print(json.dumps(lexical(db,args['phrase']),ensure_ascii=False,indent=2))
            for hit in find(db,**args):
                print(json.dumps(hit,ensure_ascii=False))


if __name__ == '__main__':
    main()
