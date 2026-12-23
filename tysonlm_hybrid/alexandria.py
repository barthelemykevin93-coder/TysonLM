import sqlite3
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def connect(relative):
    path = (ROOT / relative).resolve()
    db = sqlite3.connect(
        path.as_uri() + "?mode=ro",
        uri=True
    )
    db.execute("PRAGMA cache_size=-4096")
    return db

library = connect(
    "tysonlibrary/indexes/bibliotheque.db"
)

lexical = connect(
    "runs/v037/tysonlex.sqlite3"
)

thesaurus = connect(
    "runs/v037/mythes.sqlite3"
)

def fold(text):
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(
        c for c in text
        if not unicodedata.combining(c)
    )

STOP = set("""
les des une dans avec pour sur que
qui quoi est sont cette ces aux
comment pourquoi explique donne
moi toi nous vous leur leurs
quel quelle quelles quels
""".split())

def search(query, limit=3):
    words = re.findall(r"[^\W_]+", fold(query))

    words = list(dict.fromkeys(
        w for w in words
        if len(w) > 2 and w not in STOP
    ))[:12]

    if not words:
        return []

    expression = " OR ".join(
        '"' + w + '"' for w in words
    )

    return library.execute("""
        SELECT p.rid, w.title, w.author,
               p.section, p.body
        FROM search
        JOIN passages p ON p.rid = search.rowid
        JOIN library w ON w.id = p.id
        WHERE search MATCH ?
        ORDER BY bm25(search)
        LIMIT ?
    """, (expression, limit)).fetchall()

def definition(word):
    return lexical.execute("""
        SELECT lemma,pos,gender,senses,register,source
        FROM entries
        WHERE fold = ?
        LIMIT 5
    """, (fold(word),)).fetchall()

def synonyms(word):
    return thesaurus.execute("""
        SELECT lemma,pos,terms
        FROM syn
        WHERE k = ? OR lemma = ?
        LIMIT 5
    """, (word.lower(), word.lower())).fetchall()

def grammar(word):
    return lexical.execute("""
        SELECT form,lemma,pos,gender,
               number,mood,tense,person
        FROM forms
        WHERE fold = ?
        LIMIT 15
    """, (fold(word),)).fetchall()

def statistics():
    queries = [
        ("Oeuvres", library,
         "SELECT COUNT(*) FROM works"),
        ("Tokens declares", library,
         "SELECT COALESCE(SUM(tokens),0) FROM works"),
        ("Passages", library,
         "SELECT COUNT(*) FROM passages"),
        ("Entrees lexicales", lexical,
         "SELECT COUNT(*) FROM entries"),
        ("Formes grammaticales", lexical,
         "SELECT COUNT(*) FROM forms"),
        ("Antonymes", lexical,
         "SELECT COUNT(*) FROM opposite"),
        ("Entrees synonymiques", thesaurus,
         "SELECT COUNT(*) FROM syn")
    ]

    for name, db, query in queries:
        value = db.execute(query).fetchone()[0]
        print(f"{name} : {value:,}")
