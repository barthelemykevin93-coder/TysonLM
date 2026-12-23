
import sqlite3
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT/"tysonlibrary/indexes/bibliotheque.db"

STOP = set(
    "le la les un une des du de dans pour par "
    "avec sur est sont que qui quoi comment "
    "pourquoi selon peux tu moi mon ma mes "
    "explique donne trouve alexandria".split()
)

def search(query, limit=3):
    words = re.findall(r"[^\W_]+", query.lower())
    words = list(dict.fromkeys(
        w for w in words
        if len(w) > 2 and w not in STOP
    ))[:8]

    if not words:
        return []

    expression = " OR ".join(
        '"' + word + '"' for word in words
    )

    db = sqlite3.connect(
        DB.resolve().as_uri()+"?mode=ro",
        uri=True
    )

    try:
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA cache_size=-8192")
        db.execute("PRAGMA mmap_size=0")

        rows = db.execute(
            '''
            SELECT p.rid, w.title, w.author,
                   w.source, p.section,
                   snippet(search,0,'','','...',48),
                   search.rank
            FROM search
            JOIN passages p ON p.rid=search.rowid
            JOIN works w ON w.id=p.id
            WHERE search MATCH ?
            ORDER BY search.rank
            LIMIT ?
            ''',
            (expression, max(1,min(int(limit),5)))
        ).fetchall()

        return [
            {
                "id": r[0],
                "title": r[1],
                "author": r[2],
                "source": r[3],
                "section": r[4],
                "text": r[5],
                "score": r[6]
            }
            for r in rows
        ]
    finally:
        db.close()
