import sqlite3
import re
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DOCUMENTS = ROOT / "documents"
DOCUMENTS.mkdir(exist_ok=True)

db = sqlite3.connect(ROOT / "documents.db")

db.execute("""
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY,
    path TEXT UNIQUE,
    fingerprint TEXT,
    chunks INTEGER
)
""")

db.execute("""
CREATE VIRTUAL TABLE IF NOT EXISTS passages
USING fts5(
    content,
    document_id UNINDEXED,
    filename UNINDEXED,
    location UNINDEXED,
    tokenize='unicode61 remove_diacritics 2'
)
""")

db.commit()


def extract(path):
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))

        for number, page in enumerate(reader.pages, 1):
            yield f"page {number}", page.extract_text() or ""

    elif suffix == ".docx":
        from docx import Document

        document = Document(str(path))

        for number, paragraph in enumerate(document.paragraphs, 1):
            yield f"paragraphe {number}", paragraph.text

        for number, table in enumerate(document.tables, 1):
            text = "\n".join(
                " | ".join(cell.text for cell in row.cells)
                for row in table.rows
            )
            yield f"tableau {number}", text

    elif suffix in (".txt", ".md"):
        yield "texte", path.read_text(
            encoding="utf-8-sig",
            errors="replace"
        )

    else:
        raise ValueError("Format non pris en charge.")


def split_text(text, size=130, overlap=25):
    words = text.split()

    for start in range(0, len(words), size - overlap):
        chunk = " ".join(words[start:start + size])

        if chunk.strip():
            yield chunk

        if start + size >= len(words):
            break


def fingerprint(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(65536), b""):
            digest.update(block)

    return digest.hexdigest()


def index_document(filename):
    path = Path(filename).expanduser().resolve()

    if not path.is_file():
        raise FileNotFoundError(str(path))

    if path.suffix.lower() not in (
        ".pdf", ".docx", ".txt", ".md"
    ):
        raise ValueError("Format non pris en charge.")

    signature = fingerprint(path)

    existing = db.execute(
        "SELECT id, fingerprint, chunks FROM documents WHERE path=?",
        (str(path),)
    ).fetchone()

    if existing and existing[1] == signature:
        return existing[2], False

    count = 0

    with db:
        if existing:
            doc_id = existing[0]

            db.execute(
                "DELETE FROM passages WHERE document_id=?",
                (doc_id,)
            )

        else:
            cursor = db.execute(
                "INSERT INTO documents(path,fingerprint,chunks) VALUES(?,?,0)",
                (str(path), signature)
            )
            doc_id = cursor.lastrowid

        for location, text in extract(path):
            for chunk in split_text(text):
                db.execute(
                    "INSERT INTO passages VALUES(?,?,?,?)",
                    (chunk, doc_id, path.name, location)
                )
                count += 1

        if not count:
            raise ValueError("Aucun texte exploitable.")

        db.execute(
            "UPDATE documents SET fingerprint=?, chunks=? WHERE id=?",
            (signature, count, doc_id)
        )

    return count, True


STOP = set("""
le la les un une des du de dans
et ou est sont avec pour sur que
qui quoi mon ma mes ton ta tes
moi toi ce ces cette en au aux
quel quelle quels quelles comment
pourquoi explique peux peut faire
donne selon document documents
""".split())


def search(query, limit=4):
    words = re.findall(r"[^\W_]+", query.lower())

    words = list(dict.fromkeys(
        word for word in words
        if len(word) > 2 and word not in STOP
    ))[:16]

    if not words:
        return []

    expression = " OR ".join(
        '"' + word + '"' for word in words
    )

    return db.execute("""
        SELECT rowid, filename, location, content
        FROM passages
        WHERE passages MATCH ?
        ORDER BY bm25(passages)
        LIMIT ?
    """, (expression, limit)).fetchall()


def list_documents():
    return db.execute(
        "SELECT id,path,chunks FROM documents ORDER BY id"
    ).fetchall()


def remove_document(doc_id):
    with db:
        db.execute(
            "DELETE FROM passages WHERE document_id=?",
            (doc_id,)
        )

        result = db.execute(
            "DELETE FROM documents WHERE id=?",
            (doc_id,)
        )

    return bool(result.rowcount)


def index_folder():
    results = []

    for path in sorted(DOCUMENTS.rglob("*")):
        if path.is_file() and path.suffix.lower() in (
            ".pdf", ".docx", ".txt", ".md"
        ):
            try:
                count, updated = index_document(path)
                results.append(
                    f"{path.name} : {count} passages"
                )
            except Exception as error:
                results.append(
                    f"{path.name} : erreur - {error}"
                )

    return results
