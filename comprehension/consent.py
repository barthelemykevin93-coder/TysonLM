"""Accord local par correction. Aucun import implicite, export texte ou entraînement."""
import argparse
from contextlib import contextmanager, closing
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
CHARSET = ROOT / "runs" / "essai-001" / "tysonlm.metrics.json"
CHAT = ROOT / "chat_local"


def stamp():
    return datetime.now(timezone.utc).isoformat()


def fingerprint(record):
    data = json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return sha256(data.encode("utf-8")).hexdigest()


def key(text):
    return "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if c.isalnum())


def supervised(record):
    """Refuser les documents, les profils fictifs et les tours tronqués ou ambigus."""
    if record.get("profile") != "tyson" or record.get("training") != 0:
        raise ValueError("Format des retours ou profil non accepté.")
    q, a, prompt = (record[k] for k in ("question", "correction", "context"))
    if not all(isinstance(s, str) for s in (q, a, prompt, record.get('original'))):
        raise ValueError("Champs incomplets.")
    q = unicodedata.normalize("NFC", q.strip())
    a = unicodedata.normalize("NFC", a.strip())
    if not a or not key(a) or not key(q) or a == record["original"].strip():
        raise ValueError("Correction vide, sans contenu ou identique.")
    vocab = set(json.loads(CHARSET.read_bytes())["chars"])
    if len(prompt) + len(a) + 1 > 512 or len(a) > 128 or set(prompt + a) - vocab:
        raise ValueError("Hors contexte, longueur ou vocabulaire.")
    user, model = "Moi : ", "TysonLM : "
    lines = prompt.split("\n")
    if len(lines) < 2 or len(lines) % 2 or lines[-2:] != [user + q, model]:
        raise ValueError("Format de dialogue ou question tronquée. Utiliser le format avec rôles.")
    h = []
    for u, t in zip(lines[:-2:2], lines[1:-2:2]):
        if not u.startswith(user) or not t.startswith(model):
            raise ValueError("Contexte documentaire ou tours invalides.")
        h.append([u[len(user):], t[len(model):]])
    for text in [q, a, *(s for pair in h for s in pair)]:
        if (not text.strip() or not text.isprintable()
                or any(tag in text for tag in ("Moi :", "TysonLM :", "|", "�", "~"))):
            raise ValueError("Texte invalide, marqueur réservé ou séquence échappée.")
    if re.search(r"(\b\w+\b\s+)\1\1", a, re.I):
        raise ValueError("Répétition excessive.")
    return dict(q=q, h=h, a=a, family=f"perso.{record['chat']}", source="correction_locale",
                intent="AUTRE", cat="social" if not h else "contexte", split="train")


@contextmanager
def connection(path, write=False):
    mode = "rwc" if write else "ro"
    uri = path.resolve().as_uri() + "?mode=" + mode
    with closing(sqlite3.connect(uri, uri=True, timeout=3)) as db:
        db.row_factory = sqlite3.Row
        if write:
            db.execute("PRAGMA secure_delete=ON")
        with db:
            yield db


class Consent:
    def __init__(self, directory=CHAT):
        self.source = Path(directory) / "conversations.retours.sqlite3"
        self.path = Path(directory) / "accords038.sqlite3"

    @contextmanager
    def registry(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with connection(self.path, write=True) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS permissions (
                  id INTEGER PRIMARY KEY, digest TEXT NOT NULL, approved TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS settings (
                  id INTEGER PRIMARY KEY CHECK(id=1), enabled INTEGER NOT NULL, updated TEXT NOT NULL);
            """)
            yield db

    def status(self):
        if not self.path.is_file():
            return dict(actif=False, accords=[])
        with connection(self.path) as db:
            state = db.execute("SELECT enabled FROM settings WHERE id=1").fetchone()
            granted = [dict(row) for row in db.execute("SELECT * FROM permissions ORDER BY id")]
            return dict(actif=bool(state and state["enabled"] == 1), accords=granted)

    def toggle(self, enabled, confirmed=False):
        if type(enabled) is not bool or (enabled and confirmed is not True):
            raise ValueError("Activation soumise à un accord explicite.")
        with self.registry() as db:
            db.execute("INSERT OR REPLACE INTO settings VALUES (1,?,?)", (enabled, stamp()))

    def listing(self):
        if not self.source.is_file():
            return []
        with connection(self.source) as db:
            return [dict(row) for row in db.execute(
                "SELECT id, created, model, profile, category FROM ratings "
                "WHERE length(trim(correction))>0 ORDER BY id DESC")]

    def read(self, rid):
        if type(rid) is not int or rid < 1:
            raise ValueError("Identifiant invalide.")
        with connection(self.source) as db:
            row = db.execute("SELECT * FROM ratings WHERE id=?", (rid,)).fetchone()
            if row is None:
                raise ValueError("Correction introuvable.")
            return dict(row)

    def review(self, rid):
        record = self.read(rid)
        result = dict(retour=record, empreinte=fingerprint(record))
        try:
            result["exemple"] = supervised(record)
        except ValueError as exc:
            result["refus"] = str(exc)
        return result

    def approve(self, rid, digest, confirmed=False):
        if confirmed is not True:
            raise ValueError("Accord explicite nécessaire pour cette correction.")
        record = self.read(rid)
        if digest != fingerprint(record):
            raise ValueError("Empreinte invalide. Relire le retour complet.")
        supervised(record)
        with self.registry() as db:
            db.execute("INSERT OR REPLACE INTO permissions VALUES (?,?,?)", (rid, digest, stamp()))

    def revoke(self, rid):
        with self.registry() as db:
            cur = db.execute("DELETE FROM permissions WHERE id=?", (rid,))
            if cur.rowcount != 1:
                raise ValueError("Aucune autorisation pour cet identifiant.")

    def purge(self, confirmed=False):
        if confirmed is not True:
            raise ValueError("Confirmer le retrait de toutes les autorisations.")
        with self.registry() as db:
            db.execute("DELETE FROM permissions")
            db.execute("INSERT OR REPLACE INTO settings VALUES (1,0,?)", (stamp(),))

    def erase(self, rid, digest, confirmed=False):
        """Supprimer uniquement le retour ciblé, sur demande distincte de l'utilisateur."""
        if confirmed is not True:
            raise ValueError("Confirmation de suppression requise.")
        if not self.source.is_file() or type(rid) is not int or rid < 1:
            raise ValueError("Retour absent ou identifiant invalide.")
        with connection(self.source, write=True) as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM ratings WHERE id=?", (rid,)).fetchone()
            if row is None or fingerprint(dict(row)) != digest:
                raise ValueError("Retour modifié ou absent. Relire le retour complet.")
            db.execute("DELETE FROM ratings WHERE id=?", (rid,))
        if self.path.is_file():
            with self.registry() as db:
                db.execute("DELETE FROM permissions WHERE id=? AND digest=?", (rid, digest))

    def eligible(self):
        """Refuser toute correction supprimée ou modifiée après relecture."""
        state = self.status()
        if not state["actif"] or not self.source.is_file():
            return []
        result = []
        for auth in state["accords"]:
            try:
                record = self.read(auth["id"])
                if fingerprint(record) == auth["digest"]:
                    result.append(supervised(record) | {"authorization": auth})
            except ValueError:
                continue
        return result

    def additions(self, general, held_out):
        """Préparer en mémoire au plus 2 % des cibles, sans répétition ni export."""
        held_out = list(held_out)
        if not held_out:
            raise ValueError("Fournir toutes les questions de validation et de test.")
        seen = {key(r["q"]) for r in held_out}
        budget = 0
        for r in general:
            if r["split"] != "train":
                raise ValueError("Mélange réservé à l'entraînement.")
            seen.add(key(r["q"]))
            budget += len(r["a"]) + 1
        limit = budget // 49
        selected = []
        for row in self.eligible():
            sig = key(row["q"])
            cost = len(row["a"]) + 1
            if sig not in seen and cost <= limit:
                selected.append(row)
                seen.add(sig)
                limit -= cost
        return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("etat", "liste", "voir", "approuver", "activer", "desactiver", "retirer", "purger", "effacer"):
        cmd = commands.add_parser(name)
        if name in {"voir", "approuver", "retirer", "effacer"}:
            cmd.add_argument("id", type=int)
        if name in {"approuver", "effacer"}:
            cmd.add_argument("--empreinte", required=True)
        if name in {"approuver", "activer"}:
            cmd.add_argument("--autoriser", action="store_true", required=True)
        if name in {"purger", "effacer"}:
            cmd.add_argument("--confirmer", action="store_true", required=True)
    args = parser.parse_args()
    c = Consent()
    try:
        if args.action == "approuver":
            c.approve(args.id, args.empreinte, args.autoriser)
        elif args.action == "activer":
            c.toggle(True, args.autoriser)
        elif args.action == "desactiver":
            c.toggle(False)
        elif args.action == "retirer":
            c.revoke(args.id)
        elif args.action == "purger":
            c.purge(args.confirmer)
        elif args.action == "effacer":
            c.erase(args.id, args.empreinte, args.confirmer)
        if args.action == "liste":
            result = c.listing()
        elif args.action == "voir":
            result = c.review(args.id)
        else:
            result = c.status()
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except (ValueError, sqlite3.Error, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
