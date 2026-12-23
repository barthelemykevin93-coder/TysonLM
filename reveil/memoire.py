"""TysonMemory et retours, fichiers locaux distincts, sans import vers les corpus."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3

from .lexique import key, plain

CONFIG = Path(__file__).with_name('profils.json')
FEEDBACK = ('Correcte','Incorrecte','Incompréhensible','Hors sujet','Trop courte','Répétitive',
            'Bonne réponse','Proposer une meilleure réponse')
RELATED = {
    'prenom': 'prenom nom appelle appelles appeler identite surnom',
    'nom': 'prenom nom appelle appelles appeler identite',
    'ville': 'ville commune habite domicile residence reside loge vis',
    'couleur': 'couleur teinte couleur coloris couleurs',
    'animal': 'animal chat chien animaux compagnon croquettes',
    'loisir': 'loisirs loisir passe-temps activite passion sport',
    'etudes': 'etudes bts etudie formation ecole cours',
    'projet': 'projet projets objectif cree',
    'metier': 'metier travail travaille profession emploi boulot',
    'preference': 'preference prefere preferes favori favorite prefere choix',
}


def tokens(s):
    return set(re.findall(r'\w+',plain(s)))


def profiles():
    p = json.loads(CONFIG.read_bytes())
    if not isinstance(p,dict) or 'tyson' not in p:
        raise ValueError('Fichier de profils invalide')
    for item in p.values():
        if not isinstance(item['facts'],dict) or not item['name'] or not item['universe']:
            raise ValueError('Fiche incomplète')
    return p


def scope(profile):
    p=profiles()
    if not isinstance(profile,str) or profile not in p:
        raise ValueError('Profil inconnu')
    return profile+'@'+p[profile]['universe']


def profile_context(profile, q):
    doc=profiles()[profile]
    if profile=='tyson':
        return ''
    terms=tokens(q)
    facts=sorted(((len(tokens(k)&terms),v) for k,v in doc['facts'].items()),reverse=True)
    identity = doc['name']+', '+doc['universe']
    parts=[s for score,s in facts[:2] if score] or [doc['description']]
    return '['+identity+' · '+' '.join(parts)+']'


def valid_text(s,n):
    if not isinstance(s,str) or not 1<=len(s.strip())<=n or not s.isprintable():
        raise ValueError(f'Texte attendu sur une ligne, de 1 à {n} caractères.')
    return s.strip()


def stamp():
    return datetime.now(timezone.utc).isoformat()


class Local:
    def __init__(self,path):
        self.path=Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.session() as db:
            db.executescript(self.schema)

    @contextmanager
    def session(self):
        db=sqlite3.connect(self.path,timeout=4)
        db.row_factory=sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()


class TysonMemory(Local):
    schema = """
      CREATE TABLE IF NOT EXISTS notes(
        chat INTEGER, scope TEXT, k TEXT, label TEXT, value TEXT, updated TEXT,
        PRIMARY KEY(chat,scope,k));
      CREATE TABLE IF NOT EXISTS prefs(
        chat INTEGER, scope TEXT, enabled INTEGER, PRIMARY KEY(chat,scope));
    """

    @staticmethod
    def identity(cid,profile):
        if type(cid)!=int or cid<1:
            raise ValueError("Ouvrir d'abord une conversation.")
        return cid,scope(profile)

    def enabled(self,cid,profile):
        identity=self.identity(cid,profile)
        with self.session() as db:
            row=db.execute('SELECT enabled FROM prefs WHERE chat=? AND scope=?',identity).fetchone()
            return row is None or bool(row[0])

    def toggle(self,cid,profile,on):
        if not isinstance(on,bool):
            raise ValueError('Interrupteur invalide')
        with self.session() as db:
            db.execute('INSERT OR REPLACE INTO prefs VALUES (?,?,?)',(*self.identity(cid,profile),int(on)))

    def list(self,cid,profile):
        with self.session() as db:
            rows=db.execute('SELECT label,value,updated FROM notes WHERE chat=? AND scope=? ORDER BY updated DESC',
                            self.identity(cid,profile))
            return [dict(r) for r in rows]

    def write(self,cid,profile,label,value,correct=False):
        label,value=valid_text(label,45),valid_text(value,280)
        k=plain(label)
        if not tokens(k) or any(t in label+value for t in ('[',']','TysonLM :','Moi :')):
            raise ValueError('Clé ou contenu de mémoire invalide.')
        ident=self.identity(cid,profile)
        with self.session() as db:
            if correct:
                if not db.execute('UPDATE notes SET label=?,value=?,updated=? WHERE chat=? AND scope=? AND k=?',
                                  (label,value,stamp(),*ident,k)).rowcount:
                    raise ValueError('Mémoire absente.')
            else:
                try:
                    db.execute('INSERT INTO notes VALUES(?,?,?,?,?,?)',(*ident,k,label,value,stamp()))
                except sqlite3.IntegrityError as exc:
                    raise ValueError('Cette clé existe. Utiliser /corriger.') from exc

    def forget(self,cid,profile,label):
        with self.session() as db:
            if not db.execute('DELETE FROM notes WHERE chat=? AND scope=? AND k=?',
                              (*self.identity(cid,profile),plain(valid_text(label,45)))).rowcount:
                raise ValueError('Mémoire absente.')

    def clear(self,cid,profile,confirm):
        if confirm is not True:
            raise ValueError('Confirmer la suppression des mémoires du profil.')
        with self.session() as db:
            db.execute('DELETE FROM notes WHERE chat=? AND scope=?',self.identity(cid,profile))

    def remove_chat(self,cid):
        with self.session() as db:
            for tbl in ['notes','prefs']:
                db.execute('DELETE FROM '+tbl+' WHERE chat=?',(cid,))

    def relevant(self,cid,profile,q):
        if not cid or not self.enabled(cid,profile):
            return []
        terms=tokens(q)
        hits=[]
        for r in self.list(cid,profile):
            k=plain(r['label'])
            direct=tokens(k)&terms
            near=tokens(RELATED.get(k,''))&terms
            score=len(direct)*4+len(near)
            if score:
                hits.append((score, r))
        return [r for s,r in sorted(hits,key=lambda p:-p[0])[:2]]


class Feedback(Local):
    schema = """
      CREATE TABLE IF NOT EXISTS ratings(
        id INTEGER PRIMARY KEY, created TEXT NOT NULL, chat INTEGER, turn INTEGER,
        model TEXT, profile TEXT, question TEXT, context TEXT, original TEXT,
        correction TEXT, category TEXT, settings TEXT, training INTEGER NOT NULL DEFAULT 0 CHECK(training=0));
    """
    def record(self,turn,category,correction=''):
        if category not in FEEDBACK or turn['status']!='ok':
            raise ValueError('Catégorie ou échange non valide.')
        if not isinstance(correction,str) or len(correction)>4096 or '\x00' in correction:
            raise ValueError('Correction non valide.')
        if category==FEEDBACK[-1] and not correction.strip():
            raise ValueError('Écrire une meilleure réponse.')
        with self.session() as db:
            return db.execute("""INSERT INTO ratings(created,chat,turn,model,profile,question,context,
                original,correction,category,settings) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                (stamp(),turn['chat'],turn['id'],turn['settings']['model'],
                 turn.get('extra',{}).get('profile','tyson'),turn['message'],turn['prompt'],
                 turn['answer'],correction,category,json.dumps(turn['settings']))).lastrowid
