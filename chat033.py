"""TysonLM 0.3.3 — inférence CPU exclusive et journal indépendant du canon."""
from contextlib import contextmanager
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import threading
import time

import psutil
import torch

from benchmark03 import distribution
from corpus031 import CHARS, project
from donnees import normalize
from modele import TysonLM
from tokens03 import Codec

ROOT = Path(__file__).resolve().parent
MODELS = {
    "D": (512,4,2969423,"86da2504138d133fb7c3d95ab4693864766eaa66b62c62c73103a1b455a1d25d"),
    "C34": (128,3,648207,"26a5206a069e0e49aaf9839942b96931648a834c6dd8df70c34b276d445c00a4"),
    "C": (128,3,648207,"2296b6fd09fd700324abc6e95b88e6f49d92af8445379e90b5b178d969541474"),
    "A+": (64,2,122639,"76de105e37ee96dde378640d5712708dd249d692ae9e35e8eebaa754b1cc8d55"),
}
from versions036 import SELECTION
from reveil.versions import RELEASE as ORIGINAL
RELEASE=dict(ORIGINAL)
published=ROOT/'runs/v038/selection.json'
if published.is_file():
    frozen=json.loads(published.read_bytes())
    RELEASE['D38']={k:frozen[k] for k in ('params','digest','features','role','classes')}
for _id, _config in SELECTION.items():
    MODELS[_id]=(512,4,2969423,_config['digest'])
for _id, _config in RELEASE.items():
    MODELS[_id]=(512,4,_config['params'],_config['digest'])
DEFAULTS = dict(model="C", temperature=.85, k=32, p=.95, length=48, seed=42, format="roles")
FORMATS = {"roles":("Moi : ","\nTysonLM : "), "dialogue":("— ","\n— "), "suite":("","")}
DB = ROOT/"chat_local"/"conversations.sqlite3"


def validate(opts):
    if not isinstance(opts,dict) or set(opts)!=set(DEFAULTS):
        raise ValueError("Paramètres incomplets.")
    if opts["model"] not in MODELS or opts["format"] not in FORMATS:
        raise ValueError("Modèle ou format inconnu.")
    for key,lo,hi in (("temperature",.1,2),("k",0,143),("p",.05,1),
                      ("length",1,256),("seed",0,2147483647)):
        n=opts[key]
        types=(int,float) if key in ("temperature","p") else (int,)
        if type(n) not in types or not lo<=n<=hi or not math.isfinite(n):
            raise ValueError(f"{key} doit être compris entre {lo} et {hi}.")
    return opts


def prompt_for(message, previous, opts):
    validate(opts)
    if not isinstance(message,str) or not message.strip() or len(message)>4096 or "\t" in message or "\x00" in message:
        raise ValueError("Message vide, invalide ou trop long (4 096 caractères maximum).")
    width=MODELS[opts["model"]][0]
    start,sep=FORMATS[opts["format"]]
    room=width-len(start)-len(sep)
    source=normalize(message)
    body=project(source)
    cut=len(body)>room
    if cut:
        # Conserver la fin sans couper le code d’un caractère rare.
        tail=""
        for letter in reversed(source):
            part=project(letter)
            if len(part)+len(tail)>room:
                break
            tail=part+tail
        body=tail
    prompt=start+body+sep
    included=0
    for turn in reversed(previous):
        if turn["status"]!="ok" or not turn["answer"]:
            continue
        chunk=start+project(normalize(turn["message"]))+sep+turn["answer"]+"\n"
        if len(chunk)+len(prompt)>width:
            break
        prompt=chunk+prompt
        included+=1
    return prompt,cut,included


def memory():
    available=psutil.virtual_memory().available
    rss=psutil.Process().memory_info().rss
    if available<1_100_000_000 or rss>700*2**20:
        raise MemoryError("Mémoire insuffisante. Génération suspendue, réessayer plus tard.")
    return round(rss/2**20,1)


class Engine:
    def __init__(self, threads=2):
        if type(threads)!=int or threads not in (1,2):
            raise ValueError("Choisir un ou deux fils CPU.")
        self.threads=threads
        torch.set_num_threads(threads)
        self.codec=Codec(dict(kind="char",pieces=CHARS))
        self.model=None
        self.name=None
        self.cancel=threading.Event()
        self.lock=threading.Lock()

    @contextmanager
    def exclusive(self):
        if not self.lock.acquire(False):
            raise RuntimeError("Une opération est déjà en cours.")
        try:
            self.cancel.clear()
            yield
        finally:
            self.lock.release()

    def load(self,name):
        if name not in MODELS:
            raise ValueError("Branche inconnue.")
        if self.name==name:
            return
        memory()
        path=ROOT/"runs/v034/best.pt" if name=="C34" else ROOT/"runs/v032"/name/"best.pt"
        if name=="D":
            path=ROOT/"runs/v035/best.pt"
        elif name in SELECTION:
            path=ROOT/"runs/v036"/(name+".pt")
        elif name in RELEASE:
            path=ROOT/("runs/v038" if name=="D38" else "runs/v037")/(name+".pt")
        width,layers,count,digest=MODELS[name]
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint absent : {path}")
        with path.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=digest:
                raise ValueError(f"Checkpoint {name} incompatible ou altéré (SHA-256).")
            f.seek(0)
            self.name=self.model=None
            gc.collect()
            state=torch.load(f,map_location="cpu",weights_only=True)
        meta=state["meta"]
        expected=dict(context=width,dim=width,layers=layers,heads=4,dropout=0.)
        version="0.3.4" if name=="C34" else "0.3.2"
        model_type=TysonLM
        if name=="D" or name in SELECTION:
            from modele035 import ARCH,TysonD
            expected,version,model_type=ARCH,("0.3.6" if name in SELECTION else "0.3.5"),TysonD
        if name in RELEASE:
            from modele035 import ARCH
            expected,version=ARCH,("0.3.8" if name=="D38" else "0.3.7")
        if (meta["version"]!=version or meta["branch"]!=name or meta["architecture"]!=expected
                or meta["chars"]!=self.codec.pieces or meta["params"]!=count):
            raise ValueError("Architecture ou vocabulaire incompatible.")
        if name in RELEASE:
            from reveil.parole import TysonParole
            if (meta["classes"]!=RELEASE[name]["classes"] or len(state["vocab"])!=RELEASE[name]["features"]
                    or meta["parent_sha"]!=MODELS[meta["parent"]][-1]):
                raise ValueError("Encodeur de question incompatible.")
            if name=="D38":
                from comprehension.modele import Understanding
                if meta!=frozen['meta'] or meta['parent']!='D37':
                    raise ValueError('Métadonnées D38 incompatibles.')
                model=Understanding(state["vocab"],meta["classes"],meta["intents"],meta['plan']=='segments')
            else:
                model=TysonParole(state["vocab"],meta["classes"])
        else:
            model=model_type(len(CHARS),**expected)
        model.load_state_dict(state["weights"],strict=True)
        if sum(p.numel() for p in model.parameters())!=count or not all(torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError("Poids incorrects.")
        self.model=model.eval().requires_grad_(False)
        self.name=name

    @torch.inference_mode()
    def infer(self,prompt,opts,emit,guide=False):
        validate(opts)
        if self.name!=opts["model"] or not 1<=len(prompt)<=self.model.context:
            raise ValueError("Modèle ou contexte incompatible.")
        ids=self.codec.encode(prompt).tolist()
        if self.name in RELEASE:
            from reveil.parole import prepare_decode,last_logits
            state=prepare_decode(self.model,prompt,opts["format"]=="roles")
        generated=""
        rng=torch.Generator().manual_seed(opts["seed"])
        for i in range(opts["length"]):
            if self.cancel.is_set():
                return "interrompu"
            if i%16==0:
                memory()
            if self.name in RELEASE:
                logits=last_logits(self.model,ids,state,i)
            else:
                logits=self.model(torch.tensor([ids[-self.model.context:]],dtype=torch.long))[0,-1]
            if guide:
                from reveil.contexte import lexical_bias
                logits=lexical_bias(logits,generated)
            probs=distribution(logits,opts["temperature"],opts["k"],opts["p"])
            index=torch.multinomial(probs,1,generator=rng).item()
            if index==self.codec.eos:
                return "fin"
            ids.append(index)
            token=self.codec.decode(torch.tensor([index]))
            generated+=token
            emit(token)
        return "limite"


def compare(engine,history,cid,turn_id,push,include_new=False):
    """Rejoue le même tour en lecture seule avec chaque modèle à tour de rôle."""
    with engine.exclusive():
        rows=history.turns(cid)
        pos=next((i for i,t in enumerate(rows) if t["id"]==turn_id),None)
        if pos is None:
            raise ValueError("Échange introuvable.")
        initial=engine.name
        turn=rows[pos]
        try:
            candidates=(*RELEASE,"D",*SELECTION,"C","C34","A+") if include_new else ("D","C","C34","A+")
            for name in candidates:
                if engine.cancel.is_set():
                    break
                opts=dict(turn["settings"],model=name)
                from reveil.contexte import build_prompt,DEFAULT_FEATURES
                extra=turn.get("extra",{})
                flags={k:extra[k] for k in DEFAULT_FEATURES if k in extra}
                anchor=extra.get('regenerated_from',turn_id)
                prev=[t for t in rows[:pos] if t["id"]<anchor]
                prompt,cut,n,meta=build_prompt(turn["message"],prev,opts,flags,history.notes,cid)
                engine.load(name)
                push(dict(model=name,context=len(prompt),cut=cut,included=n))
                reason=engine.infer(prompt,opts,lambda token:push(dict(token=token)),guide=meta["guide"])
                push(dict(reason=reason))
        finally:
            if initial:
                engine.load(initial)
        push(dict(done=True,stopped=engine.cancel.is_set()))


def now():
    return datetime.now(timezone.utc).isoformat()


class History:
    def __init__(self,path=DB):
        from reveil.memoire import TysonMemory,Feedback
        self.path=Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.notes=TysonMemory(self.path.with_suffix(".memoire.sqlite3"))
        self.ratings=Feedback(self.path.with_suffix(".retours.sqlite3"))
        with self.db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS chats(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,title TEXT NOT NULL,updated TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS turns(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,chat INTEGER REFERENCES chats ON DELETE CASCADE,
                    message TEXT NOT NULL,answer TEXT NOT NULL DEFAULT '',sent TEXT NOT NULL,
                    finished TEXT,settings TEXT NOT NULL,prompt TEXT NOT NULL,
                    cut INTEGER, included INTEGER,status TEXT NOT NULL,reason TEXT,seconds REAL);
                CREATE INDEX IF NOT EXISTS idx_turns_chat ON turns(chat,id);
                CREATE TABLE IF NOT EXISTS context037(
                    turn INTEGER PRIMARY KEY REFERENCES turns(id) ON DELETE CASCADE,
                    details TEXT NOT NULL);
            """)
            db.execute("UPDATE turns SET status='interrompu',reason='Session fermée' WHERE status='pending'")

    @contextmanager
    def db(self):
        conn=sqlite3.connect(self.path,timeout=4)
        conn.row_factory=sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def chats(self):
        with self.db() as d:
            return [dict(r) for r in d.execute("SELECT * FROM chats ORDER BY updated DESC")]

    def turns(self,cid):
        with self.db() as d:
            if not d.execute("SELECT 1 FROM chats WHERE id=?",(cid,)).fetchone():
                raise ValueError("Conversation introuvable.")
            result=[]
            for row in d.execute("""SELECT turns.*,details FROM turns LEFT JOIN context037
                                ON turns.id=context037.turn WHERE chat=? ORDER BY id""",(cid,)):
                turn=dict(row)
                turn["settings"]=json.loads(turn["settings"])
                extra=turn.pop("details")
                if extra:
                    turn["extra"]=json.loads(extra)
                result.append(turn)
            return result

    def create(self,title="Nouvelle conversation"):
        with self.db() as d:
            return d.execute("INSERT INTO chats(title,updated) VALUES(?,?)",(title,now())).lastrowid

    def rename(self,cid,title):
        if not isinstance(title,str) or not 1<=len(title.strip())<=100:
            raise ValueError("Titre de 1 à 100 caractères requis.")
        with self.db() as d:
            if not d.execute("UPDATE chats SET title=? WHERE id=?",(title.strip(),cid)).rowcount:
                raise ValueError("Conversation introuvable.")

    def delete(self,cid,confirm):
        if confirm is not True:
            raise ValueError("Confirmation nécessaire.")
        with self.db() as d:
            d.execute("DELETE FROM chats WHERE id=?",(cid,))
            self.notes.remove_chat(cid)

    def begin(self,cid,message,opts,settings=None,regenerate=None):
        from reveil.contexte import build_prompt
        previous=self.turns(cid) if cid is not None else []
        if regenerate is not None:
            source=next((t for t in previous if t['id']==regenerate),None)
            if not source or source['message']!=message:
                raise ValueError("Échange à régénérer introuvable.")
            regenerate=source.get('extra',{}).get('regenerated_from',regenerate)
            previous=[t for t in previous if t['id']<regenerate]
        prompt,cut,included,extra=build_prompt(message,previous,opts,settings,self.notes,cid)
        if regenerate is not None:
            extra["regenerated_from"]=regenerate
        stamp=now()
        with self.db() as d:
            if cid is None:
                title=" ".join(message.split())[:55]
                cid=d.execute("INSERT INTO chats(title,updated) VALUES(?,?)",(title,stamp)).lastrowid
            d.execute("UPDATE chats SET updated=? WHERE id=?",(stamp,cid))
            key=d.execute("""INSERT INTO turns(chat,message,sent,settings,prompt,cut,included,status)
                             VALUES(?,?,?,?,?,?,?,'pending')""",
                          (cid,message,stamp,json.dumps(opts),prompt,cut,included)).lastrowid
            d.execute("INSERT INTO context037 VALUES(?,?)",(key,json.dumps(extra,ensure_ascii=False)))
        return cid,key,prompt,cut,included

    def finish(self,key,answer,status,reason,seconds):
        with self.db() as d:
            d.execute("UPDATE turns SET answer=?,finished=?,status=?,reason=?,seconds=? WHERE id=?",
                      (answer,now(),status,reason,seconds,key))


def respond(engine,history,cid,message,opts,push,settings=None,regenerate=None):
    with engine.exclusive():
        validate(opts)
        engine.load(opts["model"])
        cid,key,prompt,cut,included=history.begin(cid,message,opts,settings,regenerate)
        start=time.perf_counter()
        output=[]
        def emit(token):
            output.append(token)
            push(dict(token=token))
        try:
            push(dict(chat=cid,context=len(prompt),cut=cut,included=included))
            reason=engine.infer(prompt,opts,emit,guide=(settings or {}).get('guide',False))
            status="interrompu" if reason=="interrompu" else "ok"
        except Exception as exc:
            history.finish(key,"".join(output),"erreur",str(exc),time.perf_counter()-start)
            raise
        history.finish(key,"".join(output),status,reason,time.perf_counter()-start)
        push(dict(done=True,status=status))
