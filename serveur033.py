"""Application de chat sans dépendance Web ni accès à Internet."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import argparse
import http.client
import json
import os
from pathlib import Path
import secrets
import sys
import time

ROOT=Path(__file__).resolve().parent
# La session 0.3.7 peut rester ouverte pendant la mise à niveau.
PORT=17838
REPORT=ROOT/"rapports"/"V038.html"
ASSETS={"/":("index.html","text/html"),"/app.js":("app.js","text/javascript"),
        "/outils.js":("outils.js","text/javascript"),"/reveil.css":("reveil.css","text/css"),
        "/theme.css":("theme.css","text/css")}


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def headers_for(self,mime,code=200,nonce=None):
        self.send_response(code)
        self.send_header("Content-Type",mime+"; charset=utf-8")
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Referrer-Policy","no-referrer")
        src="'nonce-"+nonce+"'" if nonce else "'self'"
        self.send_header("Content-Security-Policy",
                         f"default-src 'none'; script-src {src}; style-src {src}; connect-src 'self'; "
                         "img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.end_headers()

    def push(self,row):
        self.wfile.write((json.dumps(row,ensure_ascii=False)+"\n").encode())
        self.wfile.flush()

    def do_GET(self):
        if self.headers.get("Host")!=self.server.host:
            return self.send_error(403)
        if self.path=="/health":
            self.headers_for("text/plain")
            self.wfile.write(b"TysonLM 0.3.8")
            return
        if self.path=="/bilan" and REPORT.is_file():
            nonce=secrets.token_urlsafe(24)
            self.headers_for("text/html",nonce=nonce)
            self.wfile.write(REPORT.read_bytes().replace(b"__NONCE__",nonce.encode()))
            return
        if self.path not in ASSETS:
            return self.send_error(404)
        name,mime=ASSETS[self.path]
        data=(ROOT/"interface033"/name).read_bytes()
        self.headers_for(mime)
        self.wfile.write(data.replace(b"__SESSION__",self.server.key.encode()))

    def do_POST(self):
        app=self.server
        if (self.path!="/api" or self.headers.get("Host")!=app.host
            or self.headers.get("Origin")!=app.origin or self.headers.get("X-Tyson")!=app.key
            or self.headers.get_content_type()!="application/json"):
            return self.send_error(403)
        app.last=time.monotonic()
        self.headers_for("application/x-ndjson")
        try:
            from chat033 import respond,DEFAULTS
            size=int(self.headers.get("Content-Length",0))
            if not 1<=size<=65536:
                raise ValueError("Requête trop grande ou vide.")
            req=json.loads(self.rfile.read(size))
            op=req["action"]
            cid=req.get("chat")
            h,e=app.history,app.engine
            if op=="rebirth_tool":
                from rebirth.tools_bridge import run_tool
                with e.exclusive():
                    return self.push({"answer":run_tool(req["tool"],req["query"])})
            if op=="rebirth_trainer":
                from rebirth.tools_bridge import trainer
                with e.exclusive():
                    trainer()
                    return self.push({"started":True})
            if op=="compare":
                from chat033 import compare
                return compare(e,h,cid,req["turn"],self.push,include_new=True)
            if op=="send" and req["options"]["model"]=="TITAN":
                from rebirth.titan_adapter import respond_titan
                return respond_titan(e,h,cid,req["message"],req["options"],self.push,req.get("context"),req.get("regenerate"))
            if op=="send":
                return respond(e,h,cid,req["message"],req["options"],self.push,req.get("context"),req.get("regenerate"))
            if op in ("document","memory","feedback"):
                from reveil.services import docs,notes,feedback
                with e.exclusive():
                    profile=req.get("profile","tyson")
                    if op=="document":
                        return self.push(docs(h,cid,profile,req))
                    if op=="memory":
                        return self.push(notes(h,cid,profile,req["operation"],req.get("arg",""),req.get("confirm")))
                    return self.push(feedback(h,cid,req))
            if op=="stop":
                e.cancel.set()
            elif op=="load":
                with e.exclusive():
                    from chat033 import MODELS
                    if req["model"] not in MODELS and req["model"]!="TITAN":
                        raise ValueError("Modele inconnu.")
            elif op=="list":
                from versions036 import SELECTION
                from chat033 import RELEASE
                from reveil.memoire import profiles,FEEDBACK
                return self.push(dict(chats=h.chats(),defaults=DEFAULTS,model=e.name,
                                      release=RELEASE,profiles=profiles(),ratings=FEEDBACK,report=REPORT.is_file(),
                                      versions={k:v["roles"][0] for k,v in SELECTION.items()}))
            elif op=="read":
                return self.push(dict(turns=h.turns(cid)))
            elif op=="rename":
                h.rename(cid,req["title"])
            elif op=="delete":
                with e.exclusive():
                    h.delete(cid,req.get("confirm"))
            elif op=="quit":
                with e.exclusive():
                    app.closing=True
            elif op!="ping":
                raise ValueError("Commande inconnue.")
            self.push(dict(ok=True))
        except (BrokenPipeError,ConnectionResetError):
            return
        except Exception as exc:
            self.push(dict(error=str(exc) or "Échec de la requête."))


class Server(ThreadingHTTPServer):
    allow_reuse_address=False
    def __init__(self,port=PORT):
        super().__init__(("127.0.0.1",port),Handler)
        self.key=secrets.token_hex(24)
        self.host="127.0.0.1:"+str(self.server_port)
        self.origin="http://"+self.host
        self.timeout=.5
        self.last=time.monotonic()
        self.closing=False

    def init(self,db,threads):
        from chat033 import Engine,History
        self.engine=Engine(threads)
        # Rebirth: load only when needed.
        self.history=History(db)
        self.last=time.monotonic()

    def run(self):
        while not self.closing and (self.engine.lock.locked() or time.monotonic()-self.last<180):
            self.handle_request()


def open_page(url):
    if sys.platform=="win32":
        os.startfile(url)
    else:
        import webbrowser
        webbrowser.open(url)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads",type=int,choices=(1,2),default=2)
    parser.add_argument("--no-browser",action="store_true")
    args=parser.parse_args()
    try:
        app=Server()
    except OSError:
        conn=http.client.HTTPConnection("127.0.0.1",PORT,timeout=20)
        try:
            conn.request("GET","/health")
            if conn.getresponse().read(40)==b"TysonLM 0.3.8" and not args.no_browser:
                open_page(f"http://127.0.0.1:{PORT}/")
                return
        finally:
            conn.close()
        raise RuntimeError(f"Port {PORT} déjà utilisé.")
    with app:
        import psutil
        if psutil.virtual_memory().available<1_450_000_000:
            raise MemoryError("Mémoire insuffisante pour ouvrir TysonLM. Réessayez plus tard.")
        from chat033 import DB
        app.init(DB,args.threads)
        if not args.no_browser:
            open_page(app.origin+"/")
        if sys.stdout:
            print(app.origin,flush=True)
        app.run()


if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        msg=f"TysonLM ne peut pas démarrer.\n\n{exc}\n\nConsultez le guide Windows du projet."
        if sys.stderr:
            sys.exit(msg)
        import ctypes
        ctypes.windll.user32.MessageBoxW(0,msg,"TysonLM",16)
        sys.exit(1)
