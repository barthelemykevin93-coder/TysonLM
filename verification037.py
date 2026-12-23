"""Recette locale sur profil et bases temporaires. Aucun accès aux conversations du propriétaire."""
from pathlib import Path
import tempfile
import threading
import subprocess
from serveur033 import Server, ROOT
import psutil

if __name__=='__main__':
    if psutil.virtual_memory().available<1_900_000_000:
        raise MemoryError("Mémoire insuffisante pour ouvrir le navigateur de recette.")
    with Server(0) as app,tempfile.TemporaryDirectory(dir=ROOT,ignore_cleanup_errors=True) as d:
        app.init(Path(d)/'test.sqlite3',2)
        worker=threading.Thread(target=app.run)
        worker.start()
        try:
            subprocess.run(['node','verification037.cjs',app.origin],check=True,timeout=240)
        finally:
            app.closing=True
            worker.join()
