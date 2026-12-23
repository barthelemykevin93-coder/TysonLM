"""Tests Edge avec SQLite et profil isolés. Aucun accès à l’historique personnel."""
from pathlib import Path
import tempfile
import threading
import subprocess
import time
from serveur033 import Server, ROOT

if __name__=="__main__":
    with Server(0) as app,tempfile.TemporaryDirectory(dir=ROOT,ignore_cleanup_errors=True) as d:
        app.init(Path(d)/"test.sqlite3",2)
        worker=threading.Thread(target=app.run)
        worker.start()
        try:
            subprocess.run(["node","verification033.cjs",app.origin],
                           check=True,timeout=80)
        finally:
            app.closing=True
            worker.join()
            time.sleep(1)
