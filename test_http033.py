"""Contrôle du trajet complet sur la boucle locale, sans navigateur."""
import http.client
import json
from pathlib import Path
import tempfile
import threading
import unittest

from serveur033 import Server
from chat033 import DEFAULTS


class LocalChat(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.server = app = Server(0)
        self.addCleanup(app.server_close)
        app.init(Path(temp.name)/"test.db", 2)
        worker = threading.Thread(target=app.run)
        worker.start()
        self.addCleanup(worker.join)
        self.addCleanup(setattr, app, "closing", True)

    def call(self, operation=None, headers=None, status=200, **values):
        app = self.server
        h = {"X-Tyson":app.key, "Content-Type":"application/json", "Origin":app.origin}
        h.update(headers or {})
        conn = http.client.HTTPConnection(*app.server_address, timeout=10)
        try:
            if operation:
                conn.request("POST", "/api", json.dumps(dict(action=operation, **values)), h)
            else:
                conn.request("GET", "/", headers=h)
            result = conn.getresponse()
            self.assertEqual(result.status, status)
            data = result.read().decode()
            if operation and status==200:
                return [json.loads(line) for line in data.splitlines()]
            return data
        finally:
            conn.close()

    def test_isolation(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")
        self.assertIn(self.server.key, self.call())
        self.call(headers={"Host":"autre.invalid"}, status=403)
        self.call("list", headers={"Origin":"http://autre.invalid"}, status=403)
        self.call("list", headers={"X-Tyson":"fausse-cle"}, status=403)
        self.assertIn("error", self.call("load", model="absent")[0])

    def test_flux_et_reprise(self):
        events = self.call("send", message="Bonjour TysonLM", options=dict(DEFAULTS,length=48))
        chat = events[0]["chat"]
        self.assertEqual(events[-1], {"done":True,"status":"ok"})
        raw = "".join(e["token"] for e in events[1:-1])
        self.assertTrue(raw)
        self.assertEqual(self.call("read", chat=chat)[0]["turns"][0]["answer"], raw)
        self.call("load", model="A+")
        self.assertEqual(self.call("list")[0]["model"], "A+")
        self.call("rename",chat=chat,title="Test du flux")
        self.assertEqual(self.call("list")[0]["chats"][0]["title"],"Test du flux")
        self.assertIn("error", self.call("delete",chat=chat)[0])
        self.call("delete",chat=chat,confirm=True)
        self.assertEqual(self.call("list")[0]["chats"],[])
        self.assertTrue(self.call("quit")[0]["ok"])
