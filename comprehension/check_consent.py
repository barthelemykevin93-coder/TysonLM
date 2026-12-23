"""Chaque cas crée des données fictives dans une base locale jetable."""
from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest

from .consent import Consent, ROOT, supervised
from reveil.memoire import Feedback


class VerificationAccords(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(tmp.cleanup)
        self.reg = Consent(Path(tmp.name))
        self.returns = Feedback(self.reg.source)
        self.turn = dict(status="ok", chat=2, id=8, message="Un exemple ?",
                         prompt="Moi : Salut\nTysonLM : Bonjour !\nMoi : Un exemple ?\nTysonLM : ",
                         answer="Oops.", extra={"profile":"tyson"}, settings={"model":"D37"})
        self.rid = self.returns.record(self.turn, "Incorrecte", "Un chat dort.")
        self.record = self.reg.review(self.rid)
        self.digest = self.record["empreinte"]

    def test_explicit_and_scoped(self):
        self.assertNotIn("question", self.reg.listing()[0])
        self.assertEqual(self.record["exemple"]["h"], [["Salut", "Bonjour !"]])
        self.assertFalse(self.reg.path.exists())
        self.assertRaises(ValueError, self.reg.toggle, True)
        self.assertRaises(ValueError, self.reg.approve, self.rid, self.digest)
        self.assertRaises(ValueError, self.reg.approve, self.rid, "wrong", True)
        self.reg.approve(self.rid, self.digest, True)
        self.assertEqual(self.reg.eligible(), [])
        self.reg.toggle(True, True)
        other = self.returns.record(self.turn, "Incorrecte", "Je te montre.")
        self.assertEqual([x["a"] for x in self.reg.eligible()], ["Un chat dort."])
        self.assertNotEqual(other, self.rid)
        self.reg.toggle(False)
        self.assertEqual(self.reg.eligible(), [])
        self.reg.revoke(self.rid)
        self.reg.toggle(True, True)
        self.assertEqual(self.reg.eligible(), [])
        self.assertEqual(self.reg.read(self.rid)["training"], 0)

    def test_refusal_after_change(self):
        self.reg.approve(self.rid, self.digest, True)
        self.reg.toggle(True, True)
        with closing(sqlite3.connect(self.reg.source)) as db:
            db.execute("UPDATE ratings SET correction='Changement.'")
            db.commit()
        self.assertEqual(self.reg.eligible(), [])
        self.assertRaises(ValueError, self.reg.approve, self.rid, self.digest, True)
        self.assertRaises(ValueError, self.reg.erase, self.rid, self.digest, True)

    def test_reject_ambiguous_format(self):
        for changed in [dict(profile="yasuke"), dict(question="Question tronquée"),
                        dict(correction="TysonLM : inventé"), dict(correction=""),
                        dict(correction="K"*129), dict(correction="Oui\nNon"),
                        dict(context="[Ville : Calais]\n" + self.turn["prompt"])]:
            with self.subTest(changed=changed):
                self.assertRaises(ValueError, supervised, self.record["retour"] | changed)

    def test_exclusion_and_target_ceiling(self):
        self.reg.approve(self.rid, self.digest, True)
        self.reg.toggle(True, True)
        generic = [dict(split="train", q="Autre question", a="B"*100)]*10
        reserve = [dict(q="autre")]
        self.assertRaises(ValueError, self.reg.additions, generic, [])
        self.assertEqual(self.reg.additions(generic[:2], reserve), [])
        self.assertEqual(self.reg.additions(generic, [dict(q="UN EXEMPLE")]), [])
        self.assertEqual(len(self.reg.additions(generic, reserve)), 1)
        self.assertEqual(self.reg.additions(generic + [dict(split="train", q="un exemple", a="Test")], reserve), [])

    def test_revoke_and_delete(self):
        self.reg.approve(self.rid, self.digest, True)
        self.reg.toggle(True, True)
        other = self.returns.record(self.turn, "Incorrecte", "Une tortue avance.")
        self.assertRaises(ValueError, self.reg.purge)
        self.reg.purge(True)
        self.assertEqual(self.reg.status(), {"actif": False, "accords": []})
        self.assertEqual(len(self.reg.listing()), 2)
        self.reg.approve(self.rid, self.digest, True)
        self.assertRaises(ValueError, self.reg.erase, self.rid, self.digest)
        self.reg.erase(self.rid, self.digest, True)
        self.assertEqual([r["id"] for r in self.reg.listing()], [other])
        self.assertEqual(self.reg.status()["accords"], [])


if __name__ == "__main__":
    unittest.main()
