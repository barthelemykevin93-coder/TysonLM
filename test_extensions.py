from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from memoire import Memoire, Statut, TypeFiche
from studio import Studio
from vision import Image, Observation, suite


class Echo:
    def continuer(self, amorce):
        self.amorce = amorce
        return " Puis vint le jour."


class TestMemoire(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)/"test.sqlite3"

    def test_isolation_et_persistance(self):
        with Memoire(self.path) as m:
            a = m.proposer("A", "Luc", TypeFiche.PHYSIQUE, "Yeux verts")
            b = m.proposer("B", "Luc", TypeFiche.PHYSIQUE, "Yeux bleus")
            self.assertEqual(m.consulter("A"), [])
            self.assertRaises(KeyError, m.decider, "B", a, Statut.CANON)
            m.decider("A", a, Statut.CANON)
            m.decider("B", b, Statut.CANON)
        with Memoire(self.path) as m:
            self.assertEqual([f.texte for f in m.consulter("A")], ["Yeux verts"])
            self.assertEqual([f.texte for f in m.consulter("B")], ["Yeux bleus"])
            self.assertEqual(m.historique("a"), [])
            self.assertEqual(m.historique("' OR 1=1 --"), [])
            self.assertRaises(ValueError, m.consulter, "")

    def test_revisions(self):
        with Memoire(self.path) as m:
            a = m.proposer("A", "vol", TypeFiche.REGLE, "Interdit")
            m.decider("A", a, Statut.CANON)
            b = m.proposer("A", "vol", TypeFiche.REGLE, "Possible")
            self.assertEqual(m.consulter("A")[0].numero, a)
            m.decider("A", b, Statut.EXCLU)
            self.assertEqual(m.consulter("A")[0].numero, a)
            m.decider("A", b, Statut.CANON)
            self.assertEqual([f.numero for f in m.consulter("A")], [b])
            self.assertEqual(m.consulter("A", Statut.EXCLU)[0].numero, a)
            m.decider("A", b, Statut.EXCLU)
            self.assertEqual(m.consulter("A"), [])
            self.assertEqual(len(m.historique("A")), 6)

    def test_studio(self):
        with Memoire(self.path) as m:
            echo = Echo()
            studio = Studio(m, echo)
            n = m.proposer("A", "nuit", TypeFiche.EVENEMENT, "Minuit.", 3)
            self.assertRaises(ValueError, studio.proposer_scene, "A", "s", "La ", (n,))
            m.decider("A", n, Statut.CANON)
            self.assertRaises(ValueError, studio.proposer_scene, "B", "s", "La ", (n,))
            s = studio.proposer_scene("A", "s", "La nuit.", (n,), ordre=1)
            self.assertEqual(echo.amorce, "Minuit.\nLa nuit.")
            self.assertEqual(m.consulter("A", Statut.PROPOSITION)[0].numero, s)
            m.decider("A", s, Statut.CANON)
            self.assertEqual([f.numero for f in m.consulter("A")], [s, n])


class TestContratsVision(unittest.TestCase):
    def test_ordre_et_alignement_simules(self):
        class EncodeurFactice:
            def encoder(self, image):
                return (image.contenu[0],)

        class AlignementFactice:
            def decrire(self, vecteur, precedentes):
                return Observation(f"scène {vecteur[0]}", "", f"avant {len(precedentes)}")

        with TemporaryDirectory() as folder:
            fichiers = [Path(folder)/"b.bin", Path(folder)/"a.bin"]
            for i, path in enumerate(fichiers):
                path.write_bytes(bytes([i]))
            echo = Echo()
            suite(fichiers, EncodeurFactice(), AlignementFactice(), echo, "Alors")
            self.assertEqual(echo.amorce,
                             "[Image 1] scène 0 | avant 0\n[Image 2] scène 1 | avant 1\nAlors")
            self.assertRaises(ValueError, suite, [], EncodeurFactice(), AlignementFactice(), echo, "")
            fichiers[0].write_bytes(b"")
            self.assertRaises(ValueError, Image.lire, fichiers[0])
