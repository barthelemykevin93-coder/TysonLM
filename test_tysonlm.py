"""Tests de structure et de lecture/écriture. Aucune mise à jour des poids."""
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from configuration import Config, ROOT, resources
from donnees import Corpus, Tokenizer, normalize, windows
from experience import Experiment, atomic_write, load_model
from mesures import evaluate, objective, sample
from tysonlm import TysonLM


def setUpModule():
    torch.set_num_threads(2)
    torch.manual_seed(42)


class Donnees(unittest.TestCase):
    def test_francais(self):
        text = "<utilisateur> « Éloïse, où est l’œuvre d'Anaïs ? »\n— À Noël…"
        tok = Tokenizer.from_train("La ")
        self.assertEqual(tok.decode(tok.encode(text)), text)
        self.assertEqual(normalize("\ufeffe\u0301\r\n  ici"), "é\n  ici")
        self.assertRaises(ValueError, tok.encode, "漢")

    def test_aucun_apprentissage_sur_validation(self):
        with TemporaryDirectory() as d:
            a, b = Path(d)/"a", Path(d)/"b"
            a.write_text("Bonjour le monde.", encoding="utf-8")
            b.write_text("Bonjour le monde.", encoding="utf-8")
            self.assertRaises(ValueError, Corpus.open, a, b, 4)
            b.write_text("Autre texte 漢", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hors vocabulaire"):
                Corpus.open(a, b, 4)
            b.write_text("Non", encoding="utf-8")
            self.assertRaises(ValueError, Corpus.open, a, b, 4)

    def test_fenetres(self):
        x, y = windows(torch.arange(8), 3)
        self.assertEqual(x.shape, (5, 3))
        self.assertTrue(torch.equal(y, x + 1))
        self.assertEqual(y[-1, -1].item(), 7)
        self.assertEqual(windows(torch.arange(4), 3)[0].shape, (1, 3))
        self.assertRaises(ValueError, windows, torch.arange(3), 3)

    def test_profil(self):
        cfg = Config.read()
        for bad in (dict(dim=63), dict(batch=0), dict(lr=float("nan")), dict(min_free_mib=512)):
            self.assertRaises(ValueError, replace, cfg, **bad)
        with patch("configuration.psutil.virtual_memory") as mock:
            mock.return_value.available = 128 * 2**20
            self.assertRaises(MemoryError, resources, cfg.min_free_mib)


class Reseau(unittest.TestCase):
    def setUp(self):
        self.model = TysonLM(7, context=8, dim=16, heads=2, layers=2)
        self.x = torch.randint(0, 7, (2, 8))

    def test_formes_et_embeddings(self):
        self.assertEqual(self.model.token(self.x).shape, (2, 8, 16))
        self.assertEqual(self.model.position(torch.arange(8)).shape, (8, 16))
        self.assertEqual(self.model(self.x).shape, (2, 8, 7))
        self.assertRaises(ValueError, self.model, self.x[:, :0])
        self.assertRaises(ValueError, self.model, torch.ones((1, 9), dtype=torch.long))
        self.assertRaises(TypeError, self.model, self.x.float())

    def test_causalite_en_train_et_inference(self):
        altered = self.x.clone()
        altered[:, 4:] = (self.x[:, 4:] + 1) % 7
        for training in (True, False):
            with self.subTest(training=training), torch.inference_mode(not training):
                self.model.train(training)
                a, b = self.model(self.x), self.model(altered)
                torch.testing.assert_close(a[:, :4], b[:, :4], rtol=0, atol=0)
                self.assertFalse(torch.equal(a[:, 4:], b[:, 4:]))
                torch.testing.assert_close(a[:, :4], self.model(self.x[:, :4]), atol=1e-5, rtol=1e-5)

    def test_perte_et_gradients_sans_optimisation(self):
        y = torch.randint(0, 7, (2, 8))
        actual = objective(self.model, self.x, y)
        expected = -F.log_softmax(self.model(self.x), -1).gather(-1, y[..., None]).mean()
        torch.testing.assert_close(actual, expected)
        actual.backward()
        for name, p in self.model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        for embedding in (self.model.token, self.model.position):
            self.assertGreater(embedding.weight.grad.norm().item(), 0)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), .1, error_if_nonfinite=True)
        norm = torch.cat([p.grad.flatten() for p in self.model.parameters()]).norm()
        self.assertLessEqual(norm.item(), .10001)

    def test_evaluation_sans_doublon(self):
        data = torch.arange(20) % 7
        with torch.no_grad():
            total = 0.
            for i in range(19):
                prefix = data[None, (i // 8) * 8:i+1]
                logits = self.model(prefix)[0, -1]
                total -= logits.log_softmax(0)[data[i+1]].item()
        self.assertAlmostEqual(evaluate(self.model, data, 2), total / 19, places=5)
        self.assertTrue(self.model.training)

    def test_generation(self):
        tok = Tokenizer(list("abcdefg"))
        rng = torch.get_rng_state()
        text = sample(self.model, tok, "abcdefgabc", 9)
        self.assertEqual(len(text), 19)
        self.assertTrue(text.startswith("abcdefgabc"))
        self.assertEqual(text, sample(self.model, tok, "abcdefgabc", 9))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertRaises(ValueError, sample, self.model, tok, "", 3)
        self.assertRaises(ValueError, sample, self.model, tok, "a", -1)
        self.assertRaises(ValueError, sample, self.model, tok, "a", 3, temperature=0)


class Sauvegarde(unittest.TestCase):
    def test_ancien_format(self):
        with TemporaryDirectory() as folder:
            p = Path(folder)/"v01.pt"
            m = TysonLM(3)
            torch.save(dict(weights=m.state_dict(), chars=list("abc"), context=128), p)
            loaded, tok, _ = load_model(p)
            prompt = tok.encode("abc")[None, :]
            torch.testing.assert_close(loaded(prompt), m(prompt))

    def test_reprise_etape_zero(self):
        cfg = Config.read()
        data = Corpus.open(ROOT/"donnees/apprentissage.txt", ROOT/"donnees/validation.txt", cfg.context)
        exp = Experiment(cfg, data)
        with TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            path = Path(folder)/"test.pt"
            opt = exp.optimizer()
            exp.batch()
            row = exp.report()
            exp.save(path, opt)
            self.assertTrue(path.with_suffix(".step-000.pt").exists())
            self.assertRaises(FileExistsError, exp.save, path, opt)
            expected_x, expected_y = exp.batch()
            expected_rng = torch.rand(3)
            loaded, tok, state = load_model(path)
            self.assertEqual(state["step"], 0)
            self.assertEqual(row["samples"][0], sample(loaded, tok, "La ", 60, cfg.seed))
            other = Experiment(cfg, data)
            other_opt = other.optimizer()
            other_opt.param_groups[0]["lr"] = .9
            other.restore(path, other_opt)
            self.assertEqual(other_opt.param_groups[0]["lr"], cfg.lr)
            self.assertEqual(other.history, exp.history)
            self.assertTrue(torch.equal(expected_rng, torch.rand(3)))
            x, y = other.batch()
            self.assertTrue(torch.equal(expected_x, x) and torch.equal(expected_y, y))
            self.assertTrue(torch.equal(exp.model(x), other.model(x)))
            other.meta["hashes"] = {}
            self.assertRaises(ValueError, other.restore, path, other_opt)

    def test_echec_ecriture(self):
        def broken(tmp):
            tmp.write_bytes(b"partial")
            raise OSError("test")

        with TemporaryDirectory() as folder:
            path = Path(folder)/"test.pt"
            path.write_bytes(b"original")
            self.assertRaises(OSError, atomic_write, path, broken)
            self.assertEqual(path.read_bytes(), b"original")
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_protection_des_sorties(self):
        cfg = Config.read()
        data = Corpus.open(ROOT/"donnees/apprentissage.txt", ROOT/"donnees/validation.txt", cfg.context)
        exp = Experiment(cfg, data)
        with TemporaryDirectory() as folder, patch.object(exp, "optimizer", side_effect=AssertionError):
            path = Path(folder)/"test.pt"
            self.assertRaises(ValueError, exp.train, path, 0)
            self.assertRaises(ValueError, exp.train, path, 101)
            self.assertRaises(ValueError, exp.train, path.with_suffix(".step-025.pt"), 30, True)
            path.write_bytes(b"protege")
            self.assertRaises(FileExistsError, exp.train, path, 1)
            self.assertEqual(path.read_bytes(), b"protege")

    def test_comparaison(self):
        from comparaison import comparer
        import json
        fichier = ROOT/"rapports/avant.json"
        self.assertEqual(comparer([fichier])[0]["etape"], 0)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"different.json"
            donnees = json.loads(fichier.read_text(encoding="utf-8"))
            donnees["hashes"]["validation"] = "autre"
            path.write_text(json.dumps(donnees), encoding="utf-8")
            self.assertRaises(ValueError, comparer, [fichier, path])


if __name__ == "__main__":
    unittest.main()
