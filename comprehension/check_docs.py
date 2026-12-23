"""Vérifications isolées. Bases de mémoire fictives, aucune lecture des conversations."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from reveil.memoire import TysonMemory
from .documents import lexical_context, relevant


class TestsDocuments(unittest.TestCase):
    def test_sens(self):
        for question,word in [
            ('Que signifie avocat en cuisine ?', 'Fruit'),
            ('Définis le mot avocat au tribunal', 'droit'),
            ('Définition de souris en informatique', 'Dispositif'),
            ('Que veut dire souris dans une cage ?', 'rongeur'),
            ('Conjugue être au présent avec nous', 'sommes'),
            ('Infinitif de faisons','faire'),
            ('Donne un antonyme de grand','petit'),
            ('Pluriel du mot journal','journaux')
        ]:
            with self.subTest(question=question):
                d=lexical_context(question)
                self.assertIn(word,d['text'])
                self.assertLessEqual(len(d['text']),160)
        with patch('comprehension.documents.search',side_effect=AssertionError):
            self.assertIsNone(lexical_context("Tu te souviens de mon prénom ?"))

    def test_notes(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as root:
            mem=TysonMemory(Path(root)/'test.sqlite3')
            def values(question):
                return [r['value'] for r in relevant(mem,1,'tyson',question)]
            mem.write(1,'tyson','Prénom','Lino')
            mem.write(1,'tyson','Prénom ami','Naris')
            mem.write(1,'tyson','Études','dessin')
            mem.write(1,'yasuke','Prénom','Elia')
            self.assertEqual(values('Quelles études je fais ?'),['dessin'])
            self.assertEqual(values('Mon prénom ?'),['Lino'])
            self.assertEqual(values("Comment s'appelle mon ami ?"),['Naris'])
            self.assertEqual(values('Et ton prénom ?'),[])
            mem.write(1,'tyson','Prénom','Zélis',correct=True)
            self.assertEqual(values('Quel est mon nom ?'),['Zélis'])
            mem.toggle(1,'tyson',False)
            self.assertEqual(values('Mon prénom ?'),[])
            mem.toggle(1,'tyson',True)
            mem.forget(1,'tyson','Prénom')
            self.assertEqual(values('Mon prénom ?'),[])
