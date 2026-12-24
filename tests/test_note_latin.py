# SPDX-License-Identifier: AGPL-3.0-only
"""Local-only notebook and single-word workflows with disposable profiles."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from pathlib import Path
import random
import string
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image,ImageDraw,ImageFont
from PySide6.QtWidgets import QPushButton
from handwriting.assistant import ink_ai
from handwriting.render import ink_modes
from handwriting.render import ink_preload
from handwriting.render import ink_release
from handwriting.training import ink_training as training
from handwriting.training import latin_model
from handwriting.capture import note_local
from handwriting import profiles
from handwriting.ui import studio
from handwriting.training.latin_few import Alphabet,ALPHABET


@unittest.skipUnless((note_local.WORK/'recognizer.onnx').is_file(), '需要本机 OCR 模型')
class LocalLetters(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=studio.QApplication.instance() or studio.QApplication([])

    def setUp(self):
        self.root=Path(self.enterContext(TemporaryDirectory()))
        registry=profiles.Registry(self.root)
        self.enterContext(patch.object(profiles,'registry',registry))
        self.enterContext(patch.object(ink_ai,'SETTINGS',self.root/'ai.json'))
        self.enterContext(patch.object(ink_ai.Config,'load',return_value=ink_ai.Config(assist=False)))
        self.enterContext(patch.object(studio.TabletPanel,'bind',lambda *a:None))
        self.enterContext(patch.object(ink_preload,'selection'))
        self.enterContext(patch.object(training,'ask',side_effect=AssertionError('cloud request')))
        self.addCleanup(profiles.activate,profiles.current)
        self.addCleanup(ink_preload.switch_variant,ink_release.VARIANT)
        self.profile=registry.create('本机验证')
        profiles.activate(self.profile)
        ink_modes.restore()

    def test_local_page(self):
        image=Image.new('RGB',(1150,431),'#fffffc')
        d=ImageDraw.Draw(image)
        for n,line in enumerate(('今天学习 ABC 2026','Hello World 358')):
            d.text((66,62+170*n),line,font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',84),fill='#1a2540')
            d.line((30,185+170*n,1115,185+170*n),fill='#afc9dd',width=2)
        path=self.root/'photo.jpg'
        image.save(path,quality=89)
        batch=training.analyse(path,ink_ai.Config(assist=False),lambda s:None,lambda:None)
        self.assertEqual(''.join(g.label for g in batch.notes),'今天学习ABC2026HelloWorld358')
        parent=studio.QWidget()
        self.addCleanup(parent.close)
        parent.resize(1280,850)
        dialog=studio.ReviewDialog(parent,batch,path.name)
        self.addCleanup(dialog.reject)
        english={i for i,g in enumerate(batch.notes) if g.label.isascii()}
        self.assertFalse(dialog.selected()&english)
        dialog.filter.setCurrentText('只看英数')
        self.assertEqual({i for i,w in enumerate(dialog.tiles) if not w.isHidden()},english)
        chosen={i for i in english if batch.notes[i].label in 'ABC2026'}
        dialog.mark(chosen)
        saved=training.save_review(batch,path.name,dialog.selected())
        restored=training.load_review(saved)
        self.assertEqual(set(range(len(batch.notes)))-restored.suspect,chosen)
        with patch('handwriting.render.writing.learn',side_effect=ValueError('write failed')):
            with self.assertRaisesRegex(ValueError,'write failed'):
                training.approve(restored,chosen|{0})
        self.assertEqual(training.inventory()['latin_samples'],0)
        training.approve(restored,chosen)
        self.assertEqual(training.inventory()['latin_samples'],7)
        self.assertEqual(training.inventory()['counts'][-1],6)
        self.assertFalse((self.profile.notes/'index.json').exists())
        result=training.train(ink_ai.Config(assist=False),'英数',lambda s:None,lambda:None)
        self.assertIn('推断 49 种',result)
        self.assertFalse((self.profile.models/'latin.pt').exists())
        self.assertEqual(training.inventory()['latin_samples'],7)

    def test_word_to_preview(self):
        path=self.root/'word.png'
        image=Image.new('RGB',(347,132),'white')
        ImageDraw.Draw(image).text((30,4),'Hello',font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',119),fill='#232536')
        image.save(path)
        w=studio.Studio()
        self.addCleanup(w.close)
        w.setAttribute(studio.Qt.WA_DontShowOnScreen)
        w.launch=lambda title,job,done,onerror=None:done(job(lambda msg:None,lambda:None))
        def interact(dialog):
            if isinstance(dialog,studio.ReviewDialog):
                self.assertTrue(dialog.batch.word)
                self.assertEqual(''.join(g.label for g in dialog.batch.notes),'Hello')
                self.assertFalse(dialog.selected())
                dialog.select_letters()
                self.assertEqual(len(dialog.selected()),5)
                dialog.finish_review()
            else:
                crop=dialog.windowTitle()=='AI 单词拆字'
                if not crop:
                    field=dialog.findChild(studio.QLineEdit)
                    self.assertEqual(field.text(),'Hello')
                target='识别整词' if crop else '按此拆字'
                next(b for b in dialog.findChildren(QPushButton) if b.text()==target).click()
            return dialog.result()
        with patch.object(studio.QFileDialog,'getOpenFileName',return_value=(str(path),'')),patch.object(studio.QDialog,'exec',interact):
            w.pick_word()
        samples=latin_model.partial_samples(random.Random(1))
        self.assertEqual(set(samples),set('Hello'))
        with latin_model.preview_samples() as used:
            tiles=latin_model.note_tiles(ALPHABET,random.Random(1))
            self.assertEqual(used['seen'],set('Hello'))
            self.assertEqual(used['inferred'],set(ALPHABET)-set('Hello'))
            self.assertTrue(all(x.shape==(96,96) and x.max()>64 for x in tiles))
            for c,a in samples.items():np.testing.assert_equal(tiles[ALPHABET.index(c)],a)
        other=Alphabet({'H':samples['H']},1)
        self.assertFalse(np.array_equal(other.tile('Z'),Alphabet({'e':samples['e']},1).tile('Z')))
        w.test_text.setPlainText(string.ascii_uppercase+'\n'+string.ascii_lowercase)
        w.preview()
        self.assertTrue(w.preview_pages)
        self.assertIn('风格推断 48 种',w.gallery_hint.text())
        self.assertEqual(training.inventory()['latin_samples'],5)
        self.assertFalse((self.profile.models/'latin.pt').exists())
        gray=np.array(image.convert('L'))
        self.assertEqual(''.join(g.label for g in note_local.word_batch(gray,[],'HeLLo').notes),'HeLLo')
        for invalid in ('','one word','Hi!','图','a'*41):
            with self.assertRaises(ValueError):note_local.word_batch(gray,[],invalid)
        with self.assertRaises(ValueError):note_local.word_batch(np.full_like(gray,255),[],'Hello')

if __name__=='__main__':unittest.main()
