# SPDX-License-Identifier: AGPL-3.0-only
"""Offline regression tests for optional iterative note recognition."""
import base64
import io
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PIL import Image, ImageDraw, ImageFont
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QLineEdit, QWidget

from handwriting.assistant import ink_ai
from handwriting.assistant.ink_access import Access, AccessDenied
from handwriting.training import ink_training
from handwriting.capture import note_extract as ne
from handwriting.capture import note_fine as fine
from handwriting.capture import note_vision as nv
from handwriting import profiles
from handwriting.ui import studio


def sample():
    im = Image.new('L', (720, 300), 'white')
    draw = ImageDraw.Draw(im)
    font = ImageFont.truetype('msyh.ttc', 82)
    for i, text in enumerate(('山水日月', '风雨春秋')):
        for j, c in enumerate(text):
            draw.text((140+j*105, 80+145*i), c, font=font, anchor='mm', fill=8)
    return im


FIRST = dict(text='山□日月', box=[137, 120, 689, 410], confidence=95)
SECOND = dict(text='风雨春秋', box=[137, 604, 689, 891], confidence=95, writer=1)
LAYOUT = dict(regions=[dict(box=[0, 0, 1000, 1000], writer=1)])


def blind(text):
    letters = list(text)
    random.Random(155).shuffle(letters)
    return dict(rows=[''.join(letters).ljust(10, '□')])


class Notes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        registry = profiles.Registry(self.root)
        self.enterContext(patch.object(profiles, 'registry', registry))
        self.addCleanup(profiles.activate, profiles.current)
        profiles.activate(registry.create('离线测试'))
        self.enterContext(patch.object(ink_ai, 'SETTINGS', self.root/'private'/'settings.json'))
        self.enterContext(patch.object(ink_ai.request, 'build_opener', side_effect=AssertionError('network')))
        self.path = self.root/'example.png'
        sample().save(self.path)
        self.scope = Access(prompt=lambda path, op: path == self.path and op == '分析训练图片')
        self.log, self.calls = [], []

    def analyse(self, answers, detailed=True):
        def answer(cfg, messages, limit):
            prompt = messages[0]['content']
            data = messages[1]['content']
            image = Image.open(io.BytesIO(base64.b64decode(data[1]['image_url']['url'].split(',')[1])))
            self.calls.append((prompt, data[0]['text'], image))
            response = answers[prompt]
            if isinstance(response, list):
                response = response.pop(0)
            if isinstance(response, Exception):
                raise response
            return json.dumps(response) if not isinstance(response, str) else response

        with patch.object(ink_training, 'ask', side_effect=answer):
            return ink_training.analyse(self.path, ink_ai.Config(assist=True), self.log.append,
                                        lambda: None, access=self.scope, fine=detailed)

    def test_partial_success_and_occluded_char(self):
        original = self.path.read_bytes()
        responses = {nv.LAYOUT: LAYOUT, nv.READ: dict(rows=[FIRST]), nv.REVIEW: blind('')}
        fast = self.analyse(responses, detailed=False)
        self.assertEqual(''.join(g.label for g in fast.notes), '山日月')
        self.assertEqual([p for p, _, _ in self.calls], [nv.LAYOUT, nv.READ, nv.REVIEW, nv.REVIEW])
        self.calls.clear()
        responses.update({
            fine.SWEEP: dict(rows=[FIRST, SECOND]),
            fine.GAPS: dict(rows=[SECOND]),
            fine.ZOOM: dict(rows=[dict(id=1, text='山水日月', confidence=99),
                                  dict(id=2, text='风雨春秋', confidence=98)]),
            nv.REVIEW: blind('山水日月风雨春秋')})
        batch = self.analyse(responses)
        self.assertEqual(''.join(g.label for g in batch.notes), '山水日月风雨春秋')
        self.assertEqual(batch.suspect, set())
        self.assertIn('首读 1 行，复查后 2 行', batch.tip)
        self.assertEqual(len(self.calls), 6)
        self.assertEqual(self.calls[3][2].mode, 'RGB')
        self.assertEqual(self.calls[4][2].mode, 'RGB')
        self.assertNotIn('水', self.calls[-1][1])
        self.assertEqual(self.path.read_bytes(), original)

    def test_second_look_changes_boundary_count_and_recovers_missing_layout(self):
        responses = {
            nv.LAYOUT: 'invalid',
            fine.SWEEP: dict(rows=[]),
            fine.GAPS: dict(rows=[dict(FIRST, text='山日月')]),
            fine.RESIDUAL: dict(rows=[]),
            fine.ZOOM: [dict(rows=[dict(id=1, text='山日月')]),
                        dict(rows=[dict(id=1, text='山水日月', confidence=98, cuts=[285, 500, 715])])],
            nv.REVIEW: [blind(''), blind('山水日月')]}
        batch = self.analyse(responses)
        self.assertEqual(''.join(g.label for g in batch.notes), '山水日月')
        self.assertTrue(all(g.retried and g.verified for g in batch.notes))
        self.assertEqual(batch.suspect, {0, 1, 2, 3})  # unknown writer
        self.assertTrue(all(g.writer == 0 for g in batch.notes))
        first, second = [im for p, _, im in self.calls if p == fine.ZOOM]
        self.assertGreater(second.height, first.height)
        self.assertEqual([g.position for g in batch.notes], [0, 1, 2, 3])

    def test_ink_outside_boxes_can_trigger_its_own_read(self):
        batch = self.analyse({
            nv.LAYOUT: LAYOUT, nv.READ: dict(rows=[dict(FIRST, text='山水日月')]),
            fine.SWEEP: dict(rows=[]), fine.GAPS: dict(rows=[]),
            fine.RESIDUAL: dict(rows=[dict(SECOND, box=[165, 240, 835, 784])]),
            fine.ZOOM: dict(rows=[dict(id=1, text='山水日月'), dict(id=2, text='风雨春秋')]),
            nv.REVIEW: blind('山水日月风雨春秋')})
        self.assertEqual(''.join(g.label for g in batch.notes), '山水日月风雨春秋')
        patches = [im for p, _, im in self.calls if p == fine.RESIDUAL]
        self.assertEqual(len(patches), 1)
        self.assertGreater(patches[0].width, 720)

    def test_low_contrast_retries_for_review_only_and_blank_paper(self):
        line = next(fine.read_rows([FIRST], (0, 0, 720, 300), [], 1))
        page = ne.prepare(sample().point(lambda c: 245+round(10*c/255)))
        self.assertFalse(fine.split(page, line, 0, None))
        glyphs = fine.split(page, line, 0, None, retry=True)
        self.assertEqual(len(glyphs), 4)
        for g in glyphs.values():
            g.verified = True
            self.assertFalse(g.recommended)
        blank = ne.prepare(Image.new('L', (720, 300), 255))
        self.assertFalse(fine.split(blank, line, 0, None, retry=True))
        self.assertEqual(fine.residual_bands(blank, []), [])

    def test_unknowns_are_reviewable_and_never_trained_by_default(self):
        batch = self.analyse({nv.LAYOUT: LAYOUT, nv.READ: dict(rows=[dict(FIRST, text='□□□□')]),
                              fine.SWEEP: dict(rows=[]), fine.GAPS: dict(rows=[]), fine.RESIDUAL: dict(rows=[]),
                              fine.ZOOM: dict(rows=[]), nv.REVIEW: blind('')})
        self.assertEqual(''.join(g.label for g in batch.notes), '□□□□')
        self.assertEqual(batch.suspect, set(range(4)))
        with self.assertRaisesRegex(ValueError, '未识别'):
            ink_training.approve(batch, {0})
        self.assertFalse((profiles.current.notes/'index.json').exists())
        path = ink_training.save_review(batch, 'check')
        batch = ink_training.load_review(path)
        parent = QWidget()
        dialog = studio.ReviewDialog(parent, batch, 'page')
        dialog.filter.setCurrentText('只看未识别')
        self.assertFalse(dialog.tiles[0].isCheckable())
        dialog.mark({0, 1})
        self.assertEqual(dialog.selected(), set())

        def edit():
            view = self.app.activeModalWidget()
            view.findChild(QLineEdit).setText('山')
            view.accept()
        QTimer.singleShot(0, edit)
        dialog.edit_note(0)
        self.assertEqual(dialog.selected(), {0})
        self.assertEqual(batch.tiles[0][0], '山')
        self.assertTrue(dialog.tiles[0].isHidden())
        ink_training.approve(batch, dialog.selected())
        self.assertEqual(list(json.loads((profiles.current.notes/'index.json').read_bytes())), ['山'])
        dialog.reject()
        parent.close()

    def test_limit_outage_and_cancellation(self):
        responses = {nv.LAYOUT: LAYOUT, nv.READ: dict(rows=[FIRST])}
        with patch.object(fine, 'MAX_CALLS', 2):
            batch = self.analyse(responses)
        self.assertEqual(len(self.calls), 2)
        self.assertIn('请求上限', batch.tip)
        self.assertEqual(len(batch.suspect), len(batch.notes))
        self.calls.clear()
        batch = self.analyse({**responses, fine.SWEEP: ValueError('offline')})
        self.assertEqual(len(self.calls), 3)
        self.assertIn('服务中断', batch.tip)
        calls = []
        def stop():
            if calls:
                raise studio.Stopped()
        with self.assertRaises(studio.Stopped):
            fine.extract(sample(), lambda *a: calls.append(1) or LAYOUT, self.log.append, stop)
        self.assertEqual(calls, [1])

    def test_report_missing_slot_and_no_label_from_unrelated_guess(self):
        original = ne.glyph
        def drop_one(line, number, pos, *args):
            if number == 0 and pos == 2:
                return None
            return original(line, number, pos, *args)

        with patch.object(ne, 'glyph', side_effect=drop_one):
            batch = self.analyse({
                nv.LAYOUT: LAYOUT, nv.READ: dict(rows=[FIRST, SECOND]),
                fine.SWEEP: dict(rows=[]), fine.GAPS: dict(rows=[]),
                fine.ZOOM: dict(rows=[dict(id=1, text='山□日月'), dict(id=2, text='风雨春秋')]),
                nv.REVIEW: blind('山山山山山山山')})
        self.assertIn('未切出 1 个已定位字位', batch.tip)
        self.assertTrue(any('第 1 行未切出' in s and s.endswith('3') for s in self.log))
        self.assertEqual(batch.notes[1].label, '□')
        self.assertIn(1, batch.suspect)

    def test_failed_reinspection_does_not_erase_confirmed_glyphs(self):
        batch = self.analyse({
            nv.LAYOUT: LAYOUT, nv.READ: dict(rows=[FIRST, SECOND]),
            fine.SWEEP: dict(rows=[]), fine.GAPS: dict(rows=[]),
            fine.ZOOM: [dict(rows=[dict(id=1, text=FIRST['text']), dict(id=2, text=SECOND['text'])]),
                        dict(rows=[dict(id=1, text='山水日月', confidence=95)])],
            nv.REVIEW: [blind('山□日月风雨春秋'), ValueError('offline')]})
        self.assertIn('服务中断', batch.tip)
        self.assertEqual(batch.suspect, {1})
        self.assertEqual(batch.notes[1].label, '□')

    def test_malformed_cuts_and_overlapping_rows(self):
        page = ne.prepare(sample())
        line = next(fine.read_rows([FIRST], (0, 0, 720, 300), [], 1))
        ink, _, default = fine.guide(page, line)
        for values in ([100], [400, 405, 600], [True, 400, 700], [290, 800, 770],
                       [290, float('nan'), 700], [0, 500, 700], [200, 500, 1500]):
            self.assertIsNone(fine.checked_cuts(values, line, ink, default))
        self.assertEqual(len(fine.checked_cuts([280, 500, 720], line, ink, default)), 5)
        half = ne.Line('山水', (100, 40, 300, 120), (80, 80, 80), 1., 1)
        full = ne.Line('山水日月', (100, 40, 495, 120), (80, 80, 80), .72, 1)
        self.assertEqual(fine.merge([half, full]), [full])

    def test_permissions_templates_and_offline(self):
        with patch.object(ink_training, 'ask') as remote:
            with self.assertRaises(AccessDenied):
                ink_training.analyse(self.path, ink_ai.Config(assist=True), self.log.append,
                                     lambda: None, access=Access(), fine=True)
            with patch('handwriting.capture.note_local.extract',return_value=([],'本机识别',False)) as local:
                batch=ink_training.analyse(self.path, ink_ai.Config(), self.log.append, lambda: None, fine=True)
                local.assert_called_once()
                self.assertEqual(batch.tip,'本机识别')
            remote.assert_not_called()
            with patch.object(ink_training.sheets, 'read_sheet', return_value=(0, [])):
                remote.return_value = '{}'
                batch = ink_training.analyse(self.path, ink_ai.Config(assist=True), self.log.append,
                                             lambda: None, access=self.scope, fine=True)
                self.assertEqual(batch.page, 0)
                self.assertEqual(remote.call_count, 1)
                self.assertEqual(remote.call_args.args[1][0]['content'], ink_training.INSPECT)

    def test_picker_and_import(self):
        with (patch('handwriting.render.ink_preload.selection'), patch('handwriting.ui.ink_tablet.TabletPanel.bind', lambda self, profile: None),
              patch('handwriting.assistant.ink_ai.Config.load', return_value=ink_ai.Config())):
            win = studio.Studio()
            self.addCleanup(win.close)
            self.assertFalse(win.note_mode.isEnabled())
            self.assertEqual(win.note_mode.currentText(), '快速识别')
            win.config = ink_ai.Config(assist=True)
            win.refresh()
            self.assertTrue(win.note_mode.isEnabled())
            win.note_mode.setCurrentText('精细识别')
            self.assertIn(str(fine.MAX_CALLS), win.assist_state.text())
            with (patch.object(win, 'launch', side_effect=lambda msg, fn, done: fn(None, None)),
                  patch.object(ink_training, 'analyse') as analyse):
                win.enqueue([str(self.path)])
                self.assertIs(analyse.call_args.kwargs['fine'], True)
                win.note_mode.setCurrentIndex(0)
                win.enqueue([str(self.path)])
                self.assertIs(analyse.call_args.kwargs['fine'], False)
            win.close()


if __name__ == '__main__':
    unittest.main()
