# SPDX-License-Identifier: AGPL-3.0-only
import os
import random
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from handwriting.render import hand_layout
from handwriting.render import ink_lines as lines
from handwriting.assistant import ink_tools
from handwriting import profiles


def inputs(text, seed):
    tile = np.zeros((96, 96), np.uint8)
    tile[16:80, 20:76] = 255
    return (tile for c in text if not c.isspace()), {"native_extent": {}}


def example(gap=.25):
    row = lines.Observation("山水月", (.6, 1., 1.25), (-.06, .02, 0), (gap, gap), (0, 0))
    return lines.LineModel(profiles.current, [row])


class AuthorLines(unittest.TestCase):
    def test_motion_not_overlap_defines_contact(self):
        def stroke(x, y, w):
            return [np.array([[x, y], [x+w, y+10]])]
        glyphs = [stroke(0, 10, 20), stroke(17, 8, 20), stroke(37, 14, 15)]
        row = lines.measure("山水月", glyphs, [0, 1])
        self.assertEqual(row.sizes, (1., 1., .75))
        self.assertEqual(row.gaps, (-.15, 0))
        self.assertEqual(row.offsets, (0., -.1, .2))
        model = lines.LineModel(profiles.current, [row])
        self.assertEqual((model.joins, model.boundaries), (1, 2))
        self.assertEqual(model.contacts["水月"], [1])
        self.assertNotIn("水月", model.pairs)
        self.assertEqual(model.gap, -.15)

    def test_review_and_cache_invalidation(self):
        from tests.test_studio_training import sentence_example
        from pencil.collection import commit
        from pencil.sentence_alignment import save_alignment
        from handwriting.capture.ink_recorder import sentence_progress
        with TemporaryDirectory() as tmp:
            p = profiles.Registry(Path(tmp)).create("测试")
            task = dict(sentence_progress(p), profile=p.id)
            folder = p.root/"pencil"/"recordings"
            commit(folder, sentence_example(task), sentences="sentence", profile=p.id)
            cuts = [dict(stroke_index=i, point_index=0) for i in range(1, len(task["text"]))]
            save_alignment("line-0001.json", cuts, root=p.root)
            self.assertEqual(lines.fit(p), (None, []))
            save_alignment("line-0001.json", cuts, root=p.root, reviewed=True, overwrite=True)
            model, skipped = lines.fit(p)
            self.assertFalse(skipped)
            self.assertEqual(model.boundaries, len(task["text"])-1)
            self.assertIsNone(lines.fit(profiles.Profile("foreign", "他人", p.root))[0])
            source = folder/"sentences"/"line-0001.json"
            source.write_bytes(source.read_bytes()+b" ")
            model, skipped = lines.fit(p)
            self.assertIsNone(model)
            self.assertEqual(len(skipped), 1)

    def test_spacing_extent_and_formatting(self):
        def cells(space=1., styles=None):
            tiles, style = inputs("山水月", 42)
            return list(hand_layout.glyphs("山水月", tiles, random.Random(42),
                                           space, 0, style, styles, 0))
        def gap(data):
            return data[1][1]-data[0][1]-data[0][3].shape[1]
        original = cells()
        with lines.use(example()):
            a = cells()
            self.assertLess(a[0][3].shape[0], a[2][3].shape[0])
            self.assertAlmostEqual(gap(a), .25*lines.EM, delta=1)
            self.assertAlmostEqual(gap(cells(2.)), gap(a)*2, delta=1)
            b = cells(styles=[dict(size=1.5, space=2.)])
            self.assertAlmostEqual(b[0][3].shape[0], a[0][3].shape[0]*1.5, delta=3)
            self.assertAlmostEqual(gap(b), gap(a)*3, delta=1)
        self.assertGreater(gap(a), gap(original))
        self.assertEqual(gap(cells()), gap(original))

    def test_mixed_and_scoped_render(self):
        model = example()
        plan = model.plan("山水，山 A1 月山", random.Random(4), 1, {})
        self.assertEqual(set(plan), {0, 1, 8, 9})
        self.assertIsNone(plan[1].gap)
        with patch.object(ink_tools, "handwriting_inputs", inputs):
            text = "山水月 A1\n\n山水月"
            baseline = np.asarray(ink_tools.handwriting(text, 12))
            with lines.use(model):
                active = np.asarray(ink_tools.handwriting(text, 12))
                np.testing.assert_array_equal(active, ink_tools.handwriting(text, 12))
                self.assertNotEqual(active.shape, baseline.shape)
                pages = list(ink_tools.handwriting_pages(text, 12, 170, 140, 1, 1.2, 1, 0, None, 0))
                self.assertGreater(len(pages), 1)
                with patch.object(profiles, "current", profiles.Profile("other", "其他", Path("."))):
                    with self.assertRaisesRegex(ValueError, "档案"):
                        ink_tools.handwriting(text, 12)
            np.testing.assert_array_equal(baseline, ink_tools.handwriting(text, 12))

    def test_studio_both_papers_and_fallback(self):
        from handwriting.ui import studio
        app = studio.QApplication.instance() or studio.QApplication([])
        with TemporaryDirectory() as tmp, patch.object(studio.ai, "SETTINGS", Path(tmp)/"ai.json"), \
                patch("handwriting.render.ink_preload.selection"), patch.object(ink_tools, "handwriting_inputs", inputs), \
                patch.object(ink_tools, "info", return_value={"汉字": {"ready": True, "samples": 3},
                                                            "英数": {"ready": False, "samples": 0}}):
            window = studio.Studio()
            try:
                def launch(title, job, done, onerror):
                    done(job(lambda msg: None, lambda: None))
                window.launch = launch
                window.test_text.setPlainText("山水月")
                self.assertFalse(window.author_lines.isChecked())
                window.author_lines.setChecked(True)
                with patch.object(lines, "fit", return_value=(example(), [])):
                    for paper in (1, 3):
                        window.paper.setCurrentIndex(paper)
                        window.preview()
                        self.assertIsNotNone(window.preview_image)
                        self.assertIn("作者行模式", window.gallery_hint.text())
                with patch.object(lines, "fit", return_value=(None, [])):
                    window.preview()
                    self.assertIn("沿用原排版", window.gallery_hint.text())
            finally:
                window.close()
            app.processEvents()


if __name__ == "__main__":
    unittest.main()
