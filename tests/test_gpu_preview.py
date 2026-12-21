# SPDX-License-Identifier: AGPL-3.0-only
"""No writer data or widget settings are needed for these checks."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from handwriting.render import ink_preview as gpu
from inkmotion.geometry import render
from inkmotion.print_ink import PenPath


def path():
    return PenPath([
        np.float32([[-24., -18., .31], [5., 22., 2.5], [35., -26., .78]]),
        np.float32([[-21., -1., 2.6], [-21., -1., 2.6], [25., 2., 1.32]]),
        np.float32([[13., 15., .82]]),
    ], 1.7)


class PreviewTests(unittest.TestCase):
    def test_reference_cache_respects_selected_examples_and_folds(self):
        from handwriting.render import ink_gpu_inference as inference
        pool = SimpleNamespace(bank={'writer': [1]})
        def style(labels):
            return SimpleNamespace(online=True, labels=tuple(labels),
                                   examples=tuple(SimpleNamespace(label=c) for c in labels))
        first = SimpleNamespace(full=style('春天山水'))
        second = SimpleNamespace(full=style('春天山水'))
        seen = []
        def observe(model, book, selected, group):
            labels = selected[0].labels
            seen.append(''.join(labels))
            return {c:(torch.eye(1), torch.ones(1,1)) for c in labels}
        with patch.object(inference.transfer27, 'cohort', return_value=[1]), \
                patch.object(inference.transfer27, 'population_input', side_effect=observe):
            for fold, text in [(first,'春天'), (first,'天山'), (second,'天山')]:
                selected = style(text)
                inference._reuse_references(fold, selected, None, None, pool)
                self.assertEqual(set(selected.transfer27[(1,)]), set(text))
        self.assertEqual(seen, ['春天', '山', '天山'])

    def test_fallback(self):
        p = path()
        expected = p.print_mask(1., 0., 1.)
        p.last = None
        with patch.object(gpu, '_disabled', False), patch.object(gpu, 'kernels', return_value={}), \
                patch.object(gpu, '_draw', side_effect=torch.cuda.OutOfMemoryError()), \
                self.assertLogs(gpu.__name__, level='WARNING'):
            actual = gpu.PrintPath(p).print_mask(1., 0., 1.)
            self.assertTrue(gpu._disabled)
        np.testing.assert_array_equal(actual, expected)

    @unittest.skipUnless(torch.cuda.is_available(), 'Requires CUDA')
    def test_brush_and_cache(self):
        ops = gpu.kernels()
        self.assertIsNotNone(ops)
        p = path()
        for key in [(1.,0.,1.), (.32,-.1,.4), (1.6,.24,1.5), (4.,.3,2.)]:
            expected = p.print_mask(*key)
            p.last = None
            actual = gpu.PrintPath(p).print_mask(*key)
            np.testing.assert_array_equal(actual, expected)
            if actual.shape[0] <= 256:
                self.assertIs(gpu.PrintPath(p).print_mask(*key), actual)
        points, widths = p.scaled(1., 0., 1.)
        expected = render(points, widths, scale=8, softness=.16)
        np.testing.assert_array_equal(gpu._raster(points, widths, 96, 8, ops), expected)
        self.assertFalse(gpu._disabled)

    @unittest.skipUnless(torch.cuda.is_available(), 'Requires CUDA')
    def test_weight(self):
        pixels = np.random.default_rng(78).integers(0, 256, (290, 323), dtype='u1')
        mask = Image.fromarray(pixels)
        for weight in (-3., -1.25, -.9, .25, 1., 1.65, 4.):
            expected = gpu._original_weight(mask, weight)
            self.assertEqual(gpu.apply_weight(mask, weight).tobytes(), expected.tobytes())
        self.assertFalse(gpu._disabled)

    @unittest.skipUnless(torch.cuda.is_available(), 'Requires CUDA')
    def test_trajectory_replay(self):
        from handwriting.render.ink_gpu_inference import displace, drawing
        session = SimpleNamespace(graph=None)
        x = torch.linspace(-35., 35., 64)
        with torch.inference_mode():
            for sign in (1., -1.):
                p = torch.zeros(1, 160, 3)
                p[0, :64, :2] = torch.stack([x, sign*20*(x/15).sin()], dim=1)
                p[0, :64, 2] = 1.
                p[0, 63, 2] = -1.
                target = p.clone()
                target[0, :64, 1] *= .92
                goal = drawing.maps(target)
                expected = drawing.drift(p, goal, steps=7, amplitude=.87)
                actual = displace(session, p.cuda(), goal.cuda()).cpu()
                self.assertIsNotNone(session.graph)
                torch.testing.assert_close(actual[:,:,2], p[:,:,2], rtol=0, atol=0)
                torch.testing.assert_close(actual, expected, rtol=0, atol=.001)


if __name__ == '__main__':
    unittest.main()
