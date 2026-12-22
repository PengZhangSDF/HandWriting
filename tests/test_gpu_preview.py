# SPDX-License-Identifier: AGPL-3.0-only
"""No writer data or widget settings are needed for these checks."""
import unittest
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


if __name__ == '__main__':
    unittest.main()
