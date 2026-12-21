# SPDX-License-Identifier: AGPL-3.0-only
"""Studio cache regression tests. No user models are loaded and no GPU is needed."""
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from handwriting.render import ink_features as features
from handwriting.render import ink_preload as preload
from handwriting.render import ink_release
from handwriting import profiles


class PreloadTests(unittest.TestCase):
    def test_early_preview_waits_only_on_worker(self):
        future = Future()
        waiting = Event()
        original = future.result
        def wait():
            waiting.set()
            return original(timeout=5)
        with patch.object(preload, '_pending', future), patch.object(future, 'result', wait):
            ready = preload.after_preload(lambda text: future.done())
            self.assertFalse(ready('春'))
            with ThreadPoolExecutor(1) as pool:
                self.assertFalse(pool.submit(ready, 'ABC').result(timeout=2))
                self.assertFalse(waiting.is_set())
                result = pool.submit(ready, '春')
                self.assertTrue(waiting.wait(timeout=2))
                self.assertFalse(result.done())
                future.set_result(None)
                self.assertTrue(result.result(timeout=5))

    def test_empty_profile_and_separate_weights(self):
        with TemporaryDirectory() as tmp:
            p = profiles.Profile('test', 'test', Path(tmp))
            p.models.mkdir()
            select = preload.Source.selected
            self.assertIsNone(select(p, 'ink27-ipad'))
            (p.models/'writer.pt').touch()
            self.assertIsNone(select(p, 'ipad'))
            common = select(p, 'ink27-ipad')
            self.assertEqual(common.path.name, 'writer.pt')
            (p.models/'ink27-ipad.pt').touch()
            self.assertEqual(common, select(p, 'ink27-ipad'))
            (p.models/'ink27-ipad.json').touch()
            self.assertEqual(select(p, 'ink27-ipad').path.name, 'ink27-ipad.pt')
            self.assertEqual(select(p, 'ink27-photo').path, common.path)

    def test_cache_invalidated_by_model_or_path(self):
        with TemporaryDirectory() as tmp, patch.object(
                features.torch.cuda, 'get_device_capability', return_value=(12, 0)):
            first, other = Path(tmp)/'a', Path(tmp)/'b'
            first.write_bytes(b'weights')
            other.write_bytes(b'weights')
            old = features.identity(first)
            self.assertNotEqual(old, features.identity(other))
            first.write_bytes(b'updated')
            self.assertNotEqual(old, features.identity(first))

    def test_cache_reuse_corruption_and_readonly_directory(self):
        reader = SimpleNamespace(spec={}, sha='reader')
        previous = features.universal.public_bank
        with TemporaryDirectory() as tmp, \
                patch.object(features.base, 'choose_examples', return_value=[SimpleNamespace(label='春')]), \
                patch.object(features.r27, 'Samples', return_value='new') as build, \
                patch.object(features, 'snapshot', return_value={'values': np.zeros(1)}), \
                patch.object(features, 'restore', return_value='saved'):
            def load(fold=0):
                return features.load_or_build(reader, {'online': True}, None, Path(tmp), 'ipad', fold)
            self.assertEqual(load(), ('new', 'builds'))
            self.assertEqual(load(), ('saved', 'hits'))
            self.assertEqual(load(1), ('new', 'builds'))
            (Path(tmp)/'ipad-0.npz').write_bytes(b'broken')
            with self.assertLogs(features.LOG, level='WARNING'):
                self.assertEqual(load(), ('new', 'builds'))
                with patch.object(features, '_write', side_effect=PermissionError):
                    self.assertEqual(load(2), ('new', 'uncached'))
            self.assertEqual(build.call_count, 4)
            self.assertIs(previous, features.universal.public_bank)

    def test_original_renderer_on_cache_failure(self):
        decoder = object()
        source = Mock(mode='ink27-ipad')
        source.decoder.return_value = decoder
        with patch.object(preload, '_selected', source), \
                patch.object(preload, '_prepare', side_effect=OSError) as prepare, \
                patch.object(ink_release, 'checked_renderer', return_value=Mock(return_value='ok')) as check:
            with self.assertLogs(preload.LOG, level='WARNING'):
                self.assertEqual(ink_release.render(decoder, iter('春天'), 'ipad'), 'ok')
            check.return_value.assert_called_once_with(decoder, ('春', '天'), 'ipad', None)
            ink_release.render(object(), '春', 'ipad')
            ink_release.render(decoder, '春', 'ipad', observe=Mock())
            self.assertEqual(prepare.call_count, 1)


if __name__ == '__main__':
    unittest.main()
