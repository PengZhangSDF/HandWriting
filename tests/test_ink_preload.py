# SPDX-License-Identifier: AGPL-3.0-only
"""Host-only regression checks for the production IM-S1-R4 warm-up and cache."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from handwriting.render import ink_modes
from handwriting.render import ink_preload as preload
from handwriting.render import ink_release
from handwriting.render import ink_r4_refs as refs
from handwriting import profiles


class PreloadTests(unittest.TestCase):
    def setUp(self):
        from tests.r4_samples import synthetic_alphabet
        synthetic_alphabet(self)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(preload._shutdown)
        self.p = profiles.Profile('test', 'test', Path(tmp.name))
        self.mode = 'inkr4-ipad'
        self.path = self.p.models/(self.mode+'.npz')
        self.enterContext(patch.object(ink_release, "manifest", return_value={}))
        self.write(1)

    def write(self, x):
        samples = {c:np.float32([[0,0,1,.1],[x,2,-1,.2]]) for c in '山水日月'}
        refs.save(self.p.models,self.mode,samples,'test')

    def test_preload_and_cache(self):
        calls = []
        def fake(kind, text, data):
            self.assertEqual(kind,'ipad')
            self.assertTrue(set(text).isdisjoint(data))
            calls.append(text)
            return {c:np.full((384,384),len(calls),'u1') for c in text}
        with patch.object(preload,'_request',side_effect=fake):
            preload.images(self.path,self.mode,'')
            first = preload.images(self.path,self.mode,'山春春')
            self.assertEqual(calls,['','山','春'])
            again = preload.images(self.path,self.mode,'春山')
            self.assertIs(first['山'],again['山'])
            self.assertEqual(len(calls),3)
            self.write(7)
            other = preload.images(self.path,self.mode,'山')
            self.assertIsNot(first['山'],other['山'])
            self.assertEqual(len(calls),4)

    def test_mini_reuses_only_prepared_references_and_retries_expired_cache(self):
        import io
        samples = {"山":np.zeros((96,96), "u1")}
        packets = []
        def receive(raw, text, cuda):
            with np.load(io.BytesIO(raw), allow_pickle=False) as z:
                packets.append(z["mode"].item())
                if packets[-1].startswith("prepared-"):
                    self.assertEqual(set(z.files), {"mode", "text", "key"})
                    self.assertEqual(z["key"].size, 32)
                    return preload._EXPIRED
            return {}
        with patch.object(ink_release, "MINI", True), patch.object(preload, "_exchange", receive):
            preload._request("photo", "", samples)
            preload._request("photo", "", samples)
            samples["山"][0,0] = 255
            preload._request("photo", "", samples)
        self.assertEqual(packets, ["photo", "prepared-photo", "photo", "photo"])

    def test_retired_files_never_selected(self):
        self.path.unlink()
        for name in ('writer.pt','ink24-ipad.pt','ink27-ipad.pt','ink27-ipad.json'):
            (self.p.models/name).touch()
        self.assertEqual(ink_modes.choices(self.p),{})
        self.assertIsNone(ink_release.personal_file(self.p,self.mode))
        with self.assertRaises(ValueError):
            ink_release.require_personal(self.p,self.mode)

    def test_broken_reference_never_sent(self):
        self.path.write_bytes(b'bad')
        with patch.object(preload, '_request') as send, self.assertRaises(ValueError):
            preload.images(self.path,self.mode,'山')
        send.assert_not_called()

    def test_failed_renderer_does_not_load_legacy(self):
        with patch.object(preload, '_request', side_effect=ValueError('检测故障')):
            with self.assertRaisesRegex(ValueError,'检测故障'):
                preload.images(self.path,self.mode,'山')
        self.assertFalse(preload._cache)


if __name__ == '__main__':
    unittest.main()
