# SPDX-License-Identifier: AGPL-3.0-only
"""Local production routing, privacy boundaries and reference integrity."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch
import zipfile
import numpy as np

from handwriting.assistant import ink_ai
from handwriting.render import ink_modes
from handwriting.render import ink_release
from handwriting.render import ink_r4_refs as refs
from handwriting.training import ink_training
from handwriting.assistant import ink_tools
from handwriting import profiles


class R4Tests(unittest.TestCase):
    def setUp(self):
        from tests.r4_samples import synthetic_alphabet
        synthetic_alphabet(self)
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.addCleanup(profiles.activate, profiles.current)
        self.profile = profiles.Profile("demo","test",root,root)
        profiles.activate(self.profile)
        self.enterContext(patch('handwriting.render.ink_preload.selection'))
        self.mode = 'inkr4-photo'
        self.data = {}
        for c in '江河湖海':
            mask = np.zeros((96,96),'u1')
            mask[10:80,20:26] = 255
            self.data[c] = mask
        refs.save(self.profile.models,self.mode,self.data,'test')

    def test_groups_exclude_target_and_limit_size(self):
        chars = sorted(refs.alphabet())
        data = dict.fromkeys(chars[:1000])
        requested = chars[::5]
        found = []
        for text,examples in refs.groups(data, requested):
            self.assertTrue(set(text).isdisjoint(examples))
            self.assertEqual(len(examples),512)
            found.extend(text)
        self.assertCountEqual(requested,found)

    def test_legacy_selection_maps_only_to_r4(self):
        for old in ('photo','ink24-photo','ink27-photo'):
            (self.profile.models/'ink-mode.json').write_text(json.dumps(dict(mode=old)))
            self.assertEqual(ink_modes.current(),self.mode)
            self.assertEqual(list(ink_modes.choices()),[self.mode])
            self.assertEqual(ink_tools.info()['汉字']['samples'],4)
        (self.profile.models/(self.mode+'.npz')).unlink()
        with self.assertRaisesRegex(ValueError,'个人参考'):
            ink_tools.handwriting_inputs('水',42)

    def test_unsupported_models_are_ignored_and_cannot_be_requested(self):
        from handwriting.render import neural
        folder = self.profile.models
        for mode in ('sdt-photo','sdt-ipad'):
            (folder/(mode+'.pt')).touch()
            (folder/(mode+'.json')).write_text('{}')
            (folder/'ink-mode.json').write_text(json.dumps(dict(mode=mode)))
            self.assertEqual(list(ink_modes.choices()),[self.mode])
            self.assertEqual(ink_modes.current(),self.mode)
            with self.assertRaises(ValueError):
                ink_modes.select(mode)
            with self.assertRaises(ValueError):
                ink_training.train_selected(ink_ai.Config(assist=False),[mode],print,lambda:None)
            with self.assertRaises(ValueError):
                ink_training.install_reference(self.profile,mode,folder)
            with self.assertRaises(ValueError):
                neural.generate('水',42,ink_mode=mode)
        (folder/(self.mode+'.npz')).unlink()
        (folder/(self.mode+'.json')).unlink()
        self.assertIsNone(ink_modes.current())
        self.assertFalse(ink_tools.info()['汉字']['ready'])
        with self.assertRaisesRegex(ValueError,'没有可导出'):
            ink_training.export_model(ink_ai.Config(assist=False),print,lambda:None)

    def test_release_mismatch_stops(self):
        config = self.profile.root/'bad.json'
        config.write_text('{}')
        with patch.object(ink_release,'ACTIVE',config), self.assertRaises(ValueError):
            ink_release.register()
        with patch.object(ink_release,'STORE',self.profile.root), self.assertRaises(ValueError):
            ink_release.checked_renderer()

    def test_profile_export_is_numeric_only(self):
        p = self.profile
        for name in ('ink24-photo.pt','ink27-ipad.pt','writer.pt','data.mdb',
                     'sdt-photo.pt','sdt-photo.json','sdt-ipad.pt','sdt-ipad.json'):
            (p.models/name).write_bytes(b'excluded')
        output = p.root/'export.zip'
        with patch.object(ink_tools,'destination',return_value=output):
            ink_training.export_model(ink_ai.Config(assist=False),lambda _:None,lambda:None)
        with zipfile.ZipFile(output) as z:
            self.assertEqual(set(z.namelist()),{self.mode+'.json', self.mode+'.npz','使用说明.txt'})
            self.assertEqual(z.read(self.mode+'.npz'),(p.models/(self.mode+'.npz')).read_bytes())
            self.assertIsNone(z.testzip())

    def test_only_contacts_remain(self):
        stroke = np.float32([[1,2,1,.1],[2,2,2,.5],[3,2,3,0]])
        a = refs.trajectory([stroke,stroke])
        np.testing.assert_array_equal(a[:,2],[1,-1,1,-1])
        np.testing.assert_allclose(a[:,3],[.1,.5,.1,.5])


if __name__ == '__main__':
    unittest.main()
