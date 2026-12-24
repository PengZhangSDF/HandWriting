# SPDX-License-Identifier: AGPL-3.0-only
"""Writer-local Mini training, model selection and export in the standard studio."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')

from handwriting.assistant import ink_ai
from handwriting.render import ink_modes as modes
from handwriting.render import ink_preload as host
from handwriting.render import ink_r4_refs as refs
from handwriting.capture import ink_recorder
from handwriting.render import ink_release as release
from handwriting.assistant import ink_tools
from handwriting.training import ink_training as training
from handwriting import profiles
from handwriting.ui import studio

DYNAMIC, STATIC = 'inkr4-ipad', 'inkr4-photo'


def samples(chars='墨忆春风', x=3):
    return {c:np.float32([[0,0,1,.1],[x,4,-1,.2]]) for c in chars}


@unittest.skipUnless(release.PINNED is None and all(
    (release.BASE/'shared_models'/release.PACKAGES[v][0]/'files.json').is_file()
    for v in ('original','mini')), 'Requires standard studio with both R4 editions')
class MiniTraining(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(TemporaryDirectory()))
        self.reg=profiles.Registry(self.root)
        self.enterContext(patch.object(profiles,'registry',self.reg))
        self.addCleanup(profiles.activate,profiles.current)
        self.enterContext(patch.object(ink_ai,'SETTINGS',self.root/'private/settings.json'))
        self.enterContext(patch.object(ink_recorder,'addresses',return_value=[('127.0.0.1','测试')]))
        self.enterContext(patch.object(host,'selection'))
        self.addCleanup(host.switch_variant,release.VARIANT)
        self.enterContext(patch.object(release,'DEFAULT','original'))
        host.switch_variant('original')
        self.p=self.reg.create('临时档案')
        profiles.activate(self.p)
        self.config=ink_ai.Config(assist=False)
        self.pref=self.p.models/'ink-mode.json'
        self.regular=self.p.models/(DYNAMIC+'.npz')
        self.mini=self.p.models/'r4-mini'/self.regular.name
        refs.save(self.p.models,DYNAMIC,samples(),'基线')

    def fit(self,x=7):
        stage=self.root/'stage'
        refs.save(stage,DYNAMIC,samples('山水日月星',x),'测试')
        training.install_reference(self.p,DYNAMIC,stage,variant='mini')

    def test_fit_isolated_retrain_archived_and_broken_pair_rejected(self):
        original={f:f.read_bytes() for f in self.p.models.iterdir()}
        self.assertEqual(release.personal_file(self.p,DYNAMIC,variant='mini'),self.regular)
        self.fit()
        first=self.mini.read_bytes()
        self.fit(9)
        self.assertNotEqual(first,self.mini.read_bytes())
        self.assertEqual(next((self.p.models/'legacy').glob('*/inkr4-ipad.npz')).read_bytes(),first)
        self.assertTrue(all(f.read_bytes()==v for f,v in original.items()))
        self.assertEqual(release.personal_file(self.p,DYNAMIC,variant='original'),self.regular)
        self.mini.with_suffix('.json').unlink()
        self.assertIsNone(release.personal_file(self.p,DYNAMIC,variant='mini'))
        with self.assertRaises(ValueError):
            modes.select(DYNAMIC,variant='mini')
        self.assertFalse(self.pref.exists())

    def test_profile_restore_and_legacy_selection(self):
        self.fit()
        modes.select(DYNAMIC,variant='mini')
        self.assertEqual(release.VARIANT,'original')
        modes.restore()
        self.assertEqual(release.VARIANT,'mini')
        self.assertEqual(ink_tools.info()['汉字']['samples'],5)
        profiles.activate(self.reg.create('另一档案'))
        modes.restore()
        self.assertEqual(release.VARIANT,'original')
        self.assertFalse(modes.choices())
        profiles.activate(self.p)
        modes.restore()
        self.assertEqual(release.VARIANT,'mini')
        self.pref.write_text('{"mode":"ink27-ipad"}','utf8')
        modes.restore()
        self.assertEqual(release.VARIANT,'original')
        self.assertEqual(modes.current(),DYNAMIC)
        self.assertEqual(ink_tools.info()['汉字']['samples'],4)

    def test_export_current_edition_and_corruption_detection(self):
        self.fit()
        for variant,path in [('mini',self.mini),('original',self.regular)]:
            modes.select(DYNAMIC,variant=variant)
            modes.restore()
            with ZipFile(training.export_model(self.config,lambda msg:None,lambda:None)) as z:
                self.assertCountEqual(z.namelist(),['使用说明.txt',path.name,path.with_suffix('.json').name])
                self.assertEqual(z.read(path.name),path.read_bytes())
                self.assertIn(release.RELEASE,z.read('使用说明.txt').decode())
        modes.select(DYNAMIC,variant='mini')
        modes.restore()
        self.mini.write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError,'校验'):
            training.export_model(self.config,lambda msg:None,lambda:None)
        modes.select(DYNAMIC,variant='original')
        with self.assertRaisesRegex(ValueError,'校验'):
            modes.select(DYNAMIC,variant='mini')
        self.assertEqual(json.loads(self.pref.read_bytes())['variant'],'original')

    def test_usable_mini_can_be_installed_when_original_is_unavailable(self):
        stage=self.root/'stage'
        refs.save(stage,DYNAMIC,samples('山水日月星'),'新参考')
        refs.alphabet.cache_clear()
        with patch.object(release,'ACTIVE',self.root/'missing.json'),patch.object(release,'STORE',self.root):
            self.assertTrue(release.register_studio())
            self.assertTrue(modes.available()['original'])
            self.assertFalse(modes.available()['mini'])
            training.install_reference(self.p,DYNAMIC,stage,variant='mini')
            modes.select(DYNAMIC,variant='mini')
        modes.restore()
        self.assertEqual(release.VARIANT,'mini')
        self.assertEqual(ink_tools.info()['汉字']['samples'],5)

    def test_switch_invalidates_cache_and_preserves_requested_backend(self):
        self.addCleanup(host.configure,host.backend_status()['requested'])
        host.configure('cuda')
        host._cache['old']=None
        host._prepared['old']=None
        host.switch_variant('mini')
        self.assertFalse(host._cache)
        self.assertFalse(host._prepared)
        self.assertEqual(host.backend_status()['requested'],'cuda')
        self.assertEqual(host.backend_status()['release'],'IM-S1-R4-Mini')
        with patch.object(release,'PINNED','mini'):
            self.assertEqual(release.variants(),('mini',))
            modes.restore()
            self.assertEqual(release.VARIANT,'mini')
            with self.assertRaises(ValueError):
                host.switch_variant('original')

    def test_failed_training_never_switches_or_installs(self):
        modes.select(DYNAMIC,variant='original')
        prev=self.pref.read_bytes()
        with patch.object(training.subprocess,'Popen') as start:
            worker=start.return_value.__enter__.return_value
            worker.stdout=['无足够的参考字']
            worker.wait.return_value=1
            done,failed=training.train_selected(self.config,[DYNAMIC],lambda msg:None,lambda:None,variant='mini')
        args=start.call_args.args[0]
        self.assertEqual(args[args.index('--variant')+1],'mini')
        self.assertEqual(start.call_args.kwargs['env']['INK_R4_VARIANT'],'mini')
        self.assertFalse(done)
        self.assertIn('R4 Mini',failed[0])
        self.assertEqual(self.pref.read_bytes(),prev)
        self.assertFalse(self.mini.exists())

    def test_real_mini_photo_training_from_bundled_examples(self):
        # The trainer reads only the explicit example directory. The parent
        # installs the result under the temporary registry, never the real one.
        p=self.reg.get('original')
        profiles.activate(p)
        source=release.BASE/'examples/photo'
        log=[]
        done,failed=training.train_selected(self.config,[STATIC],log.append,lambda:None,
                                            sources={'photo':source},variant='mini')
        self.assertFalse(failed,failed)
        self.assertEqual(done,[STATIC])
        self.assertTrue(any('R4 Mini' in row and '试写完成' in row for row in log))
        modes.restore()
        self.assertEqual(release.VARIANT,'mini')
        self.assertEqual(ink_tools.info()['汉字']['samples'],8)
        self.assertEqual(release.require_personal(p,STATIC),p.models/'r4-mini/inkr4-photo.npz')
        self.assertFalse((p.models/'inkr4-photo.npz').exists())

    def test_latin_is_independent_and_failed_han_does_not_replace_success(self):
        self.fit()
        with patch.object(training,'train',side_effect=['成功',ValueError('样本不足'),'成功']) as train:
            done,failed=training.train_selected(self.config,[DYNAMIC,STATIC,'英数'],lambda msg:None,
                                               lambda:None,variant='mini')
        self.assertEqual(done,[DYNAMIC,'英数'])
        self.assertEqual(len(failed),1)
        self.assertEqual([row.kwargs.get('variant') for row in train.call_args_list],['mini','mini',None])
        self.assertEqual(json.loads(self.pref.read_bytes()),dict(mode=DYNAMIC,variant='mini'))

    def test_training_choice_only_committed_by_success_or_explicit_switch(self):
        app=studio.QApplication.instance() or studio.QApplication([])
        window=studio.Studio()
        self.addCleanup(window.close)
        window.training_versions['mini'].click()
        self.assertEqual(window.training_variant(),'mini')
        self.assertIn('Mini',window.model_checks[DYNAMIC].text())
        self.assertEqual(release.VARIANT,'original')
        self.assertFalse(self.pref.exists())
        window.model_checks['英数'].setChecked(False)
        with patch.object(training,'train_selected') as train,patch.object(window,'launch') as start:
            window.train_button.click()
            start.call_args.args[1](lambda msg:None,lambda:None)
            self.assertEqual(train.call_args.kwargs['variant'],'mini')
        box=window.ink_source
        item=next(i for i in range(box.count()) if box.itemData(i,studio.Qt.UserRole+1)=='mini')
        box.setCurrentIndex(item)
        box.activated.emit(item)
        app.processEvents()
        self.assertEqual(release.VARIANT,'mini')
        self.assertIn('Mini',box.currentText())
        self.assertIn('Mini',window.r4_device.text())
        self.assertEqual(json.loads(self.pref.read_bytes()),dict(variant='mini',mode=DYNAMIC))
        self.assertEqual(release.require_personal(self.p,DYNAMIC),self.regular)

    def test_uninstalled_mini_cannot_be_trained(self):
        app=studio.QApplication.instance() or studio.QApplication([])
        window=studio.Studio()
        self.addCleanup(window.close)
        window.training_versions['mini'].click()
        with patch.object(release,'BASE',self.root):
            window.refresh()
            self.assertFalse(window.training_versions['mini'].isEnabled())
            self.assertFalse(window.train_button.isEnabled())
            self.assertTrue(window.training_versions['original'].isEnabled())
            window.model_checks[DYNAMIC].setChecked(False)
            self.assertTrue(window.train_button.isEnabled())
            self.assertFalse(self.pref.exists())
        app.processEvents()


if __name__=='__main__':
    unittest.main()
