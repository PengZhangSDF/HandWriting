# SPDX-License-Identifier: AGPL-3.0-only
"""Regression checks for the optional Mini glyph extension, independent of the data pool."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
import os
import unittest

import cv2
import numpy as np
from PIL import Image, ImageDraw

from handwriting.render import ink_personal
from handwriting.render import ink_preload
from handwriting.render import ink_r4_refs as refs
from handwriting.render import ink_release
from handwriting import profiles
from handwriting.ink_extension import runtime,reference
from handwriting.ink_extension.content import glyph,is_han,bitmap,MODEL


class Routing(unittest.TestCase):
    def setUp(self):
        self.path = Path('inkr4-ipad.npz')
        self.mode = 'inkr4-ipad'
        self.enterContext(patch.dict(os.environ,INK_R4_EXTENSION='1'))
        self.enterContext(patch.object(ink_release,'VARIANT','mini'))
        self.enterContext(patch.object(ink_release,'MINI',True))
        self.enterContext(patch.object(ink_release,'require_personal',return_value=self.path))
        self.manifest = self.enterContext(patch.object(ink_release,'manifest',return_value={}))
        self.enterContext(patch.object(refs,'alphabet',return_value=frozenset('山风月翊')))
        self.stamp = self.enterContext(patch.object(refs,'stamp',return_value='revision'))
        self.load = self.enterContext(patch.object(refs,'load',return_value=('digest',{})))
        self.seen = np.zeros((384,384),'u1')
        self.seen[10:-10,100:150] = 255
        self.new = self.seen.T.copy()
        self.mini = self.enterContext(patch.object(ink_preload,'images',
            side_effect=lambda p,m,chars:{c:self.seen for c in chars if c in refs.alphabet()}))
        self.extend = self.enterContext(patch.object(runtime,'images',
            side_effect=lambda p,m,chars,stamp:{c:self.new for c in chars}))

    def run_ink(self,text):
        it,style = ink_personal.inputs(text,30,self.mode)
        return list(it),style

    def test_dictionary_hit_does_not_touch_extension(self):
        with patch('handwriting.render.ink_personal._extend',side_effect=AssertionError):
            tiles,style = self.run_ink('山翊风山')
        self.extend.assert_not_called()
        self.mini.assert_called_once_with(self.path,self.mode,['山','翊','风'])
        self.assertEqual(style,ink_personal.layout())
        self.assertIs(tiles[1].path.mask,self.seen)
        self.assertFalse(np.shares_memory(tiles[0],tiles[-1]))

    def test_mixed_routes_only_actual_misses_and_deduplicates(self):
        tiles,s = self.run_ink('山瞭𠮷瞭月')
        self.mini.assert_called_once_with(self.path,self.mode,['山','月'])
        self.extend.assert_called_once_with(self.path,self.mode,['瞭','𠮷'],'revision')
        self.assertEqual(s['extended'],('瞭','𠮷'))
        self.assertIs(tiles[0].path.mask,self.seen)
        self.assertIs(tiles[4].path.mask,self.seen)
        self.assertIs(tiles[2].path.mask,self.new)
        self.assertIsNot(tiles[1],tiles[3])

    def test_missing_only_never_sends_a_warmup_to_mini(self):
        it,s = self.run_ink('啰喆')
        self.mini.assert_not_called()
        self.manifest.assert_called_once_with()
        self.assertEqual(len(it),2)
        self.assertEqual(s['extended'],('啰','喆'))

    def test_missing_only_still_checks_the_mini_installation(self):
        self.manifest.side_effect = ValueError('字表校验失败')
        with self.assertRaisesRegex(ValueError,'字表校验失败'):
            self.run_ink('瞭')
        self.extend.assert_not_called()

    def test_missing_only_invalid_personal_still_fails(self):
        self.load.side_effect = ValueError('个人参考校验失败')
        with self.assertRaisesRegex(ValueError,'个人参考校验失败'):
            self.run_ink('瞭')
        self.extend.assert_not_called()

    def test_notice_scoped_to_one_preview_distinguishes_fallback(self):
        with ink_personal.preview_sources() as hits:
            self.run_ink('山风月')
            self.assertEqual(ink_personal.source_note(hits),'')
            self.run_ink('山瞭瞭')
            with ink_personal.preview_sources() as nested:
                self.run_ink('𠮷')
                self.assertEqual(ink_personal.source_note(nested),'缺字推理 1 种（𠮷）')
            with patch('handwriting.render.neural.glyph',return_value=self.seen):
                self.extend.side_effect = lambda *a:{'玥':self.new}
                self.run_ink('山玥喆')
        self.assertEqual(ink_personal.source_note(hits),'缺字推理 2 种（瞭、玥） · 字体回退 1 种（喆）')
        self.assertIsNone(ink_personal._preview.get())

    def test_failed_table_render_does_not_authorize_prediction(self):
        self.mini.side_effect = ValueError('缺少本机笔路')
        with self.assertRaisesRegex(ValueError,'本机笔路'):
            self.run_ink('翊喆')
        self.extend.assert_not_called()

    def test_original_and_disabled_modes_unchanged(self):
        for policy in (patch.object(ink_release,'VARIANT','original'),patch.dict(os.environ,INK_R4_EXTENSION='0')):
            with policy,patch('handwriting.render.neural.glyph',return_value=self.seen):
                tiles,s = self.run_ink('啰')
                self.assertNotIn('extended',s)
                self.assertIs(tiles[0],self.seen)
        self.extend.assert_not_called()

    def test_exit_during_profile_change_or_reference_update(self):
        self.stamp.side_effect = ['before','after']
        with self.assertRaisesRegex(ValueError,'参考发生变化'):
            self.run_ink('啰')
        self.stamp.side_effect = None
        with patch.object(profiles,'current',profiles.current):
            self.extend.side_effect = lambda *a:setattr(profiles,'current',object()) or {}
            with self.assertRaisesRegex(ValueError,'切换档案'):
                self.run_ink('啰')

    def test_unsupported_characters_and_absent_package(self):
        self.extend.side_effect = runtime.Unavailable('incomplete')
        with self.assertLogs('handwriting.render.ink_personal',level='WARNING'),patch('handwriting.render.neural.glyph',return_value=self.new) as fallback:
            tiles,s = self.run_ink('山喆☆')
        self.assertIs(tiles[0].path.mask,self.seen)
        self.assertNotIn('extended',s)
        self.assertEqual([c.args[0] for c in fallback.call_args_list],['喆','☆'])

    def test_non_han_never_goes_to_extension(self):
        with patch('handwriting.render.neural.glyph',return_value=self.new):
            self.run_ink('☆☁')
        self.extend.assert_not_called()
        self.mini.assert_not_called()

    def test_author_line_check_supports_adjacent_supplementary_ideographs(self):
        for text in ['𠮷山','山𠮷','𠮷𠮷','〇山','风月']:
            self.assertTrue(ink_personal.has_han_pair(text))
        for text in ['山 𠮷','𠮷','𠮷🌊','𠮷\n月','123']:
            self.assertFalse(ink_personal.has_han_pair(text))
        with patch.dict(os.environ,INK_R4_EXTENSION='0'):
            self.assertFalse(ink_personal.has_han_pair('山𠮷'))
            self.assertTrue(ink_personal.has_han_pair('风月'))
        self.extend.assert_not_called()
        self.mini.assert_not_called()

    def test_supplementary_han_wrap_and_line_spacing_follow_generated_tiles_only(self):
        from handwriting.render import hand_layout
        from handwriting.render import ink_lines
        import random
        row = ink_lines.Observation('山月', (1.,1.), (0.,0.), (.2,), (0,))
        line = ink_lines.LineModel(profiles.current,[row])
        _,style = self.run_ink('𠮷𠮷')
        positions = [(0,0,80),(1,90,170)]
        with ink_lines.use(line):
            self.assertFalse(ink_lines.placements('𠮷𠮷',random.Random(4),1,{}))
            result = ink_lines.placements('𠮷𠮷',random.Random(4),1,style)
            self.assertEqual(set(result),{0,1})
        self.assertEqual(list(hand_layout.line_ranges('𠮷𠮷',positions,110)),[(0,2)])
        self.assertEqual(list(hand_layout.line_ranges('𠮷𠮷',positions,110,style['extended'])),[(0,1),(1,2)])


class Isolation(unittest.TestCase):
    def setUp(self):
        runtime.clear()
        self.addCleanup(runtime.clear)
        self.enterContext(patch.dict(os.environ,INK_R4_EXTENSION='1'))
        self.enterContext(patch.object(ink_release,'VARIANT','mini'))
        self.enterContext(patch.object(refs,'alphabet',return_value=frozenset('山风月')))
        self.enterContext(patch.object(ink_preload,'backend_status',return_value=dict(requested='cpu',reason='')))
        self.rev = self.enterContext(patch.object(runtime,'revision',return_value='V1'))
        self.enterContext(patch.object(runtime,'source',return_value='file'))
        self.enterContext(patch.object(runtime,'glyph',return_value=np.ones((96,96),'u1')))
        self.make = self.enterContext(patch.object(reference,'build',return_value=object()))
        self.model = Mock()
        self.model.predict.side_effect = lambda a,h,batch:np.full((len(a),384,384),181,'u1')
        self.fetch = self.enterContext(patch.object(runtime,'_engine',return_value=self.model))
        self.data = self.enterContext(patch.object(refs,'load',return_value=('digest',{'山':object()})))

    def draw(self,path='one',mode='inkr4-ipad',text='瞭'):
        return runtime.images(path,mode,text,1)

    def test_hits_and_non_han_rejected_again_by_runtime(self):
        self.assertEqual(self.draw(text='山月☁'),{})
        with patch.dict(os.environ,INK_R4_EXTENSION='0'):
            self.assertEqual(self.draw(),{})
        self.fetch.assert_not_called()
        self.data.assert_not_called()

    def test_cache_is_bound_to_path_modality_digest_and_weights(self):
        first = self.draw()['瞭']
        self.assertIs(first,self.draw()['瞭'])
        self.assertFalse(first.flags.writeable)
        self.assertEqual(self.model.predict.call_count,1)
        self.assertEqual(self.model.predict.call_args.kwargs['batch'],1)
        self.draw('two')
        self.draw('two','inkr4-photo')
        self.data.return_value = 'replacement',{'山':object()}
        self.draw('two','inkr4-photo')
        self.rev.return_value = 'V2'
        self.draw('two','inkr4-photo')
        self.assertEqual(self.model.describe.call_count,5)
        self.assertEqual(self.model.predict.call_count,5)

    def test_invalid_profile_is_not_treated_as_an_optional_model_failure(self):
        self.data.side_effect = ValueError('参考校验失败')
        with self.assertRaisesRegex(ValueError,'校验'):
            self.draw()
        self.model.predict.assert_not_called()

    def test_incomplete_package_retries_after_repair(self):
        self.rev.side_effect = FileNotFoundError('未安装')
        with self.assertRaisesRegex(runtime.Unavailable,'未安装'):
            self.draw()
        self.fetch.assert_not_called()
        self.rev.side_effect = ['v1','v2']
        with self.assertRaisesRegex(runtime.Unavailable,'发生变化'):
            self.draw()
        self.assertFalse(runtime._cache)
        self.rev.side_effect = None
        self.assertIn('瞭',self.draw())
        self.assertEqual(self.model.predict.call_count,2)

    def test_unreadable_glyph_does_not_drop_other_predictions(self):
        def read(c):
            if c=='喆':
                raise ValueError('空字形')
            return np.ones((96,96),'u1')
        with patch.object(runtime,'glyph',side_effect=read),self.assertLogs(runtime.LOG,level='WARNING'):
            out = self.draw(text='瞭喆玥')
        self.assertEqual(list(out),['瞭','玥'])
        self.assertTrue(all(m.base is None for m in out.values()))
        self.assertEqual(list(self.draw(text='喆瞭玥')),['喆','瞭','玥'])
        self.assertEqual(self.model.predict.call_count,2)

    def test_one_failed_ink_shape_does_not_drop_the_rest_of_the_page(self):
        def render(a,h,batch):
            if (a[:,0,0]==3).any():
                raise ValueError('扩展结果为空')
            return np.full((len(a),384,384),180,'u1')
        self.model.predict.side_effect = render
        def src(c):
            return np.full((96,96),3 if c=='瞭' else 2,'u1')
        with patch.object(runtime,'glyph',side_effect=src),self.assertLogs(runtime.LOG,level='WARNING'):
            out = self.draw(text='玥瞭喆')
        self.assertEqual(list(out),['玥','喆'])
        self.assertEqual(set(runtime._cache),set(out))
        self.assertEqual(list(self.draw(text='玥瞭喆')),['玥','瞭','喆'])
        self.assertIs(self.draw(text='喆')['喆'],out['喆'])

    def test_blank_or_invalid_mask_is_retried_instead_of_cached(self):
        for bad in (np.zeros((384,384),'u1'),np.ones((384,384),'f'),np.ones((96,96),'u1')):
            self.model.predict.side_effect = lambda *args,**kw:[bad]
            with self.assertLogs(runtime.LOG,level='WARNING'):
                self.assertEqual(self.draw(),{})
            self.assertFalse(runtime._cache)
        self.model.predict.side_effect = lambda *args,**kw:[np.full((384,384),200,'u1')]
        self.assertIn('瞭',self.draw())

    def test_same_target_is_not_used_even_with_damaged_reference(self):
        self.data.return_value = 'digest',{'瞭':object()}
        with self.assertRaisesRegex(ValueError,'同字'):
            self.draw()
        self.fetch.assert_not_called()

    def test_cuda_failure_retries_cpu_without_switching_mini(self):
        with patch.object(ink_preload,'backend_status',return_value=dict(requested='cuda',reason='')), \
              patch.object(ink_preload,'configure') as configure,self.assertLogs('handwriting.ink_extension.runtime',level='WARNING'):
            self.fetch.side_effect = [RuntimeError('unavailable'),self.model]
            self.draw()
        configure.assert_not_called()
        self.assertEqual([c.args[-1] for c in self.fetch.call_args_list],['cuda','cpu'])


@unittest.skipUnless(ink_release.PINNED is None and (MODEL/'weights.pt').is_file() and
                     (ink_release.store_for('mini')/'files.json').is_file(),
                     'Full studio with the optional local weights')
class StudioPreview(unittest.TestCase):
    def test_hint_real_mini_profile_in_offscreen_studio(self):
        self.enterContext(patch.dict(os.environ,QT_QPA_PLATFORM='offscreen',INK_R4_EXTENSION='1'))
        from handwriting.assistant import ink_ai
        from handwriting.render import ink_modes
        from handwriting.capture import ink_recorder
        from handwriting.ui import studio
        tmp = Path(self.enterContext(TemporaryDirectory()))
        initial = profiles.current
        self.addCleanup(ink_preload.switch_variant,ink_release.VARIANT)
        self.addCleanup(profiles.activate,initial)
        self.enterContext(patch.object(ink_ai,'SETTINGS',tmp/'private/ai.json'))
        # Another offscreen window may have started warming the real profile.
        # Let this window select its own temporary profile and its true route.
        ink_preload._shutdown()
        self.addCleanup(ink_preload._shutdown)
        self.enterContext(patch.object(ink_recorder,'addresses',return_value=[('127.0.0.1','测试')]))
        registry = profiles.Registry(tmp)
        self.enterContext(patch.object(profiles,'registry',registry))
        profiles.activate(registry.get())
        ink_preload.switch_variant('mini')
        sample = {c:glyph(c) for c in '日月山水风春秋冬'}
        refs.save(profiles.current.models/'r4-mini','inkr4-photo',sample,'test')
        ink_modes.select('inkr4-photo',variant='mini')
        app = studio.QApplication.instance() or studio.QApplication([])
        window = studio.Studio()
        self.addCleanup(window.close)
        window.launch = lambda title,job,done,error:done(job(lambda msg:None,lambda:None))
        window.author_lines.setChecked(False)
        window.paper.setCurrentIndex(1)
        window.test_text.setPlainText('山瞭喆瞭月')
        window.preview()
        self.assertIsNotNone(window.preview_image,window.gallery_hint.text())
        self.assertIn('缺字推理 2 种（瞭、喆）',window.gallery_hint.text())
        self.assertEqual(ink_preload.backend_status()['release'],'IM-S1-R4-Mini')
        original = np.array(window.preview_image)
        broken = tmp/'extension'
        broken.mkdir()
        with patch.object(runtime,'MODEL',broken):
            for state in ('未安装','校验失败'):
                if state=='校验失败':
                    (broken/'model.json').write_bytes((MODEL/'model.json').read_bytes())
                    (broken/'weights.pt').write_bytes(b'incomplete')
                with self.assertLogs('handwriting.render.ink_personal',level='WARNING') as log:
                    window.preview()
                self.assertIn(state,log.output[-1])
                self.assertIn('字体回退 2 种（瞭、喆）',window.gallery_hint.text())
                self.assertNotIn('缺字推理',window.gallery_hint.text())
                self.assertFalse(np.array_equal(original,np.asarray(window.preview_image)))
                self.assertFalse(runtime._cache)
            (broken/'weights.pt').write_bytes((MODEL/'weights.pt').read_bytes())
            window.preview()
            self.assertIn('缺字推理 2 种（瞭、喆）',window.gallery_hint.text())
            np.testing.assert_array_equal(original,np.asarray(window.preview_image))
        window.test_text.setPlainText('春风')
        with patch.object(runtime,'images',side_effect=AssertionError):
            window.preview()
        self.assertNotIn('缺字推理',window.gallery_hint.text())
        self.assertNotIn('字体回退',window.gallery_hint.text())
        from handwriting.render import ink_lines
        row = ink_lines.Observation('山月', (1.,1.), (0.,0.), (.2,), (0,))
        line = ink_lines.LineModel(profiles.current,[row])
        window.author_lines.setChecked(True)
        window.test_text.setPlainText('𠮷山')
        with patch.object(ink_lines,'fit',return_value=(line,[])):
            window.preview()
        self.assertIn('作者行模式',window.gallery_hint.text())
        self.assertIn('缺字推理 1 种（𠮷）',window.gallery_hint.text())
        cursor=window.test_text.textCursor()
        cursor.setPosition(0)
        cursor.setPosition(2,studio.QTextCursor.MoveMode.KeepAnchor)
        window.test_text.setTextCursor(cursor)
        window.char_controls[0].setValue(120)
        window.apply_char_style()
        self.assertIn('选区 1 个字符',window.gallery_hint.text())
        self.assertEqual([a['size'] for a in window.selected_char_styles('𠮷山')],[1.2,1.])
        window.clear_char_style()
        self.assertIn('选区 1 个字符',window.gallery_hint.text())
        self.assertEqual([a['size'] for a in window.selected_char_styles('𠮷山')],[1.,1.])
        app.processEvents()


class Content(unittest.TestCase):
    def test_corrupt_package_rejected_before_loading(self):
        from handwriting.ink_extension.engine import Engine,VERSION
        with TemporaryDirectory() as folder:
            d = Path(folder)
            (d/'model.json').write_text(json.dumps(dict(schema=VERSION,sha256='0'*64)),'utf8')
            (d/'weights.pt').write_bytes(b'incomplete')
            with patch('handwriting.ink_extension.engine.load_weights',side_effect=AssertionError), \
                  self.assertRaisesRegex(ValueError,'校验'):
                Engine.open(d)
            (d/'model.json').write_bytes(b'[]')
            with self.assertRaisesRegex(ValueError,'校验'):
                Engine.open(d)

    def test_cuda_not_installed(self):
        from handwriting.ink_extension.engine import Engine
        with patch('torch.cuda.is_available',return_value=False),self.assertRaisesRegex(RuntimeError,'CUDA'):
            Engine({},'cuda')

    def test_unlabelled_input_and_empty_input(self):
        with TemporaryDirectory() as folder:
            p = Path(folder)/'input.png'
            a = Image.new('RGBA',(84,96),(255,255,255,0))
            a.save(p)
            with self.assertRaises(ValueError):
                bitmap(p)
            ImageDraw.Draw(a).rectangle((15,12,68,80),outline='black',width=4)
            a.save(p)
            v = bitmap(p)
            self.assertEqual(v.shape,(96,96))
            self.assertGreater(v.max(),200)
        self.assertTrue(all(is_han(c) for c in '〇啰喆𠮷龍'))
        self.assertFalse(any(is_han(c) for c in 'A1，☁！😀'))
        self.assertFalse(is_han('两个'))

    def test_reference_exclusion_and_breaks(self):
        v = np.array([[0,0,1,.1],[0,18,-1,.3],[20,0,1,.2],[20,18,-1,.4]],'f')
        r = reference.build({'山':v,'月':None},'ipad',excluded='月')
        self.assertEqual(r.source_count,1)
        self.assertFalse(r.masks[0,:,18:30].any())
        with self.assertRaises(ValueError):
            reference.build({'山':v},'ipad',excluded='山')

    @unittest.skipUnless((MODEL/'weights.pt').is_file(),'optional local weights')
    def test_actual_cpu_image_only_reproduction(self):
        import torch
        from handwriting.ink_extension.engine import Engine,fit_ink
        before = torch.get_num_threads()
        state = torch.get_rng_state()
        net = Engine.open()
        ref = reference.build({'山':glyph('山'),'日':glyph('日'),'风':glyph('风'),'光':glyph('光')},'photo')
        z = net.describe(ref)
        a = np.stack([glyph(c) for c in '喆瞭'])
        x = net.predict(a,z)
        y = net.predict(a[::-1].copy(),z)
        self.assertTrue(np.array_equal(x,y[::-1]))
        self.assertEqual(x.shape,(2,384,384))
        self.assertTrue(torch.equal(state,torch.get_rng_state()))
        self.assertEqual(before,torch.get_num_threads())
        for im in x:
            self.assertTrue(292<=max(cv2.boundingRect((im>64).astype('u1'))[2:])<=308)
            self.assertFalse(im[:14].any())
        with self.assertRaises(ValueError):
            fit_ink(np.zeros((192,192),'u1'))


if __name__=='__main__':
    unittest.main()
