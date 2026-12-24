# SPDX-License-Identifier: AGPL-3.0-only
"""Offline regressions for DeepSeek integration, note segmentation and photographic layout."""
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import cv2
import numpy as np
from PIL import Image, ImageDraw

from handwriting.assistant import ink_ai as ai
from handwriting.assistant import ink_blanks as blanks
from handwriting.assistant import ink_grid as grid
from handwriting.assistant import ink_paper as paper
from handwriting.assistant import ink_photo as photo
from handwriting.assistant import ink_tools as tools
from handwriting.capture import note_align as align
from handwriting.capture import note_bands as bands
from handwriting.capture import note_context
from handwriting.capture import note_drill
from handwriting.capture import note_extract as ne
from handwriting.capture import note_fine
from handwriting.capture import note_proof
from handwriting.capture import note_review


def noop(*args):
    pass


class FlashClient(unittest.TestCase):
    def test_one_batch_flash_read_never_changes_default_or_applies_to_later_drops(self):
        os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
        from PySide6.QtWidgets import QApplication
        from handwriting.ui import studio
        app=QApplication.instance() or QApplication([])
        config=ai.Config(ai.DEEPSEEK,ai.FLASH,vision=True,key='example')
        with (patch('handwriting.render.ink_preload.selection'),patch('handwriting.ui.ink_tablet.TabletPanel.bind',lambda *a:None),
              patch.object(ai.Config,'load',return_value=config),patch.object(ai.Config,'save') as save,
              patch.object(studio.training,'analyse') as analyse,patch.object(ai,'ask') as ask):
            w=studio.Studio()
            self.addCleanup(w.close)
            self.assertFalse(w.flash_import.isHidden())
            self.assertTrue(w.note_mode.isHidden())
            def launch(title,job,done):
                done(job(noop,noop))
            with patch.object(w,'launch',launch),patch.object(w,'review_samples'), \
                    patch.object(studio.QFileDialog,'getOpenFileNames',side_effect=[(['a.jpg','b.jpg'],''),([], '')]) as chooser:
                w.flash_import.click()
                self.assertIn('DeepSeek',chooser.call_args.args[1])
                w.flash_import.click()
                w.drop.dropped.emit(['c.jpg'])
            self.assertEqual([(call.args[0].name,call.args[1].assist,call.kwargs['fine'])
                              for call in analyse.call_args_list],
                             [('a.jpg',True,True),('b.jpg',True,True),('c.jpg',False,False)])
            self.assertTrue(all(call.kwargs.get('access') for call in analyse.call_args_list))
            self.assertFalse(w.training_queue or w.config.assist or w.assist.isChecked())
            save.assert_not_called()
            ask.assert_not_called()
            w.close()
            app.processEvents()

    def test_quick_action_requires_verified_official_settings(self):
        from handwriting.ui import studio
        from types import SimpleNamespace
        for config in (ai.Config(),ai.Config('https://other.example',ai.FLASH,vision=True)):
            w=SimpleNamespace(running=False,config=config,training_queue=[])
            studio.Studio.enqueue(w,['unconfirmed.jpg'],flash_once=True)
            self.assertFalse(w.training_queue)

    def test_official_opt_in_and_default_fine_mode(self):
        os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
        from PySide6.QtWidgets import QApplication
        from handwriting.ui import studio
        app=QApplication.instance() or QApplication([])
        old=ai.Config(ai.DEEPSEEK,ai.FLASH,key='saved-example')
        with (patch('handwriting.render.ink_preload.selection'),patch('handwriting.ui.ink_tablet.TabletPanel.bind',lambda *a:None),
              patch.object(ai.Config,'load',return_value=old),patch.object(ai.Config,'save'),
              patch.dict(os.environ,DEEPSEEK_API='official-example')):
            window=studio.Studio()
            self.addCleanup(window.close)
            self.assertEqual(window.draft().key,'saved-example')
            window.use_deepseek()
            self.assertEqual(window.draft().key,'')
            self.assertEqual(window.draft().api_key(),'official-example')
            self.assertFalse(window.draft().assist)
            window.commit_config(ai.Config(ai.DEEPSEEK,ai.FLASH,vision=True,assist=True))
            self.assertTrue(window.note_mode.isEnabled())
            self.assertTrue(window.note_mode.currentData())
            self.assertNotIn('official-example',window.key.text())
            window.note_mode.setCurrentIndex(0)
            window.refresh()
            self.assertFalse(window.note_mode.currentData())
            window.close()
            app.processEvents()

    def test_endpoint_and_environment_binding(self):
        with patch.dict(os.environ,DEEPSEEK_API='environment-token'):
            self.assertEqual(ai.Config(ai.DEEPSEEK,ai.FLASH).url(),'https://api.deepseek.com/v1/chat/completions')
            for suffix in ('','/','/v1','/v1/','/chat/completions','/v1/chat/completions'):
                self.assertEqual(ai.Config(ai.DEEPSEEK+suffix,ai.FLASH).api_key(),'environment-token')
            for endpoint in ('https://example.net',ai.DEEPSEEK+'.example.net',ai.DEEPSEEK+'/other'):
                self.assertEqual(ai.Config(endpoint,ai.FLASH).api_key(),'')
            self.assertEqual(ai.Config(model='other').api_key(),'')
            with tempfile.TemporaryDirectory() as folder, patch.object(ai,'SETTINGS',Path(folder)/'ai.json'):
                ai.Config(ai.DEEPSEEK,ai.FLASH,vision=True).save()
                self.assertNotIn('environment-token',ai.SETTINGS.read_text('utf8'))
                self.assertEqual(ai.Config.load().key,'')
                self.assertEqual(ai.Config.load().api_key(),'environment-token')
        self.assertIsNone(ai.NoRedirect().redirect_request(None,None,307,'',{},'https://example.net'))

    @staticmethod
    def reply(finish='stop'):
        result={'message':{'content':'{"answer":"通过"}'},'finish_reason':finish}
        return io.BytesIO(json.dumps({'choices':[result]}).encode())

    def test_official_json_vision_and_retry(self):
        msgs=[{'role':'system','content':'只输出 JSON'},ai.message('读图',[Image.new('L',(45,20))])]
        with patch.object(ai.request,'build_opener') as opener, patch.object(ai.time,'sleep') as sleep:
            service=opener.return_value.open
            service.side_effect=[HTTPError(ai.DEEPSEEK,429,'limit',None,None),self.reply()]
            answer=ai.ask(ai.Config(ai.DEEPSEEK,ai.FLASH,key='mock-key'),msgs,2400)
            self.assertEqual(ai.json_answer(answer),{'answer':'通过'})
            self.assertEqual(service.call_count,2)
            sleep.assert_called_once_with(1)
            req=service.call_args.args[0]
            payload=json.loads(req.data)
            self.assertEqual(payload['model'],'deepseek-flash')
            self.assertEqual(payload['thinking'],{'type':'disabled'})
            self.assertEqual(payload['response_format'],{'type':'json_object'})
            self.assertEqual(payload['temperature'],0)
            self.assertEqual(payload['max_tokens'],2400)
            self.assertTrue(payload['messages'][1]['content'][1]['image_url']['url'].startswith('data:image/jpeg'))
            self.assertNotIn('mock-key',str(payload))

    def test_compatible_provider_receives_no_custom_flags(self):
        with patch.object(ai.request,'build_opener') as opener:
            service=opener.return_value.open
            service.return_value=self.reply()
            ai.ask(ai.Config('https://example.net','alternate',key='mock-key'),[ai.message('普通问答')])
            payload=json.loads(service.call_args.args[0].data)
            self.assertFalse({'thinking','response_format'} & payload.keys())

    def test_reject_truncated_or_ambiguous_actions(self):
        with patch.object(ai.request,'build_opener') as opener:
            opener.return_value.open.return_value=self.reply('length')
            with self.assertRaisesRegex(ValueError,'截断'):
                ai.ask(ai.Config(ai.DEEPSEEK,ai.FLASH,key='mock-key'),[ai.message('读图')])
        for value in (None,[],4,'{"a":','[{"a":1}]','{}{}','{"a":0}, {"b":1}'):
            with self.assertRaises(ValueError):
                ai.json_answer(value)
        self.assertEqual(ai.json_answer('说明\n{"a":1}'),{'a':1})

    def test_context_and_missing_key_fail_locally(self):
        with patch.object(ai.request,'build_opener') as opener, patch.dict(os.environ,DEEPSEEK_API=''):
            with self.assertRaisesRegex(ValueError,'上下文'):
                ai.ask(ai.Config(ai.DEEPSEEK,ai.FLASH,key='mock-key',context=4096),[ai.message('长'*2200)])
            with self.assertRaisesRegex(ValueError,'DEEPSEEK_API'):
                ai.ask(ai.Config(ai.DEEPSEEK,ai.FLASH),[ai.message('读图')])
            opener.assert_not_called()


class ExactContent(unittest.TestCase):
    def test_number_recheck_keeps_anchors_and_real_duplicate_numbers(self):
        def check(*replies):
            replies=iter(replies)
            def query(*_):
                values=next(replies)
                if values is None:
                    raise ValueError('无法复核')
                return dict(pairs=[[i,n] for i,n in enumerate(values,1)])
            with patch.object(blanks,'references',return_value=['wide']):
                return blanks.check_numbers(None,[None]*3,None,['narrow'],query)
        self.assertEqual(check([4,None,6],[4,5,6]),{4:1,5:2,6:3})
        for alt in ([6,5,4],[4,4,6],[4,None,6],None):
            self.assertEqual(check([4,None,6],alt),{4:1,6:3})
        self.assertEqual(check([56,56,57],[56,56,57]),{57:3})
        self.assertEqual(check([56,56,57],[55,56,57],[56,56,57]),{57:3})
        self.assertEqual(check([56,56,57],[55,56,57],[55,56,57]),{55:1,56:2,57:3})
        self.assertEqual(check([None]*3),{})

    def test_reordered_small_print_can_detect_and_adjudicate_a_plausible_swap(self):
        from types import SimpleNamespace
        self.assertEqual(blanks._exchanges({10:9,11:10},{11:9}),[(11,10)])
        self.assertEqual(blanks._exchanges({10:9,11:10},{12:9}),[])
        curves=[(n,n) for n in range(4)]
        surface=SimpleNamespace(font=lambda x,y:12,scale=1.)
        def ref(image,group,surface,*,wide=False):
            return [('context' if wide else 'shuffled',[c[0] for c in group])]
        def check(final):
            stages=[]
            def query(prompt,stage,board):
                kind,order=board
                stages.append(kind)
                numbers={'first':[7,9,8,10],'shuffled':[7,8,9,10],'context':final}[kind]
                if not numbers:
                    raise ValueError('复核失败')
                return dict(pairs=[[i,numbers[k]] for i,k in enumerate(order,1)])
            with patch.object(blanks,'references',side_effect=ref):
                actual=blanks.check_numbers(None,curves,surface,[('first',list(range(4)))],query)
                self.assertEqual(stages,['first','shuffled','context'])
                return actual
        self.assertEqual(check([7,8,9,10]),{7:1,8:2,9:3,10:4})
        self.assertEqual(check([7,9,8,10]),{7:1,9:2,8:3,10:4})
        self.assertEqual(check([7,None,9,10]),{7:1,10:4})
        self.assertEqual(check(None),{7:1,10:4})

    def test_ambiguous_printed_ids_must_be_manually_linked(self):
        def read(*_):
            return {'pairs':[[1,9],[2,12],[3,9],[4,13],[4,18],[5,None],[6,True],[8,15]]}
        mapping=blanks.read_numbers([None],6,read)
        self.assertEqual(mapping,{12:2})
        for item in ({'number':9},{'number':12,'line':1}):
            with self.assertRaises(ValueError):
                blanks.resolve([dict(text='例子',**item)],mapping)
        rows=[{'number':'（12）','text':'v₂ + 10²'}]
        result=blanks.resolve(rows,mapping)
        self.assertEqual(result[0]['text'],rows[0]['text'])
        self.assertEqual(result[0]['line'],2)
        self.assertNotIn('line',rows[0])

    def test_copy_questions_and_attachment(self):
        body='(1) (a, b)\n2、v₂ ≥ 3\n3.纸面  光照\n（4）：保留  2  个空格'
        rows=tools._numbered(body)
        self.assertEqual([r['text'] for r in rows],['(a, b)','v₂ ≥ 3','纸面  光照','保留  2  个空格'])
        self.assertFalse(tools._numbered('2.71828\n2026-07-01'))
        mapping={2:1,4:2,1:3,3:4}
        box=tools.Toolbox([],question='填空\n'+body)
        self.assertEqual(box._copyable(mapping,4),rows)
        self.assertFalse(box._copyable({1:2,3:1},2))
        box.sources[1]=body
        self.assertFalse(box._copyable(mapping,4))
        box.original=[]
        self.assertEqual(box._copyable(mapping,4),rows)
        box.sources[1]=body+'\n附加说明'
        self.assertFalse(box._copyable(mapping,4))
        box.sources[1]=body.replace('（4）','（3）')
        self.assertFalse(box._copyable(mapping,4))

    def test_copy_requires_already_read_text(self):
        text='甲  乙\n\n丙 x²₃\n丁'
        box=tools.Toolbox([],question='照抄原文如下：\n'+text)
        self.assertEqual(box._source({'source':'original','zone':1}),dict(text=text,zone=1))
        for req in ({'source':2},{'source':[]},{'source':False},{'source':'original','text':'a'}):
            with self.assertRaises(ValueError):
                box._source(req)
        box.sources[2]=text
        self.assertEqual(box._source({'source':2}),{'text':text})

    def test_multi_page_copy_requires_disjoint_numbering_and_a_unique_source(self):
        body='(8) 苹果\n(7) x₃ ≤ n²\n(9) 12\n(10) 水  平'
        box=tools.Toolbox([],question='根据印刷编号原样填写全部答案。\n'+body)
        first=(1,1,b'a')
        second=(1,2,b'b')
        left,right={7:2,8:1},{9:2,10:1}
        box.mappings[first]=(2,left)
        self.assertFalse(box._copyable(left,2,key=first))
        for other in ((3,right),(2,{8:1,10:2}),(2,{}),(2,{9:1,10:1}),(2,{10:3})):
            box.mappings[second]=other
            self.assertFalse(box._copyable(left,2,key=first))
        box.mappings[second]=(2,right)
        self.assertEqual(box._answers('copy',left,2,key=first),
                         [dict(number=8,line=1,text='苹果'),dict(number=7,line=2,text='x₃ ≤ n²')])
        self.assertEqual(box._answers([dict(line=1,text='水平')],right,2,key=second)[0]['text'],'水  平')
        self.assertFalse(box._copyable(left,2,key=(1,1,b'modified')))
        box.sources[3]='(7) 另一版\n(8) 标注'
        self.assertFalse(box._copyable(left,2,key=first))
        box.sources.clear()
        box.literal=False
        self.assertFalse(box._copyable(left,2,key=first))

    def test_one_blurred_number_preserves_other_pages_but_needs_explicit_review(self):
        body='(8) 苹果\n(7) x₃ ≤ n²\n(9) 12\n(10) 水  平'
        box=tools.Toolbox([],question='请原样填写各页全部答案。\n'+body)
        first,second=(1,1,b'a'),(2,1,b'b')
        left,right={7:2,8:1},{10:2}
        box.mappings={first:(2,left),second:(2,right)}
        verified=box._answers('copy',left,2,key=first)
        self.assertEqual([(r['line'],r['text']) for r in verified],[(1,'苹果'),(2,'x₃ ≤ n²')])
        manual=[dict(line=2,text='水平'),dict(line=1,text='21')]
        self.assertEqual(box._answers(manual[:1],right,2,key=second)[0]['text'],'水  平')
        self.assertEqual(box._answers(manual[1:],right,2,key=second),manual[1:])
        with self.assertRaisesRegex(ValueError,'不一致'):
            box._answers(manual,right,2,key=second)
        self.assertFalse(box._copyable(right,2,key=second))
        with self.assertRaisesRegex(ValueError,'文件2第1页仅 L1'):
            box._answers('copy',right,2,key=second)
        for hint in ([1,9],{'line':True,'number':9},{'line':1,'number':8},{'line':2,'number':9}):
            with self.assertRaisesRegex(ValueError,'confirm'):
                box._answers('copy',right,2,key=second,confirm=hint)
        link={'line':1,'number':9}
        rows=box._answers('copy',right,2,key=second,confirm=link)
        self.assertEqual([(r['line'],r['text']) for r in rows],[(1,'12'),(2,'水  平')])
        self.assertEqual(box.mappings[second],(2,{10:2}))
        with self.assertRaises(ValueError):
            box._answers('copy',right,2,key=(2,1,b'new'),confirm=link)
        box.sources[3]=body
        self.assertEqual(box._answers(manual,right,2,key=second),manual)
        box.sources.clear()
        box.literal=False
        self.assertEqual(box._answers(manual,right,2,key=second),manual)

    def test_single_page_only_a_unique_missing_link_can_be_confirmed(self):
        page=(1,1,b'v1')
        box=tools.Toolbox([],question='原样照抄。\n(7) x\n(8) y\n(9) z')
        for mapping in ({7:1},{7:2,12:1},{7:1,8:1},{}):
            box.mappings={page:(3,mapping)}
            with self.assertRaises(ValueError):
                box._answers('copy',mapping,3,key=page,confirm=dict(line=3,number=9))
        ids={7:2,8:1}
        box.mappings={page:(3,ids)}
        results=box._answers('copy',ids,3,key=page,confirm=dict(line=3,number=9))
        self.assertEqual([item['line'] for item in results],[2,1,3])
        box.original[1]['number']=7
        self.assertIsNone(box._answer_source(ids,3,key=page))

    def test_duplicate_page_preserves_other_pages_and_checks_each_literal_occurrence(self):
        box=tools.Toolbox([],question='逐字填写所有页。\n(1) O(n²)\n(2) x  y\n(3) A₃\n(3) D\n(4) 4')
        first,second=(1,1,b'a'),(2,1,b'b')
        left,right={1:2,2:1},{4:2}
        box.mappings={first:(2,left),second:(3,right)}
        self.assertEqual([r['text'] for r in box._answers('copy',left,2,key=first)],['O(n²)','x  y'])
        with self.assertRaisesRegex(ValueError,'重号'):
            box._answers('copy',right,3,key=second)
        with self.assertRaisesRegex(ValueError,'confirm'):
            box._answers('copy',right,3,key=second,confirm={'line':1,'number':3})
        with self.assertRaisesRegex(ValueError,'唯一'):
            box._answers([dict(number=3,text='D')],right,3,key=second)
        manual=[dict(line=1,text='D'),dict(line='L3',text='A₃'),dict(number=4,text='四')]
        actual=box._answers(manual,right,3,key=second)
        self.assertEqual([r['text'] for r in actual],['D','A₃','4'])
        for wrong in ('D','A3',None):
            with self.assertRaisesRegex(ValueError,'重号'):
                box._answers([manual[0],dict(line=3,text=wrong),manual[2]],right,3,key=second)
        # Two obscured but actually distinct numbers cannot be labeled as repeats.
        box.original[2]['number']=5
        self.assertIsNone(box._answer_source(left,2,key=first))
        self.assertEqual(box.mappings[second],(3,right))

    def test_incomplete_inspection_locks_verified_text_only_and_does_not_enable_copy(self):
        body='(7) a\n(8) O(n²)\n(9) O(n log₂ n)\n(10) 水  平\n(11) y\n(12) z'
        page=(1,1,b'v1')
        box=tools.Toolbox([],question='按印刷空号原样填写。\n'+body)
        ids={8:1,9:3}
        box.mappings={page:(3,ids)}
        proposed=[dict(line=1,text='$O(n^2)$'),dict(line=2,text='待核对'),
                  dict(number=9,text=r'$O(n\log_2 n)$',spacing=.9)]
        self.assertIn('6 条编号答案',box._pending_pages())
        self.assertIn('3 个空',box._pending_pages())
        bound=box._answers(proposed,ids,3,key=page)
        self.assertEqual([r['text'] for r in bound],['O(n²)','待核对','O(n log₂ n)'])
        self.assertEqual(bound[-1]['spacing'],.9)
        with self.assertRaises(ValueError):
            box._answers('copy',ids,3,key=page)
        for bad in ({8:1},{22:1},{10:1,11:1},{10:3}):
            box.mappings[(2,1,b'other')]=(2,bad)
            self.assertEqual(box._answers(proposed[:1],ids,3,key=page),proposed[:1])
        box.mappings={page:(3,ids)}
        box.sources[4]=body
        self.assertEqual(box._answers(proposed[:1],ids,3,key=page),proposed[:1])
        box.sources.clear()
        self.assertEqual(box._answers(proposed[:1],ids,3,key=(1,1,b'v2')),proposed[:1])
        for request in ('不要照抄','请改写为算式','将答案转换成 LaTeX'):
            self.assertFalse(tools._literal_request(request+'\n'+body))

    def test_photo_page_number_cannot_silently_duplicate_the_first_page(self):
        image=io.BytesIO()
        Image.new('RGB',(125,186),'white').save(image,'PNG')
        with self.assertRaisesRegex(ValueError,'file'):
            tools.page_image(Path('photo.png'),2,source=image)

    def test_verbatim_number_binding_even_when_model_converts_math(self):
        body='\n(25) O(n log₂ n)\n(26) O(n²)'
        ids={25:2,26:1}
        proposed=[dict(number=26,text='$O(n^2)$',height=26),
                  dict(line='L2',text=r'$O(n\log_2 n)$')]
        box=tools.Toolbox([],question='逐项写入横线，全部保留。'+body)
        copied=box._answers(proposed,ids,2)
        self.assertEqual([r['text'] for r in copied],['O(n²)','O(n log₂ n)'])
        self.assertEqual(copied[0]['height'],26)
        self.assertEqual(proposed[0]['text'],'$O(n^2)$')
        self.assertEqual(box._answers(proposed[:1],ids,2),copied[:1])
        box=tools.Toolbox([],question='以下答案写入并改为 LaTeX。'+body)
        self.assertEqual(box._answers(proposed,ids,2)[1]['text'],proposed[1]['text'])
        box=tools.Toolbox([],question='填在照片上。'+body,preferences=tools.PRESETS['忠实抄写'])
        self.assertEqual(box._answers(proposed,ids,2),copied)
        box=tools.Toolbox([],question='照抄附件。')
        box.sources[2]=body
        self.assertEqual(box._answers(proposed,ids,2),copied)
        box.sources[3]=body
        with self.assertRaises(ValueError):
            box._answers('copy',ids,2)

    def test_no_phantom_export_before_first_draft(self):
        replies=['{"answer":"已经导出 PNG"}','{"answer":"文件已生成"}']
        with patch.object(tools,'ask',side_effect=replies):
            answer,files,plans=tools.agent(ai.Config(),'保存为图片',[],[],noop,noop)
        self.assertFalse(files or plans)
        self.assertIn('没有生成',answer)

    def test_invalid_reply_recovery_and_no_phantom_export(self):
        # Emulate local strokes to keep the conversation loop completely offline.
        def draft(box,tool,args):
            box.drafts.append(args)
            return '草稿编号 1',[]
        responses=['{}{}','{"tool":"made_up","args":{}}',
                   '{"tool":"render","args":{"file":0}}','{"answer":"已经保存"}','{"answer":"保存好了"}']
        with patch.object(tools,'ask',side_effect=responses) as ask,patch.object(tools.Toolbox,'call',draft):
            answer,files,plans=tools.agent(ai.Config(),'请导出',[],[],noop,noop)
        self.assertFalse(files)
        self.assertEqual(len(plans),1)
        self.assertIn('未导出',answer)
        self.assertNotIn('保存好了',answer)
        self.assertEqual(ask.call_count,5)

    def test_direct_finish_short_reply_no_extra_request(self):
        with patch.object(tools,'ask',return_value='{"answer":"可以"}') as ask:
            self.assertEqual(tools.agent(ai.Config(),'问答',[],[],noop,noop)[0],'可以')
            self.assertEqual(ask.call_count,1)

    def test_zoom_and_export_argument_validation(self):
        box=tools.Toolbox([])
        box.pages.append(Image.new('RGB',(1000,1200),'white'))
        _,images=box.call('zoom',{'draft':1,'box':[110,200,100,200]})
        self.assertEqual(images[0].size,(300,720))
        for bounds in ([],[1,1,-10,8],[True,0,120,120],[999,999,2,2]):
            with self.assertRaises(ValueError):
                box.call('zoom',{'draft':1,'box':bounds})
        for fmt,pages in (('png',['1']),('png',[True]),('pdf',[]),(42,[1])):
            with self.assertRaises(ValueError):
                box.call('export_file',dict(format=fmt,pages=pages))

    def test_multi_photo_export_uses_final_draft_order_and_reports_only_saved_reviews(self):
        from dataclasses import replace
        from handwriting import profiles
        from handwriting.assistant.ink_access import Access
        with tempfile.TemporaryDirectory() as temp:
            work=Path(temp).resolve()
            box=tools.Toolbox([],Access(replace(profiles.current,work=work)))
            box.pages=[Image.new('RGB',(i+100,100),'white') for i in (1,2,3)]
            box.reports=[{'review':'被替换'}, {}, {'review':'第 3 张需核对'}]
            with self.assertRaisesRegex(ValueError,'重复'):
                box.call('export_file',{'format':'png','pages':[2,2]})
            self.assertEqual(list(work.iterdir()),[])
            for ext in ('png','jpg'):
                result,_=box.call('export_file',{'format':ext,'pages':[3,2],'path':'ignore'})
                for i,path in zip((3,2),box.outputs[-2:]):
                    self.assertEqual(path.parent,work)
                    self.assertEqual(box.exports[path],(i,))
                    self.assertIn(path.name,result)
                    with Image.open(path) as photo:
                        self.assertEqual(photo.size,(100+i,100))
            self.assertEqual(box.delivery('完成'),'完成\n第 3 张需核对')
            self.assertEqual(len(list(work.iterdir())),4)

    def test_interrupted_batch_keeps_successful_files_and_specific_pending_ids(self):
        from dataclasses import replace
        from handwriting import profiles
        from handwriting.assistant.ink_access import Access
        with tempfile.TemporaryDirectory() as temp:
            work=Path(temp).resolve()
            access=Access(replace(profiles.current,work=work))
            box=tools.Toolbox([],access)
            box.pages=[Image.new('RGB',(64,96))]*3
            original=access.new_file
            def limited(path):
                if box.outputs:
                    raise OSError('disk')
                return original(path)
            with patch.object(access,'new_file',limited):
                msg,_=box.call('export_file',dict(format='png',pages=[3,1,2]))
            self.assertIn('中断',msg)
            self.assertEqual(len(box.outputs),1)
            self.assertEqual(box.unsaved,{1,2})
            self.assertTrue(box.outputs[0].is_file())
            self.assertIn('1、2 未能保存',box.delivery('已处理'))
            box.call('export_file',dict(format='png',pages=[1,2]))
            self.assertEqual(box.delivery('已处理'),'已处理')
            self.assertEqual(len(box.outputs),3)

    def test_repeat_inspection_does_not_increase_budget_without_a_new_page(self):
        def run(file):
            actions=[json.dumps(dict(tool='inspect_page',args={'file':1 if i==0 else file}))
                     for i in range(24)]+['{"answer":"完成"}']
            with patch.object(tools,'ask',side_effect=actions),patch.object(tools.Toolbox,'call',return_value=('数据',[])):
                return tools.agent(ai.Config(),'只检查图片',[],[],noop,noop)[0]
        self.assertEqual(run(2),'完成')
        with self.assertRaisesRegex(ValueError,'24'):
            run(1)


def short_page():
    a=np.full((900,1000),246,'uint8')
    for l,y in ((120,135),(546,222),(351,388)):
        cv2.line(a,(l,y),(l+153,y+9),33,2,cv2.LINE_AA)
    for x in (210,390,570):
        cv2.line(a,(x,546),(x,774),31,2)
    for y in (546,660,774):
        cv2.line(a,(210,y),(570,y),31,2)
    shade=1.-.52*np.exp(-((np.arange(1000)-402)/255)**2)
    return Image.fromarray(np.uint8(a*shade)).convert('RGB')


def ruled_page():
    im=Image.new('RGB',(1000,1320),'#f6f4e9')
    d=ImageDraw.Draw(im)
    for y in range(110,1250,72):
        d.line((65,y,930,y+23),fill='#8a9297',width=2)
    d.rectangle((75,74,850,103),fill='black')
    return im


def row_shapes(text,*_):
    tile=np.zeros((48,34),np.uint8)
    cv2.line(tile,(4,6),(30,40),255,6)
    return [(s,[(i,44*i,5,tile) for i,c in enumerate(s) if not c.isspace()])
            for s in text.split('\n')],None


class CameraGeometry(unittest.TestCase):
    def test_optical_list_mark_and_operator_variants_keep_writer_strokes(self):
        from handwriting.training import latin_model
        comma=np.zeros((96,96),np.uint8)
        cv2.line(comma,(51,65),(44,81),241,3)
        saved=comma.copy()
        mark=latin_model.enumeration_mark(comma)
        np.testing.assert_array_equal(saved,comma)
        y,x=np.nonzero(mark>72)
        self.assertGreater(np.corrcoef(y,x)[0,1],.75)
        self.assertLessEqual(y.max(),75)
        self.assertAlmostEqual(np.sum(mark,dtype=float)/np.sum(comma),1.,delta=.05)
        equal=np.zeros_like(comma)
        equal[44:47,27:71]=equal[60:63,27:71]=254
        short=equal.copy()
        short[44:47,46:]=0
        self.assertGreater(latin_model._small_score('=',equal),latin_model._small_score('=',short))
        plus=np.zeros_like(comma)
        plus[23:71,44:49]=plus[45:50,23:71]=252
        high=plus.copy()
        high[45:50,:]=0
        high[23:71,44:49]=high[30:35,23:71]=252
        self.assertGreater(latin_model._small_score('+',plus),latin_model._small_score('+',high))

    def test_native_softness_uses_only_original_small_print(self):
        gray=np.full((312,740),231,np.uint8)
        for y in range(18,300,21):
            cv2.putText(gray,'ABC 010 129 f(x) '*5,(24,y),cv2.FONT_HERSHEY_SIMPLEX,.42,43,1)
        sharp=photo.Photo(Image.fromarray(gray))
        soft=photo.Photo(Image.fromarray(cv2.GaussianBlur(gray,(5,5),.95)))
        self.assertLess(sharp._native_blur(322,140),.05)
        self.assertGreater(soft._native_blur(322,140),.55)
        defocused=photo.Photo(Image.fromarray(cv2.GaussianBlur(gray,(7,7),1.3)))
        self.assertGreater(defocused._native_blur(322,140),soft._native_blur(322,140))
        before=soft._native_blur(322,140)
        soft.rgb[:]=0
        self.assertEqual(soft._native_blur(322,140),before)
        flat=photo.Photo(Image.new('L',(740,350),170))
        self.assertEqual(flat._native_blur(300,130),0)
        large=photo.Photo(Image.fromarray(cv2.resize(gray,(1200,580))))
        self.assertEqual(large._native_blur(300,130),0)

    def test_optical_off_and_thin_marks_at_phone_resolution(self):
        mask=np.zeros((20,42),'uint8')
        mask[6:14,21]=255
        depths=[]
        for use in (False,True):
            im=photo.Photo(Image.new('RGB',(740,360),'#e0e0e0'))
            with patch.object(im,'_native_blur',return_value=1.) as blur:
                im.paint((273,106,mask),{'jitter':0,'shadow':0,'optical':use},73)
            self.assertEqual(blur.call_count,int(use))
            depths.append(224-int(im.rgb[115,294,0]))
        self.assertGreater(depths[0],depths[1])
        self.assertGreater(depths[1],depths[0]*.72)

    def test_underresolved_stems_keep_shadow_ratio_without_closing_gaps(self):
        stem=np.zeros((20,30),np.uint8)
        stem[4:16,11]=stem[4:16,18]=124
        gains=[]
        for level in (64,200):
            values=[]
            for explicit in (True,False):
                view=photo.Photo(Image.new('L',(740,348),level))
                options=dict(jitter=0,shadow=0)
                if explicit:
                    options['weight']=.26
                with patch.object(view,'_native_blur',return_value=1.), \
                     patch.object(view,'_optics',return_value=(.38,.9)):
                    view.paint((321,130,stem),options,4)
                values.append(level-int(view.rgb[140,332,0]))
                self.assertEqual(view.rgb[140,336,0],level)
            self.assertGreater(values[1],1.25*values[0])
            gains.append(values[1]/level)
        self.assertLess(abs(gains[1]-gains[0]),.012)
        self.assertEqual(photo.Photo._thin_gain(stem,stem,30),1.)
        self.assertEqual(photo.Photo._thin_gain(stem,np.full_like(stem,222),12),1.)

    def test_optical_digit_selection_preserves_loops_and_natural_width(self):
        from handwriting.training import latin_model
        closed=np.zeros((96,96),'uint8')
        cv2.ellipse(closed,(48,51),(13,23),0,0,360,255,4)
        opened=closed.copy()
        opened[20:43,43:52]=0
        self.assertGreater(latin_model._small_score('0',closed),latin_model._small_score('0',opened))
        np.testing.assert_array_equal(latin_model._small_digit('0',closed),closed)
        slim=np.zeros_like(closed)
        cv2.ellipse(slim,(47,41),(6,12),0,0,360,251,3)
        cv2.line(slim,(53,41),(46,76),251,3)
        saved=slim.copy()
        wider=latin_model._small_digit('9',slim)
        self.assertFalse(np.array_equal(wider,slim))
        self.assertEqual(slim.tobytes(),saved.tobytes())
        np.testing.assert_array_equal(latin_model._small_digit('1',slim),slim)
        np.testing.assert_array_equal(latin_model._small_digit('g',slim),slim)
        old=cv2.boundingRect(np.uint8(slim>72))
        new=cv2.boundingRect(np.uint8(wider>72))
        self.assertGreater(new[2],old[2])
        self.assertLessEqual(new[2],1.26*old[2]+1)
        self.assertAlmostEqual(old[1]+old[3],new[1]+new[3],delta=1)

    def test_small_letters_preserve_the_writer_and_separate_dot_on_i(self):
        from handwriting.training import latin_model
        letter=np.zeros((96,96),np.uint8)
        letter[30:35,49:54]=255
        letter[55:75,46:52]=255
        orig=letter.copy()
        result=latin_model._small_letter('i',letter)
        self.assertTrue(np.array_equal(letter,orig))
        self.assertGreater(np.count_nonzero(result[48:52]),0)
        self.assertEqual(cv2.connectedComponents(np.uint8(result>72))[0],3)
        y=np.where(result>72)[0]
        self.assertEqual((y.min(),y.max()),(30,74))
        for c in ('l','1','!'):
            np.testing.assert_array_equal(latin_model._small_letter(c,letter),orig)
        letter[:]=0
        letter[20:78,44:49]=250
        letter[42:47,36:58]=250
        f=latin_model._small_letter('f',letter)
        self.assertGreater(np.where(f[21]>90)[0].mean(),49.)
        np.testing.assert_array_equal(f[38:],letter[38:])
        letter[:]=0
        letter[27:63,45:49]=247
        letter[34:38,30:64]=247
        cross=latin_model._small_letter('+',letter)
        self.assertGreater(np.where(cross[:,34]>95)[0].mean(),40)
        self.assertTrue((cross[27:63,47]>160).all())

    def test_small_symbols_only_for_photographed_plain_text_answers(self):
        im=short_page()
        curves=blanks.detect(im)
        tile=Image.new('L',(140,75),255)
        samples=[('9023',True,True),('9023',False,False),('春天',True,False),('$x^2$',True,False),
                 ('f(x)',True,True),('n+1',True,True),('file',False,False),('第i行',True,True),
                 ('春、夏',True,True),('春、夏',False,False),('甲*乙',True,True)]
        for text,optical,small in samples:
            with patch.object(tools,'handwriting',return_value=tile) as hand:
                blanks.fill(im,curves,[dict(line=1,text=text)],{'optical':optical},52)
                self.assertEqual(hand.call_args.kwargs['small_symbols'],small)

    def test_short_tail_stays_with_phrase_without_splitting_words(self):
        text='甲乙丙丁戊己庚辛壬癸'+ '甲乙丙丁戊己庚辛壬。'
        (_,cells),=row_shapes(text)[0]
        self.assertEqual(photo.flow_count(text,cells,0,825,flexible=True),20)
        self.assertEqual(photo.flow_count(text,cells,0,825),15)
        self.assertEqual(photo.flow_count(text,cells,3,690),12)
        text='甲乙丙丁戊己庚辛壬癸 abcdefg xyz'
        (_,cells),=row_shapes(text)[0]
        self.assertEqual(photo.flow_count(text,cells,0,805),17)
        text='甲乙丙丁戊己庚辛壬癸甲乙丙丁戊，庚辛壬。'
        (_,cells),=row_shapes(text)[0]
        self.assertEqual(text[photo.flow_count(text,cells,0,825)],'庚')

    def test_graph_vertices_excluded_and_numbered_line_kept(self):
        im=Image.new('L',(1000,810),239)
        d=ImageDraw.Draw(im)
        for x in (240,410):
            d.ellipse((x-20,220,x+20,260),outline=38,width=2)
        d.line((260,240,390,240),fill=35,width=2)
        d.ellipse((220,462,241,483),outline=38,width=2)
        d.line((249,485,390,485),fill=35,width=2)
        lines=blanks.detect(im)
        self.assertEqual(len(lines),1)
        self.assertAlmostEqual(lines[0][-1],485,delta=2)

    def test_shadow_can_hide_one_end_of_a_line(self):
        ink=np.full((660,1000),200,np.uint8)
        ink[220:222,305:387]=181
        ink[220:222,387:492]=158
        found=blanks.detect(Image.fromarray(ink))
        self.assertEqual(len(found),1)
        self.assertLessEqual(abs(found[0][0]-305),2)
        self.assertLessEqual(abs(found[0][1]-491),2)

    def test_shadow_slant_and_table_rejection(self):
        lines=blanks.detect(short_page())
        self.assertEqual(len(lines),3)
        for c,y in zip(lines,(135,222,388)):
            self.assertAlmostEqual(paper.slope(c,sum(c[:2])/2),9/153,delta=.018)
            self.assertAlmostEqual(c[-1],y,delta=2)
            self.assertAlmostEqual(c[1]-c[0],153,delta=5)

    def test_wrap_reuses_all_glyphs_and_skips_existing_ink(self):
        im=ruled_page()
        original=im.tobytes()
        picture=photo.Photo(im)
        self.assertGreaterEqual(len(picture.paper.rules),15)
        string='甲乙丙丁'*12+'\n\n'+'戊己庚辛'*9
        with patch.object(blanks,'measured_lines',side_effect=row_shapes) as measured:
            report=blanks.place_ruled(picture,string,{'jitter':0},9)
            self.assertEqual(measured.call_count,1)
            self.assertEqual(sum(row['glyphs'] for row in report),len(string.replace('\n','')))
            ids=[row['rule'] for row in report]
            self.assertNotIn(1,ids)
            self.assertTrue(any(v-u>1 for u,v in zip(ids,ids[1:])))
            self.assertFalse(any(v['overlap'] for v in report))
            self.assertEqual(im.tobytes(),original)
            self.assertNotEqual(picture.image().tobytes(),original)
            empty=photo.Photo(im)
            with self.assertRaisesRegex(ValueError,'横线数量不足'):
                blanks.place_ruled(empty,'你'*200,{'start':2,'end':2},7)
            self.assertEqual(empty.image().tobytes(),original)

    def test_background_and_shadow_are_preserved(self):
        paper_rgb=np.full((650,1000,3),230,np.uint8)
        paper_rgb[:,:500]=125
        p=photo.Photo(Image.fromarray(paper_rgb))
        patch=np.pad(np.full((54,200),255,'uint8'),12)
        opts={'color':'#275280','jitter':0,'optical':False,'shadow':.16}
        p.paint((388,122,patch),opts,15)
        self.assertTrue(np.all(p.rgb[:95]==paper_rgb[:95]))
        self.assertTrue(np.all(p.rgb[150,465]<p.rgb[150,560]))
        self.assertTrue(np.allclose(p.rgb[150,465]/125,p.rgb[150,560]/230,atol=.015))
        self.assertTrue(np.any(p.rgb[133,440]<paper_rgb[133,440]))
        with self.assertRaisesRegex(ValueError,'重叠'):
            p.paint((388,122,patch),opts,15)
        with self.assertRaisesRegex(ValueError,'裁切'):
            p.paint((0,0,patch[15:]),opts,15)

    def test_safe_long_answer_extension(self):
        im=short_page()
        curves=blanks.detect(im)
        tile=Image.new('L',(570,48),255)
        with patch.object(tools,'handwriting',return_value=tile):
            _,rows=blanks.fill(im,curves,[dict(line=1,text='长答案')],dict(height=21,jitter=0),1)
            self.assertTrue(rows[0]['extended'])
            self.assertEqual(rows[0]['overlap'],0.)
            _,confined=blanks.fill(im,curves,[dict(line=1,text='长答案')],
                                   dict(height=21,jitter=0,extend=False),1)
            self.assertNotIn('extended',confined[0])
            self.assertLess(confined[0]['width'],157)
        with self.assertRaisesRegex(ValueError,'重复'):
            blanks.place_answers(photo.Photo(im),curves,[dict(line=1,text='a')]*2,{},23)

    def test_tight_answer_reuses_padding_without_hiding_real_size_warnings(self):
        im=Image.new('RGB',(1000,520),'white')
        d=ImageDraw.Draw(im)
        d.line((200,185,267,185),fill='black',width=2)
        d.rectangle((269,155,306,184),fill='black')
        curve=(200.,267.,0.,0.,185.)
        for width,too_long in ((424,False),(725,True)):
            tile=Image.new('L',(width,100),255)
            with patch.object(tools,'handwriting',return_value=tile):
                result,rows=blanks.fill(im,[curve],[dict(line=1,text='较长的答案')],
                                        dict(height=24,jitter=0,extend=False),2)
            self.assertEqual('warning' in rows[0],too_long)
            self.assertEqual(rows[0]['overlap'],0)
            self.assertLess(rows[0]['width'],67)
            self.assertNotIn('extended',rows[0])
            area=(269,148,310,190)
            self.assertEqual(result.crop(area).tobytes(),im.crop(area).tobytes())

    def test_zones_stay_inside_page(self):
        im=Image.new('RGB',(1000,1200),'#453527')
        d=ImageDraw.Draw(im)
        d.polygon([(95,155),(864,32),(930,1087),(154,1150)],fill='#fffbee')
        for y in [257,570,868]:
            for x in range(195,810,32):
                d.rectangle((x,y,x+15,y+15),fill='#31281b')
        s=paper.Surface(im)
        self.assertIsNotNone(s.corners)
        self.assertGreaterEqual(len(s.zones()),2)
        for x,y,r,b in s.zones():
            for pt in ((x,y),(r,y),(x,b),(r,b)):
                self.assertGreater(cv2.pointPolygonTest(s.corners.astype('float32'),pt,True),0.)

    def test_no_nonfinite_numbers_in_layout(self):
        for value in [float('nan'),float('inf'),False,{},None]:
            with self.assertRaises(ValueError):
                photo.number({'gap':value},'gap',4,0,10)


class FormRegistration(unittest.TestCase):
    def test_manual_swap_moves_ink_and_blank_without_changing_labels(self):
        os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
        from PySide6.QtWidgets import QApplication,QComboBox,QDialog,QWidget
        from handwriting.training.ink_training import Batch
        from handwriting.ui.ink_widgets import ReviewDialog
        app=QApplication.instance() or QApplication([])
        parent=QWidget()
        left=Image.new('L',(64,64),234)
        right=Image.new('L',(64,64))
        batch=Batch(0,[('天',left,''),('地',right,'空白')],'',{1})
        review=ReviewDialog(parent,batch,'sample.png')
        def select_other(dialog):
            dialog.findChild(QComboBox).setCurrentIndex(1)
            return QDialog.Accepted
        with patch.object(QDialog,'exec',select_other):
            review.review_cell(0)
        self.assertEqual(batch.tiles,[('天',right,'空白'),('地',left,'')])
        self.assertFalse(review.tiles[0].isEnabled())
        self.assertTrue(review.tiles[1].isEnabled())
        self.assertEqual(review.selected(),set())
        review.tiles[1].setChecked(True)
        self.assertEqual(review.selected(),{1})
        review.close()
        parent.close()
        app.processEvents()

    def test_missing_middle_frame_does_not_shift_following_columns(self):
        im=np.full((650,750),250,np.uint8)
        for index in range(12):
            row,col=divmod(index,4)
            if index==5:
                continue
            x,y=95+col*160+row*6,87+row*182
            cv2.rectangle(im,(x-60,y-60),(x+60,y+60),125,2)
        frames=grid.frame_grid(im,3,4,(95,87),(160,182),(120,120))
        self.assertEqual(set(frames),set(range(12))-{5})
        restored=grid.interpolate(frames,3,4)
        self.assertEqual(set(restored),set(range(12)))
        self.assertTrue(np.allclose(restored[5].mean(0),[261,269],atol=4))
        self.assertTrue(np.allclose(restored[6].mean(0),[421,269],atol=4))

    def test_recover_pencil_no_false_blank_and_discard_noise(self):
        a=np.full((135,135),233,'uint8')
        cv2.line(a,(36,32),(60,110),208,4)
        cv2.line(a,(60,110),(85,32),208,4)
        tile,flag=grid.cell_ink(a,55)
        self.assertEqual(flag,'浅墨')
        self.assertGreater(np.count_nonzero(tile>90),150)
        dust=np.uint8(np.random.default_rng(472).normal(192,2,(135,135)))
        dust[28:30,65:67]=73
        self.assertEqual(grid.cell_ink(dust,55)[1],'空白')
        cv2.line(a,(68,0),(82,80),16,4)
        self.assertEqual(grid.cell_ink(a,55)[1],'越界')

    def test_unordered_blind_read_rechecks_only_valid_ids(self):
        ids=[12,7,9,4]
        data={'rows':[[1,'手'],[1,'甲'],[True,'假'],[2,'字'],[0,'无'],[4,'丁'],[5,'序']]}
        self.assertEqual(grid._pairs(data,ids),{7:'字',4:'丁'})
        tiles=[(c,Image.new('L',(32,32),255),'') for c in '春风']
        def query(prompt,stage,board):
            if prompt==grid.READ:
                return {'rows':[[1,'水'],[2,'月']]}
            self.assertEqual(prompt,grid.RECHECK)
            return {'rows':[[1,0],[2,1]]}
        with patch.object(align,'recognize',return_value={}):
            found,_=grid.inspect(tiles,query,noop,noop,'')
        self.assertEqual(found,{1})

    def test_suspect_never_changes_labels_and_keeps_all_on_error(self):
        tiles=[('春',Image.new('L',(40,40),255),'浅墨'),('风',Image.new('L',(40,40)),'空白')]
        def query(*_):
            raise ValueError('服务中断')
        stored=tiles.copy()
        flagged,tip=grid.inspect(tiles,query,noop,noop,'')
        self.assertEqual(flagged,{0,1})
        self.assertEqual(stored,tiles)
        self.assertIn('保留全部本地切分',tip)

    def test_interrupted_form_check_cannot_preselect_unseen_cells_or_lines(self):
        tiles=[(c,Image.new('L',(48,48),202),'') for c in '春雨秋霜']
        tiles.append(('A B C',Image.new('L',(104,48),222),''))
        def interrupted(*_):
            raise ValueError('连接中断')
        self.assertEqual(grid.inspect(tiles,interrupted,noop,noop,'')[0],set(range(5)))
        def before_lines(prompt,*args):
            if prompt!=grid.READ:
                return interrupted()
            import random
            ids=list(range(4))
            random.Random(99).shuffle(ids)
            return {'rows':[[i+1,tiles[j][0]] for i,j in enumerate(ids)]}
        self.assertEqual(grid.inspect(tiles,before_lines,noop,noop,'')[0],{4})

    def test_case_swaps_use_page_scale(self):
        chars='ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'
        tiles=[]
        for c in chars:
            im=Image.new('L',(75,75))
            h=54 if c.isupper() else 32
            ImageDraw.Draw(im).rectangle((13,10,42,10+h),fill=232)
            tiles.append([c,im,''])
        self.assertFalse(grid._case_swaps(tiles))
        a,b=chars.index('S'),chars.index('s')
        tiles[a][1],tiles[b][1]=tiles[b][1],tiles[a][1]
        self.assertEqual(grid._case_swaps(tiles),{a,b})

    def test_reciprocal_error_needs_support_at_both_positions(self):
        tiles=[(s,Image.new('L',(90,90)), '') for s in '春夏秋冬']
        readings={0:'秋',1:'夏',2:'私',3:'夏'}
        self.assertFalse(grid._paired_errors(tiles,readings,{0,1}))
        self.assertEqual(grid._paired_errors(tiles,readings,{0,1},{2:{'春':.8}}),{0,2})
        self.assertEqual(grid._paired_errors(tiles,{0:'秋',2:'春'},{2}),{0,2})
        self.assertFalse(grid._paired_errors(tiles,{0:'秋',2:'春'},set()))

    def test_swap_with_a_dotted_letter_needs_positive_evidence_in_the_other_slot(self):
        stem=Image.new('L',(96,96))
        ImageDraw.Draw(stem).line((48,39,44,82),fill=234,width=4)
        letter=stem.copy()
        ImageDraw.Draw(letter).ellipse((46,22,52,28),fill=239)
        # Use a bracket so the independent |/1/l confusion rule cannot
        # explain a match without the detached dot.
        tiles=[(']',letter,''),('i',stem,'')]
        self.assertEqual(grid._paired_errors(tiles,{0:'i',1:'1'},{0}),{0,1})
        self.assertFalse(grid._paired_errors(tiles,{0:'i',1:'1'},set()))
        self.assertFalse(grid._paired_errors(tiles,{0:'i',1:'i'},{0}))
        self.assertFalse(grid._paired_errors([(']',stem,''),('i',stem,'')],{0:'i',1:'1'},{0}))
        self.assertFalse(grid._paired_errors([(']',letter,''),('i',letter,'')],{0:'i',1:'1'},{0}))
        self.assertEqual(grid._paired_errors([('|',stem,''),('i',stem,'')],{0:'i',1:'1'},{0}),{0,1})


def make_band(chars=2,writer=1):
    ink=np.zeros((85,75*chars),dtype='uint8')
    for x in range(0,ink.shape[1],75):
        cv2.rectangle(ink,(x+14,18),(x+60,70),255,4)
        cv2.line(ink,(x+12,42),(x+59,42),222,3)
    return bands.Band(255-ink,ink,(0,0,ink.shape[1],85),writer,False)


class OrdinaryNotes(unittest.TestCase):
    def test_closeup_keeps_full_stems_and_does_not_join_two_phrases(self):
        for ruled in (True,False):
            image=np.full((240,462),242,np.uint8)
            for x in (62,185,309):
                y=59+round(x*.07)
                cv2.rectangle(image,(x,y),(x+78,y+94),26,5)
                cv2.line(image,(x+4,y+89),(x+72,y+13),26,4)
            if ruled:
                cv2.line(image,(0,180),(461,212),114,2)
            page=ne.prepare(Image.fromarray(image))
            areas=[((20,50,428,198),1)]
            rows=bands.bands(page,areas)
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0].writer,1)
            contours,_=cv2.findContours(np.uint8(rows[0].ink>82),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            boxes=[cv2.boundingRect(c) for c in contours if cv2.contourArea(c)>250]
            self.assertEqual(len(boxes),3)
            self.assertTrue(all(75<=w<102 and 90<=h<122 for _,_,w,h in boxes))
        two=np.full((300,636),246,np.uint8)
        for y in (69,173):
            for x in (63,165,272,372,487):
                cv2.rectangle(two,(x,y),(x+62,y+59),38,4)
        self.assertFalse(bands._phrase(ne.prepare(Image.fromarray(two)),[((20,28,609,255),1)]))

    def test_short_guide_checks_whole_bodies_before_counting_identical_radicals(self):
        band=make_band(2)
        with patch.object(align,'recognize',return_value={}):
            graph=align.Alignment(band,['月月友'],noop)
        self.assertIsNone(graph.phrase_guide())
        graph.local=True
        graph.cuts=[10,37,74,139]
        graph.edges=[(0,1,.46,.34,.8,.15),(0,2,.96,.8,.88,.27),
                     (1,2,.5,.37,.77,.12),(2,3,.96,.82,.83,.23)]
        graph.probs={(0,1):{'月':.86},(1,2):{'月':.87},(0,2):{'朋':.97},(2,3):{'友':.91}}
        graph.pitch=66
        graph.cost[:]=0
        graph.gap_cost[:]=-.27
        self.assertEqual(graph.phrase_guide(),('朋友',[10,74,139]))
        graph.probs[0,2]={'朋':.43}
        self.assertIsNone(graph.phrase_guide())

    def test_short_phrase_correction_must_preserve_confirmed_ink_and_remain_unchecked(self):
        from types import SimpleNamespace
        band=make_band(4)
        calls=[]
        def solve(text,conf):
            pieces=[align.Piece(i*75,(i+1)*75,c,conf,{best:.97},0.,.76,.8,.17)
                    for i,(c,best) in enumerate(zip(text,'春风吹过'))]
            return (0 if text=='春风吹过' else 2),pieces
        graph=SimpleNamespace(local=True,band=band,ink=band.ink,solve=solve,pitch=75,
                              repair_splits=lambda a,**kw:a,phrase_guide=lambda:('春风吹过',[0,75,150,225,300]))
        def ask(prompt,body,im,limit):
            self.assertEqual(prompt,note_context.SHORT)
            self.assertIn('春风吹过',body)
            self.assertNotIn('春风吹过',prompt)
            self.assertGreater(im.height,400)
            return dict(rows=[dict(id=1,text='春风吹过',confidence=96)])
        session=note_fine.Session(ask,calls.append,noop)
        with (patch.object(bands,'bands',return_value=[band]),
              patch.object(note_review,'_read',return_value={0:[('春凤吹过',.88),('春几吹过',.77)]}),
              patch.object(align,'Alignment',return_value=graph)):
            items,_,_=note_review.extract(None,[],session,fine=True)
        self.assertEqual(''.join(g.label for g in items),'春风吹过')
        self.assertFalse(items[1].recommended)
        self.assertIn('凤',items[1].alternatives)
        self.assertEqual(session.calls,1)
        self.assertNotIn('春风吹过',''.join(calls))
        score,old=solve('春凤吹过',.7)
        old[1].probabilities={'凤':.92}
        choice=(score-.7,old,'春凤吹过',.7)
        trial,changes=note_context.phrase(session,[('春凤吹过',.7)],graph,choice,note_review._valid_records)
        self.assertIs(trial,choice)
        self.assertFalse(changes)

    def test_single_and_double_strips_follow_physical_ink_even_if_layout_is_short(self):
        for count in (1,2):
            image=np.full((90*count+22,1180),241,'uint8')
            for j in range(count):
                for x in range(110,930,72):
                    y=51+j*90+round((x-470)*.042)
                    cv2.rectangle(image,(x,y-26),(x+46,y+25),30,4)
                    cv2.line(image,(x,y),(x+45,y),30,4)
            page=ne.prepare(Image.fromarray(image))
            for fine in (True,False):
                rows=bands.bands(page,[((64,0,1050,94),1)],fine=fine)
                self.assertEqual(len(rows),count)
                self.assertEqual(rows[0].writer,1)
                self.assertTrue(all(r.raw.shape[1]>780 for r in rows))
                if count==2:
                    self.assertEqual(rows[1].writer,0)
            self.assertFalse(bands.bands(page,[]))

    def test_blank_rules_and_isolated_dust_are_not_sentence_strips(self):
        a=np.full((204,1200),240,'uint8')
        for y in (80,176):
            cv2.line(a,(40,y),(1150,y+14),102,2)
            cv2.circle(a,(100,y-38),3,48,-1)
        self.assertFalse(bands.bands(ne.prepare(Image.fromarray(a)),[((0,0,1200,204),1)]))

    def test_dash_with_a_stray_dot_keeps_its_physical_position(self):
        band=make_band(5)
        band.ink[:,150:225]=0
        cv2.line(band.ink,(159,49),(214,51),255,6)
        cv2.circle(band.ink,(195,5),2,255,-1)
        with patch.object(align,'recognize',return_value={}):
            graph=align.Alignment(band,['春夏—秋冬'],noop)
        self.assertTrue(graph.dashes)
        _,items=graph.solve('春夏—秋冬',.9)
        self.assertEqual(''.join(p.label for p in items),'春夏—秋冬')
        dash=items[2]
        self.assertLessEqual(dash.left,159)
        self.assertGreater(dash.right,214)
        self.assertGreater(dash.height,.5)
        self.assertFalse((band.ink[:,dash.left:dash.right]==0).all())

    def test_context_keeps_known_positions_and_rejects_unsupported_fluent_rewrites(self):
        from dataclasses import replace
        def make(s):
            return [align.Piece(65*i,65*(i+1),c,.73,{c:.83},0,.76,.82,.18)
                    for i,c in enumerate(s)]
        old=make('昨天下午沿着小□回家')
        corrected=make('昨天下午沿着小路回家')
        mask=note_context._mask(old,False,[])
        self.assertEqual(mask,{7})
        self.assertEqual(note_context._changes(old,corrected,mask,''),{7})
        self.assertIsNone(note_context._changes(old,make('今天上午沿着小路回家'),mask,'小路'))
        self.assertIsNone(note_context._changes(old,corrected[:-1],mask,'小路'))
        weak=corrected.copy()
        weak[7]=replace(weak[7],probabilities={'洛':.5})
        self.assertIsNone(note_context._changes(old,weak,mask,''))
        self.assertEqual(note_context._changes(old,weak,mask,'走过小路'),{7})

    def test_context_repair_is_unchecked_and_cannot_leak_into_progress_or_another_group(self):
        from types import SimpleNamespace
        lines=[make_band(10),make_band(10),make_band(10,2)]
        raw='昨天下午沿着小□回家'
        fixed=raw.replace('□','路')
        other='只属于另一组的内容'
        readings={0:[(raw,.73)],1:[('小路两旁开满了花',.93)],2:[(other,.97)]}
        def solve(text,confidence):
            return (0 if text==fixed else 3),[
                align.Piece(i*75,(i+1)*75,c,confidence,{'路' if c=='□' else c:.95},0.,.7,.8,.17)
                for i,c in enumerate(text)]
        def graph(band,_,cancel):
            return SimpleNamespace(solve=solve,band=band,local=True,ink=band.ink,cost=np.zeros(751),
                                   gap_cost=np.zeros(751),pitch=75,repair_splits=lambda p,**kw:p)
        calls=[]
        def ask(prompt,text,pic,limit):
            self.assertEqual(prompt,note_context.RECHECK)
            self.assertIn('小路两旁',text)
            self.assertNotIn(other,text)
            self.assertNotIn('小路两旁',prompt)
            return dict(rows=[dict(id=1,text=fixed,confidence=99)])
        s=note_fine.Session(ask,calls.append,noop)
        with (patch.object(bands,'bands',return_value=lines),
                patch.object(note_review,'_read',return_value=readings),
                patch.object(align,'Alignment',side_effect=graph)):
            items,_,_=note_review.extract(None,[],s,fine=True)
        self.assertEqual(s.calls,1)
        self.assertEqual(''.join(g.label for g in items if g.line==0),fixed)
        self.assertNotIn('小路两旁',''.join(calls))
        self.assertFalse(items[7].verified or items[7].recommended)
        self.assertTrue(items[7].retried)
        self.assertIn('复读',items[7].reason)

    def test_local_recut_is_lossless_and_cannot_join_across_groups(self):
        from dataclasses import replace
        from handwriting.capture import note_recut
        band=make_band(2)
        ink=band.ink
        ink[:]=0
        for y in range(10,78):
            x=round(75+9*np.sin(y/12))
            ink[y,16:x-2]=180
            ink[y,x+2:133]=255
        band.raw=255-ink
        pieces=[align.Piece(i*75,(i+1)*75,'中',.95,{},.7,.78,.8,.3) for i in range(2)]
        align.refine(band,pieces,75,noop,local=False)
        original=[p.glyph(band,0,i) for i,p in enumerate(pieces)]
        self.assertTrue(note_recut.adjacent(*original))
        self.assertTrue(original[0].ink.width>original[1].origin)
        joined=note_recut.correct(original,'林')
        self.assertEqual(joined[0].ink.tobytes(),ink.tobytes())
        self.assertEqual(joined[0].source.tobytes(),band.raw.tobytes())
        split=note_recut.correct(joined,'木木',69)
        self.assertEqual(note_recut.window(split)[1].tobytes(),ink.tobytes())
        for props in (dict(position=2),dict(writer=2),dict(line=1),dict(origin=99),dict(ink=None)):
            with self.assertRaises(ValueError):
                note_recut.correct([original[0],replace(original[1],**props)],'林')
        for labels,x in [('木木',3),('□',None),('木木木',75),('木木',None),('木木',-1)]:
            with self.assertRaises(ValueError):
                note_recut.correct(original,labels,x)

    def test_review_recut_updates_selection_and_pending_file(self):
        from types import SimpleNamespace
        os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
        from PySide6.QtWidgets import QApplication,QWidget,QDialog
        from handwriting.training import ink_training
        from handwriting.ui import ink_widgets
        from handwriting import profiles
        app=QApplication.instance() or QApplication([])
        band=make_band(4)
        glyphs=[align.Piece(i*75,(i+1)*75,c,.94,{c:.98},.01,.7,.8,.2).glyph(band,0,i)
                for i,c in enumerate('甲女子乙')]
        batch=ink_training.Batch(-1,[(g.label,g.tile,'') for g in glyphs],'测试',{0,1,2},glyphs)
        parent=QWidget()
        view=ink_widgets.ReviewDialog(parent,batch,'测试')
        self.addCleanup(parent.close)
        self.addCleanup(view.close)
        def join(edit):
            edit.mode.setCurrentIndex(edit.mode.findData(2))
            self.assertFalse(edit.save.isEnabled())
            edit.chars.setText('好')
            self.assertTrue(edit.save.isEnabled())
            return QDialog.Accepted
        with patch.object(ink_widgets.RecutDialog,'exec',join):
            view.recut(1)
        self.assertEqual(''.join(v[0] for v in batch.tiles),'甲好乙')
        self.assertEqual(view.selected(),{1,2})
        self.assertEqual(batch.notes[2].position,2)
        with tempfile.TemporaryDirectory() as temp,patch.object(profiles,'current',SimpleNamespace(practice=Path(temp),id='demo')):
            path=ink_training.save_review(batch,'测试',view.selected())
            loaded=ink_training.load_review(path)
            self.assertEqual(loaded.suspect,{0})
            self.assertEqual(loaded.notes[1].ink.tobytes(),batch.notes[1].ink.tobytes())
        def split(edit):
            edit.mode.setCurrentIndex(edit.mode.findData(0))
            edit.chars.setText('女子')
            edit.slider.setValue(4)
            self.assertFalse(edit.save.isEnabled())
            edit.slider.setValue(75)
            self.assertTrue(edit.save.isEnabled())
            return QDialog.Accepted
        view.filter.setCurrentIndex(1)
        with patch.object(ink_widgets.RecutDialog,'exec',split):
            view.recut(1)
        self.assertEqual(view.selected(),{1,2,3})
        self.assertEqual([g.position for g in batch.notes],[0,1,2,3])
        self.assertEqual(''.join(v[0] for v in batch.tiles),'甲女子乙')
        with patch.object(view,'edit_note') as edit:
            view.tiles[-1].customContextMenuRequested.emit(ink_widgets.QPointF(0,0).toPoint())
            edit.assert_called_once_with(3)
        app.processEvents()

    def test_ambiguous_readings_and_both_radicals_offer_reversible_review(self):
        from handwriting.training import ink_training
        from handwriting.ui import ink_widgets
        from handwriting.capture import note_recut
        os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
        from PySide6.QtWidgets import QApplication,QDialog,QWidget,QPushButton,QLineEdit
        app=QApplication.instance() or QApplication([])
        band=make_band(3)
        pieces=[align.Piece(0,75,'女',.6,{'女':.2},.01,.7,.8,.2,possible_pair='好'),
                align.Piece(75,150,'子',.6,{'子':.7},.01,.7,.8,.2,possible_pair='好'),
                align.Piece(150,225,'清',.6,{'请':.7,'清':.2},.01,.7,.8,.2)]
        glyphs=[p.glyph(band,0,i) for i,p in enumerate(pieces)]
        batch=ink_training.Batch(-1,[(g.label,g.tile,'') for g in glyphs],'页',{0,1,2},glyphs)
        parent=QWidget()
        view=ink_widgets.ReviewDialog(parent,batch,'核对')
        self.addCleanup(parent.close)
        self.addCleanup(view.close)
        self.assertEqual(note_recut.merge_start(glyphs,0),0)
        self.assertEqual(note_recut.merge_start(glyphs,1),0)
        def preview(dialog):
            self.assertEqual(dialog.mode.currentData(),2)
            self.assertEqual(dialog.chars.text(),'好')
            self.assertTrue(dialog.save.isEnabled())
            return QDialog.Rejected
        with patch.object(QDialog,'exec',return_value=2),patch.object(ink_widgets.RecutDialog,'exec',preview):
            view.edit_note(1)
        self.assertEqual(len(batch.tiles),3)
        self.assertEqual(view.selected(),set())
        def read(dialog):
            options=[b for b in dialog.findChildren(QPushButton) if b.text()=='请']
            self.assertEqual(len(options),1)
            options[0].click()
            self.assertEqual(dialog.findChild(QLineEdit).text(),'请')
            return QDialog.Accepted
        with patch.object(QDialog,'exec',read):
            view.edit_note(2)
        self.assertEqual(glyphs[2].label,'请')
        self.assertEqual(view.selected(),{2})
        updated=note_recut.correct(glyphs[:2],'好')
        self.assertFalse(updated[0].merge_hint or updated[0].alternatives)
        app.processEvents()

    def test_missing_stripe_between_layout_boxes_does_not_erase_short_line(self):
        page=np.full((730,1000),235,'uint8')
        for row in range(7):
            y=80+row*95
            for x in ([130] if row==3 else range(90,800,65)):
                cv2.rectangle(page,(x,y-23),(x+40,y+22),23,4)
                cv2.line(page,(x,y),(x+38,y),23,4)
        areas=[((0,0,940,354),1),((0,375,940,730),1)]
        found=bands.projected_bands(ne.prepare(Image.fromarray(page)),areas)
        self.assertEqual(len(found),7)
        self.assertGreater(found[3].ink.shape[0],46)

    def test_gap_between_glyphs_should_beat_detached_last_stroke(self):
        band=make_band(2)
        band.ink[:,40:80]=0
        band.ink[56:65,43:50]=255
        with patch.object(align,'recognize',return_value={}):
            graph=align.Alignment(band,['日月'],noop)
        self.assertLess(graph.gap_cost[65],graph.gap_cost[41])

    def test_parallel_finishing_stroke_does_not_disappear_with_rule(self):
        a=np.zeros((180,572),np.uint8)
        a[148:153,:]=176
        a[141:145,265:307]=249
        a[106:163,144:148]=253
        bands._derule(a,150,134)
        self.assertTrue((a[141:145,265:307]==249).all())
        self.assertEqual(a[148:153,185:319].max(),0)
        self.assertTrue((a[106:163,145]>230).all())

    def test_dark_tail_on_a_pale_rule_needs_off_rule_support(self):
        gray=np.full((150,600),229,np.uint8)
        gray[99:103,:]=147
        gray[50:101,106:111]=38
        gray[99:102,106:148]=31
        gray[99:102,270:282]=32
        # The local contrast filter may have saturated both kinds of ink.
        ink=np.where(gray<195,255,0).astype(np.uint8)
        bands._derule(ink,101,100,gray)
        self.assertTrue((ink[100,106:148]>200).all())
        self.assertEqual(ink[99:103,175:].max(),0)
        self.assertEqual(int(gray[100,297]),147)

    def test_unknown_placeholder_can_include_a_second_full_height_word(self):
        def piece(l,r,c,prob):
            return align.Piece(l,r,c,.77,prob,0.,(r-l)/80,.91,.13)
        old=[piece(0,80,'山',{'山':.94}),piece(80,176,'□',{'和':.13}),
             piece(176,246,'风',{'风':.91})]
        short=(-2.,old,'山□风',.76)
        def longer():
            new=[old[0],piece(80,139,'□',{'雨':.38}),
                 piece(139,176,'了',{'丁':.82,'了':.11}),old[2]]
            return (-1.6,new,'山□了风',.79)
        alt=longer()
        self.assertIs(note_proof.resolve_variants([short,alt],short),alt)
        self.assertEqual([p.regrouped for p in alt[1]],['','□','□',''])
        for attr,value in [('edge',.19),('height',.32),('inferred',True),
                           ('probabilities',{'丁':.91,'了':.02})]:
            trial=longer()
            setattr(trial[1][2],attr,value)
            self.assertIs(note_proof.resolve_variants([short,trial],short),short)
        moved=longer()
        moved[1][2].right+=2
        self.assertIs(note_proof.resolve_variants([short,moved],short),short)

    def test_steep_ruling_bends_leave_no_hairline_on_normalized_glyphs(self):
        for width in (33,42,50,65):
            for rise in (3,4,5,6):
                with self.subTest(width=width,rise=rise):
                    ink=np.zeros((180,572),np.uint8)
                    for x in range(ink.shape[1]):
                        y=150-round(rise*min(1,max(0,min(x-210,210+width-x)/11)))
                        ink[y-2:y+3,x]=[110,169,180,150,99]
                    ink[137:140,199:261]=249
                    ink[106:139,217:220]=241
                    expected=align._tile(ink[:140])
                    bands._derule(ink,150,134)
                    self.assertFalse(ink[141:].any())
                    self.assertEqual(align._tile(ink).tobytes(),expected.tobytes())

    def test_top_dot_needs_support_below_and_separation_from_the_previous_row(self):
        gray=np.full((172,530),245,np.uint8)
        for x in range(70,460,70):
            cv2.rectangle(gray,(x,45),(x+49,104),34,4)
        gray[30:40,78:83]=18
        gray[13:40,151:156]=18
        gray[30:40,197:202]=18
        page=ne.Page(gray,255-gray,False)
        row,=bands._clip_band(page,0,530,lambda x:0*x+30,lambda x:0*x+140,
                              [((0,15,530,140),1)],ruled=False)
        def top(l,r):
            return row.ink[:10,l-row.area[0]:r-row.area[0]].max()
        self.assertGreater(top(78,83),100)
        self.assertEqual(top(151,156),0)
        self.assertEqual(top(197,202),0)

    def test_drill_dot_recovery_requires_an_improved_reading_and_retains_ink(self):
        band=make_band(2)
        with patch.object(align,'recognize',return_value={}):
            g=align.Alignment(band,['收.山'],noop)
        g.pitch=75
        g.cuts=[1,66,79,149]
        g.cost[:]=0
        g.local=True
        g.probs={(0,2):{'收':.83}}
        band.ink[:,66:79]=0
        band.ink[55:61,68:73]=255
        segments=[align.Piece(1,66,'收',.61,{'放':.81,'收':.1},0,.74,.9,.24),
                  align.Piece(66,79,'.',.61,{},0,.08,.08,.01),
                  align.Piece(79,149,'山',.61,{'山':.96},0,.88,.87,.22)]
        trial=g.practice_marks(segments)
        self.assertEqual([p.label for p in trial],['收','山'])
        item=trial[0].glyph(band,0,0)
        self.assertFalse(item.recommended)
        self.assertEqual(item.ink.tobytes(),band.ink[:,1:79].tobytes())
        g.probs[0,2]={'收':.24}
        self.assertEqual(g.practice_marks(segments),segments)
        segments[1].label='。'
        g.probs[0,2]={'收':.95}
        self.assertEqual(g.practice_marks(segments),segments)

    def test_prevent_mark_transfer_across_a_wider_gap_or_into_a_different_word(self):
        band=make_band(2)
        with patch.object(align,'recognize',return_value={}):
            g=align.Alignment(band,['木小','木小'],noop)
        g.pitch=75
        g.cuts=[0,68,84,150]
        g.cost[:]=0
        g.gap_cost[:]=0
        g.local=True
        band.ink[:,68:]=0
        band.ink[54:60,78:83]=251
        band.ink[15:74,94:108]=249
        a=align.Piece(0,68,'木',.6,{'木':.28},0,.69,.81,.2)
        b=align.Piece(68,150,'小',.6,{'小':.85},0,.40,.8,.13)
        g.probs={(0,2):{'术':.96},(2,3):{'小':.73}}
        self.assertEqual(g.practice_marks([a,b]),[a,b])
        g.probs[0,2]={'木':.96}
        g.gap_cost[68]=-.5
        self.assertEqual(g.practice_marks([a,b]),[a,b])
        g.gap_cost[68]=0
        result=g.practice_marks([a,b])
        self.assertEqual(result[0].right,84)
        self.assertTrue(all(p.moved_mark for p in result))

    def test_cursive_geometry_requires_varied_low_confidence_disputed_drills(self):
        inputs={}
        for i in range(8):
            s=''.join(chr(0x4e00+10*i+j) for j in range(10))
            inputs[i]=[(s,.43),(s[1:]+'□',.42)]
        self.assertTrue(note_review._cursive_drill(inputs))
        self.assertFalse(note_review._cursive_drill(dict(list(inputs.items())[:5])))
        self.assertFalse(note_review._cursive_drill({i:[a,a] for i,(a,b) in inputs.items()}))
        self.assertFalse(note_review._cursive_drill({i:[(a[0],.85),b] for i,(a,b) in inputs.items()}))
        self.assertFalse(note_review._cursive_drill({i:[('慢慢走在回家的路上',.49),('回家的路上',.42)]
                                                    for i in range(9)}))
        for word in ('K','32','。','，'):
            examples={i:[(a[0]+word,a[1]),b] for i,(a,b) in inputs.items()}
            self.assertFalse(note_review._cursive_drill(examples))
        uneven={i:[(s[0][:5] if i<4 else s[0],.45),b] for i,(s,b) in inputs.items()}
        self.assertFalse(note_review._cursive_drill(uneven))
        for suffix in ('。','USB','10'):
            second={i:[a,(b[0]+suffix,b[1])] for i,(a,b) in inputs.items()}
            self.assertFalse(note_review._cursive_drill(second))
            self.assertFalse(note_review._practice(second))

    def test_cursive_bodies_can_recover_a_swallowed_slot_without_losing_pixels(self):
        from types import SimpleNamespace
        band=make_band(5)
        labels='甲乙丙丁戊'
        graph=SimpleNamespace(local=True,pitch=75,ink=band.ink,cuts=list(range(0,376,75)),
                edges=[(i,i+1,1.,.68,.76,.22) for i in range(5)],
                probs={(i,i+1):{c:.34} for i,c in enumerate(labels)},
                cost=np.zeros(376),gap_cost=np.zeros(376))
        old=[align.Piece(l,r,c,.42,{c:.3},0,(r-l-22)/75,.76,.22)
             for l,r,c in ((0,75,'甲'),(75,225,'□'),(225,300,'丁'),(300,375,'戊'))]
        pieces=note_drill.cursive_bodies(graph,old)
        self.assertEqual(''.join(p.label for p in pieces),labels)
        self.assertIs(pieces[-1],old[-1])
        self.assertTrue(all(p.regrouped=='□' for p in pieces[1:3]))
        items=[p.glyph(band,0,i) for i,p in enumerate(pieces)]
        self.assertFalse(any(g.recommended for g in items[1:3]))
        np.testing.assert_array_equal(np.hstack([np.asarray(g.ink) for g in items]),band.ink)
        graph.local=False
        self.assertIs(note_drill.cursive_bodies(graph,old),old)
        graph.local=True
        old[-1].label='B'
        self.assertIs(note_drill.cursive_bodies(graph,old),old)
        old[-1].label='。'
        graph.ink[:,300:]=0
        graph.ink[69:74,333:344]=253
        self.assertIs(note_drill.cursive_bodies(graph,old),old)

    def test_drill_pair_accepted_only_with_independent_single_character_vote(self):
        band=make_band(2)
        with patch.object(align,'recognize',return_value={}):
            g=align.Alignment(band,['日月','明'],noop)
        g.cuts=[0,75,150]
        g.probs={(0,2):{'明':.68}}
        segments=[align.Piece(i*75,(i+1)*75,c,.7,{},0,.56,.82,.2,possible_pair='明')
                  for i,c in enumerate('日月')]
        for rows in ([[1,'日月']],[[1,'明'],[1,'明']],[[True,'明']],[[1,'□']],[[1,'明']]):
            def reply(prompt,text,board,limit):
                self.assertEqual(prompt,note_review.PAIR)
                self.assertNotIn('日月',text)
                self.assertGreater(board.width,board.height)
                return dict(rows=rows)
            s=note_fine.Session(reply,noop,noop)
            self.assertEqual(note_review._pairs(s,g,segments,0),segments)
            trial=note_review._pairs(s,g,segments,1)
            self.assertEqual(s.calls,1)
            if rows==[[1,'明']] and type(rows[0][0]) is int:
                merged,=trial
                item=merged.glyph(band,0,0)
                self.assertEqual(item.split_hint,'日月')
                self.assertEqual(item.label,'明')
                self.assertFalse(item.recommended)
                self.assertEqual(item.ink.tobytes(),band.ink.tobytes())
            else:
                self.assertEqual(trial,segments)
        g.texts=['日月','日月']
        s=note_fine.Session(lambda *_:self.fail('two independent reads agree'),noop,noop)
        self.assertEqual(note_review._pairs(s,g,segments,1),segments)

    def test_low_confidence_drills_only_and_new_labels_need_confirmation(self):
        text='甲木乙草子田把来格水月'
        readings={i:[(text,.64)] for i in range(3)}
        self.assertTrue(note_review._practice(readings))
        for s,q in [(text,.94),(text+'。',.63),('WORD 123',.55)]:
            self.assertFalse(note_review._practice({i:[(s,q)] for i in range(4)}))
        band=make_band(1)
        for votes,want in [([[1,'甲']],'甲'),([[1,'甲'],[1,'甲']],'田'),([[1,'乙']],'田')]:
            p=align.Piece(1,74,'田',.6,{'甲':.67,'田':.23},0,.8,.8,.12)
            g=p.glyph(band,0,0)
            session=note_fine.Session(lambda *_:dict(rows=votes),noop,noop)
            note_review._disambiguate(session,[(p,g)])
            self.assertEqual(g.label,want)
            self.assertFalse(g.recommended)
            self.assertIn('田',g.reason if want=='甲' else g.label)

    def test_compound_requires_an_exact_structure_and_an_independent_choice(self):
        band=make_band(1)
        with patch.object(note_drill,'_structures',return_value={'明':'⿰日月','朋':'⿰月月'}):
            for parts,votes,want in [('日月',[[1,'明']],'明'),('月月',[[1,'明']],'朋'),
                                      ('日月',[[1,'明'],[1,'明']],'朋'),('日月',[[1,'朋']],'朋'),
                                      ('甲月',[[1,'明']],'朋')]:
                p=align.Piece(1,74,'朋',.63,{'朋':.85,'明':.07},0,.8,.8,.12,True,merged_from=parts)
                g=p.glyph(band,0,0)
                before=g.ink.tobytes()
                session=note_fine.Session(lambda *_:dict(rows=votes),noop,noop)
                note_review._disambiguate(session,[(p,g)])
                self.assertEqual(g.label,want)
                self.assertEqual(g.split_hint,parts)
                self.assertIn('朋',g.alternatives)
                self.assertEqual(g.ink.tobytes(),before)
                self.assertFalse(g.recommended)
                self.assertEqual(session.calls,int(parts=='日月'))

    def test_irregular_commas_need_independent_low_confidence_drill_evidence(self):
        words='水木甲乙松草鸟鱼森田云'
        def reads(first,second,q=.65):
            return {i:[(first,q),(second,q)] for i in range(6)}
        self.assertTrue(note_review._practice(reads(words[:6]+'、'+words[6:],words)))
        self.assertFalse(note_review._practice(reads(words+'、',words)))
        self.assertFalse(note_review._practice(reads(words+'。',words)))
        self.assertFalse(note_review._practice(reads(words+'8',words)))
        self.assertFalse(note_review._practice(reads(words+'，好',words+'，好')))
        self.assertFalse(note_review._practice(reads(words+'，好',words,.95)))

    def test_isolated_radical_and_detached_dots_in_a_varied_drill(self):
        data={}
        for i in range(10):
            text=''.join(chr(0x4e00+12*i+j) for j in range(12))
            if i<4:
                text=text[:6]+'.'+text[6:]
            if i==5:
                text=text[:1]+'P'+text[1:]
            data[i]=[(text,.69),(text[1:],.64)]
        self.assertTrue(note_review._practice(data))
        for marker in ('ABC','9','？','，'):
            changed={**data,5:[(data[5][0][0].replace('P',marker),.69),data[5][1]]}
            self.assertFalse(note_review._practice(changed))
        self.assertFalse(note_review._practice({n:[a,a] for n,(a,b) in data.items()}))

    def test_scaled_pair_prompt_needs_consistent_other_bodies_and_a_real_radical(self):
        from types import SimpleNamespace
        band=make_band(6)
        band.ink[:,:75]=0
        band.ink[12:80,8:24]=255
        band.ink[24:76,34:71]=255
        graph=SimpleNamespace(pitch=75,ink=band.ink)
        a=align.Piece(0,30,'P',.7,{},0,.23,.9,.1)
        b=align.Piece(30,75,'人',.7,{'人':.93},0,.49,.68,.1,possible_pair='队',check_pair=True)
        others=[align.Piece(k*75,(k+1)*75,'山',.71,{'山':.9},0,.7,.91,.15)
                for k in range(1,6)]
        with patch.object(note_drill,'_structures',return_value={'队':'⿰阝人'}):
            self.assertEqual(note_review._pair_prompt(graph,[a,b],a,b),note_review.PAIR)
            prompt=note_review._pair_prompt(graph,[a,b,*others],a,b)
            self.assertIn('P人',prompt)
            self.assertIn('队',prompt)
            self.assertIn('总宽',prompt)
            b.possible_pair='土'
            self.assertEqual(note_review._pair_prompt(graph,[a,b,*others],a,b),note_review.PAIR)

    def test_competing_merge_cannot_claim_a_stroke_with_a_weaker_join(self):
        band=make_band(2)
        with patch.object(align,'recognize',return_value={}):
            graph=align.Alignment(band,['火丁草','火草'],noop)
        graph.cuts=[0,44,76,148]
        graph.pitch=75
        a=align.Piece(0,44,'火',.68,{'火':.89},0,.49,.8,.13)
        b=align.Piece(44,76,'丁',.68,{'丁':.09},0,.25,.74,.1,possible_pair='树')
        whole=align.Piece(0,76,'灿',.68,{'灿':.95},0,.9,.88,.26,True)
        with patch.object(note_drill,'_structures',return_value={'灿':'⿰火山'}):
            graph.probs={(1,3):{'树':.89}}
            self.assertEqual(note_drill._match(graph,[a,b],[whole],75),[a,b])
            graph.probs[1,3]={'树':.82}
            graph.probs[2,3]={'草':.94}
            self.assertEqual(note_drill._match(graph,[a,b],[whole],75)[0].merged_from,'火丁')
            graph.probs[2,3]={'草':.42}
            self.assertEqual(note_drill._match(graph,[a,b],[whole],75),[a,b])
            graph.probs[1,3]={'树':.58}
            recovered,=note_drill._match(graph,[a,b],[whole],75)
            self.assertEqual(recovered.merged_from,'火丁')
            self.assertFalse(recovered.glyph(band,0,0).recommended)

    def test_narrow_sequence_needs_evidence_for_both_words_to_shift_a_seam(self):
        from types import SimpleNamespace
        def part(l,r,c,w):
            return align.Piece(l,r,c,.68,{c:.95},.01,w,.89,.16)
        graph=SimpleNamespace(pitch=75,texts=['木小子','木小子'])
        groups=[part(0,47,'木',.42),part(47,121,'小',.74),part(121,173,'子',.54)]
        other=[part(0,93,'林',1.03),part(93,173,'好',.99)]
        for p in other:
            p.inferred=True
        with patch.object(note_drill,'_structures',return_value={'林':'⿰木木','好':'⿰女子'}):
            other[0].probabilities={'林':.70}
            self.assertIs(note_drill._match(graph,groups,other,75),groups)
            other[0].probabilities={'林':.95}
            groups[2].probabilities={'习':.92}
            self.assertFalse(note_drill._two_compounds(graph,groups,other,75))
            groups[2].probabilities={'子':.92}
            self.assertEqual(note_drill._match(graph,groups,other,75),other)
            self.assertTrue(all(p.regrouped=='木小子' for p in other))

    def test_overlapping_pair_reassignment_requires_a_disputed_middle_slot(self):
        from types import SimpleNamespace
        def part(l,r,c,best=None):
            return align.Piece(l,r,c,.68,{best or c:.95},0.,(r-l-6)/80,.89,.16)
        graph=SimpleNamespace(pitch=80,texts=['首同木','同木'])
        old=[part(0,94,'首'),part(94,126,'同','习'),part(126,170,'木')]
        old[1].possible_pair=old[2].possible_pair='村'
        new=[part(0,75,'同'),part(75,170,'林')]
        with patch.object(note_drill,'_structures',return_value={'林':'⿰木木'}):
            self.assertTrue(note_drill._two_compounds(graph,old,new,80))
            graph.texts[1]=graph.texts[0]
            self.assertFalse(note_drill._two_compounds(graph,old,new,80))
            self.assertIs(note_drill._match(graph,old,new,80),old)

    def test_small_radical_requires_two_separated_strokes_and_compound_evidence(self):
        from types import SimpleNamespace
        ink=np.zeros((105,186),np.uint8)
        ink[20:31,85:94]=255
        ink[45:82,82:97]=255
        graph=SimpleNamespace(ink=ink,pitch=80,cuts=[0,78,105,180],
              cost=np.zeros(186),probs={(0,1):{'草':.54},(1,3):{'语':.91}},
              edges=[(0,1,.98,.84,.95,.17),(1,3,1.28,1.05,.94,.27)])
        def result():
            path=[align.Piece(0,105,'草',.66,{'草':.62},0.,1.16,.94,.21),
                  align.Piece(105,180,'吾',.66,{'吾':.93},0.,.68,.82,.2)]
            note_drill._side_radicals(graph,path,80)
            return path[0].right
        with patch.object(note_drill,'_structures',return_value={'语':'⿰讠吾'}):
            self.assertEqual(result(),78)
            graph.probs[1,3]={'语':.35}
            self.assertEqual(result(),105)
            graph.probs[1,3]={'语':.95}
            ink[31:45,85:94]=255
            self.assertEqual(result(),105)

    def test_drills_with_high_character_variety_need_a_majority_of_disputed_rows(self):
        data={}
        for i in range(11):
            text=''.join(chr(0x4e00+12*i+j) for j in range(12))
            data[i]=[(text,.78),(text[1:] if i<6 else text,.68)]
        self.assertTrue(note_review._practice(data))
        data[5][1]=data[5][0]
        self.assertFalse(note_review._practice(data))
        for row in data.values():
            row[:]=[('草青青水清清草青青水清清',.78),('草青青水清清草青青水清',.68)]
        self.assertFalse(note_review._practice(data))

    def test_whole_compound_is_reversible_but_narrow_neighbors_remain_separate(self):
        band=make_band(1)
        with patch.object(align,'recognize',return_value={}):
            graph=align.Alignment(band,['木木','林'],noop)
        graph.pitch=75
        graph.cost[:]=0
        old=[align.Piece(0,37,'木',.69,{'木':.95},0,.38,.84,.15),
             align.Piece(37,75,'木',.69,{'木':.92},0,.42,.87,.17)]
        new=align.Piece(0,75,'林',.69,{'林':.93},0,.91,.87,.32,True)
        joined,=note_drill._match(graph,old,[new],75)
        self.assertEqual(joined.merged_from,'木木')
        g=joined.glyph(band,0,0)
        self.assertFalse(g.recommended)
        self.assertEqual(g.ink.tobytes(),band.ink.tobytes())
        for p,c in zip(old,'头了'):
            p.label=c
            p.probabilities={c:.95}
        new.label='灯'
        new.probabilities={'灯':.96}
        self.assertEqual(note_drill._match(graph,old,[new],75),old)
        old[1].label='1'
        graph.texts=['头1','头1']
        self.assertEqual(note_drill._match(graph,old,[new],75),old)
        old[1].label='。'
        self.assertEqual(note_drill._match(graph,old,[new],75),old)

    def test_drill_comma_only_recovers_an_internal_tip_with_stronger_evidence(self):
        band=make_band(2)
        band.ink[:]=0
        band.ink[10:75,6:51]=255
        band.ink[57:70,55:60]=255
        band.ink[12:75,78:139]=255
        with patch.object(align,'recognize',return_value={}):
            graph=align.Alignment(band,['虫，大','虫大'],noop)
        body=align.Piece(1,53,'虫',.65,{'虫':.37},0,.55,.81,.2)
        mark=align.Piece(53,69,'，',.65,{},0,.07,.17,.01)
        old=[body,mark]
        whole=align.Piece(1,69,'虫',.65,{'虫':.93},0,.68,.81,.22,True)
        recovered,=note_drill._match(graph,old,[whole],80)
        self.assertEqual(recovered.regrouped,'虫，')
        item=recovered.glyph(band,0,0)
        self.assertFalse(item.recommended)
        self.assertEqual(item.ink.tobytes(),band.ink[:,1:69].tobytes())
        # A confident original, a real stop, a low comma or a final comma stays separate.
        body.probabilities={'虫':.87}
        self.assertEqual(note_drill._match(graph,old,[whole],80),old)
        body.probabilities={'虫':.37}
        mark.label='。'
        self.assertEqual(note_drill._match(graph,old,[whole],80),old)
        mark.label=','
        band.ink[:,53:69]=0
        band.ink[68:84,55:60]=255
        self.assertEqual(note_drill._match(graph,old,[whole],80),old)
        band.ink[:,53:]=0
        band.ink[57:70,55:60]=255
        self.assertEqual(note_drill._match(graph,old,[whole],80),old)

    def test_regroup_keeps_pixels_and_original_reading_even_after_visual_confirmation(self):
        band=make_band(2)
        with patch.object(align,'recognize',return_value={}):
            graph=align.Alignment(band,['单木','草木'],noop)
        old=[align.Piece(0,69,'单',.63,{'单':.12},0,.5,.8,.2),
             align.Piece(69,150,'木',.63,{'木':.7},0,.83,.8,.2)]
        new=[align.Piece(0,75,'草',.63,{'草':.98},0,.65,.8,.2,True),
             align.Piece(75,150,'木',.63,{'木':.96},0,.65,.8,.2,True)]
        trial=note_drill._match(graph,old,new,75)
        self.assertTrue(all(p.regrouped=='单木' for p in trial))
        items=[p.glyph(band,0,i) for i,p in enumerate(trial)]
        np.testing.assert_array_equal(np.hstack([np.asarray(g.ink) for g in items]),band.ink)
        session=note_fine.Session(lambda *_:dict(rows=[[1,'草']]),noop,noop)
        note_review._inspect(session,[(band,trial[0],items[0])],True,practice=True)
        for g in items:
            self.assertFalse(g.recommended or g.verified)
            self.assertIn('单木',g.reason)

    def test_weak_drill_uses_independent_visual_vote_and_survives_interruption(self):
        band=make_band(1)
        with patch.object(align,'recognize',return_value={}):
            graph=align.Alignment(band,['足禾','跳'],noop)
        graph.cuts=[0,35,75]
        graph.probs={(0,2):{'跃':.15,'踩':.11}}
        graph.pitch=75
        graph.cost[:]=0
        old=[align.Piece(0,35,'足',.6,{'足':.17},0,.4,.7,.17),
             align.Piece(35,75,'禾',.6,{'禾':.68},0,.44,.71,.21)]
        joined=align.Piece(0,75,'跃',.6,graph.probs[0,2],0,1.,.9,.32,True)
        self.assertEqual(note_drill._match(graph,old,[joined],75),old)
        self.assertEqual(old[0].possible_pair,old[1].possible_pair)
        self.assertTrue(all(p.check_pair for p in old))
        session=note_fine.Session(lambda *_:self.fail(),noop,noop)
        session.stop='服务中断'
        self.assertEqual(note_review._pairs(session,graph,old,2),old)
        self.assertFalse(any(p.glyph(band,0,i).recommended for i,p in enumerate(old)))
        session=note_fine.Session(lambda *_:dict(rows=[[1,'踩']]),noop,noop)
        accepted,=note_review._pairs(session,graph,old,2)
        self.assertEqual(accepted.label,'踩')
        self.assertEqual(accepted.merged_from,'足禾')
        self.assertFalse(accepted.glyph(band,0,0).recommended)

    def test_no_automatic_regroup_without_consistent_scale_or_local_weights(self):
        from types import SimpleNamespace
        pieces=[align.Piece(i*60,(i+1)*60,c,.62,{c:.96},0,.48,h,.22)
                for i,(c,h) in enumerate(zip('草木林山川日月天',[.5,.61,.93,.71,1.3,1.2,.58,1.1]))]
        g=SimpleNamespace(local=False,pitch=65,ink=make_band(8).ink)
        self.assertIs(note_drill.regroup(g,pieces),pieces)
        g.local=True
        self.assertIs(note_drill.regroup(g,pieces),pieces)
        self.assertEqual(note_drill.regroup(g,pieces[:2]),pieces[:2])

    def test_hidden_ruling_never_creates_empty_character(self):
        image=np.full((740,1000),237,'uint8')
        curves=[(45,945,0.,0.,y) for y in (151,226,376,451,526)]
        for c in curves:
            cv2.line(image,(45,c[-1]),(945,c[-1]),64,2)
        page=ne.prepare(Image.fromarray(image))
        self.assertFalse(bands.ruled_bands(page,[((0,0,1000,740),1)],curves,75))

    def test_missing_rulings_at_edges_and_mid_page_only_recover_real_ink(self):
        image=np.full((840,1000),240,'uint8')
        curves=[]
        for row in range(9):
            y=108+84*row
            if row not in (0,3,7,8):
                cv2.line(image,(52,y),(948,y),121,2)
                curves.append((52,948,0.,0.,y))
            if row==7:  # No ruling and no writing, do not invent a line.
                continue
            for x in (130,196,262):
                cv2.rectangle(image,(x,y-62),(x+47,y-11),22,4)
                cv2.line(image,(x,y-37),(x+44,y-37),21,4)
        page=ne.prepare(Image.fromarray(image))
        found=bands.ruled_bands(page,[((0,0,1000,840),1)],curves,84)
        self.assertEqual(len(found),8)
        self.assertTrue(all(band.raw.shape[1]>175 for band in found))
        self.assertEqual(len(curves),5)
        self.assertEqual(len(paper.ruling(Image.fromarray(image))[0]),5)

    def test_curled_edge_recovered_only_with_support_from_other_lines(self):
        page=np.full((840,1000),242,'uint8')
        curves=[]
        for y in range(116,810,80):
            curves.append((170,960,0.,0.,y))
            for x in range(42,960):
                v=y-round(max(0,170-x)**2/1350)
                page[v-1:v+2,x]=82
        left,_,dy=bands._curled_margins(page,curves,80.)
        self.assertLess(left,60)
        self.assertAlmostEqual(dy[64],-8.32,delta=1.5)
        page[:,:169]=242
        cv2.line(page,(35,330),(170,356),11,2)
        left,_,dy=bands._curled_margins(page,curves,80.)
        self.assertEqual(left,170)
        self.assertFalse(np.any(dy))

    def test_free_writing_ignores_slanted_paper_edge(self):
        page=np.full((840,1000),232,'uint8')
        cv2.line(page,(190,11),(900,104),80,2)
        cv2.line(page,(50,739),(785,833),80,2)
        for y in range(180,700,82):
            for x in range(140,773,64):
                v=y-round(.045*(x-500))
                cv2.rectangle(page,(x,v-50),(x+42,v),24,4)
                cv2.line(page,(x,v-25),(x+42,v-25),33,3)
        p=ne.prepare(Image.fromarray(page))
        found=bands.projected_bands(p,[((0,0,1000,840),1)])
        self.assertEqual(len(found),7)
        self.assertTrue(all(band.ink.shape[1]>600 for band in found))

    def test_reject_duplicate_row_id_preserve_unreadable_character(self):
        data=[dict(id=1,text='日'),dict(id=1,text='目'),dict(id=2,text='日[□]月',confidence=89),
              dict(id=True,text='无效'),dict(id=22,text='越界'),dict(id=3,text='全',confidence=None)]
        self.assertEqual(note_review._valid_records(data,{0,1,2}),{1:('日□月',.89),2:('全',0)})

    def test_one_character_line_without_recognizer(self):
        band=make_band(1)
        with patch.object(align,'recognize',return_value={}):
            g=align.Alignment(band,['田'],noop)
            _,pieces=g.solve('田',.96)
        self.assertEqual(len(pieces),1)
        sample=pieces[0].glyph(band,0,0)
        self.assertTrue(sample.tile.getbbox())
        self.assertFalse(sample.recommended)
        self.assertEqual(sample.label,'田')

    def test_curved_cut_conserves_ink(self):
        band=make_band(2)
        ink=band.ink
        ink[:]=0
        for y in range(10,78):
            x=round(75+7*np.sin(y/15))
            ink[y,16:x-2]=180
            ink[y,x+2:133]=255
        pieces=[align.Piece(i*75,(i+1)*75,'中',.95,{},.7,.78,.8,.3) for i in range(2)]
        align.refine(band,pieces,75,noop,local=False)
        self.assertTrue(all(p.pixels is not None for p in pieces))
        self.assertEqual(sum(int(p.pixels.sum()) for p in pieces),int(ink.sum()))
        self.assertEqual(set(np.unique(pieces[0].pixels)),{0,180})
        self.assertEqual(set(np.unique(pieces[1].pixels)),{0,255})

    def test_whole_character_requires_shape_or_independent_support(self):
        band=make_band(1)
        with patch.object(align,'recognize',return_value={}):
            g=align.Alignment(band,['好','女子'],noop)
        g.pitch=65
        g.cuts=[1,37,74]
        g.cost=np.zeros(76)
        g.local=True
        g.probs={(0,2):{'好':.93}}
        halves=[align.Piece(l,r,c,.95,{c:.03},0.,.38,.72,.1)
                for l,r,c in [(1,37,'女'),(37,74,'子')]]
        combined=g.repair_splits(halves)
        self.assertEqual([p.label for p in combined],['好'])
        self.assertTrue(combined[0].inferred)
        for p in halves:
            p.probabilities={p.label:.94}
        self.assertEqual(g.repair_splits(halves),halves)

    def test_physical_lines_partial_failure_and_mixed_writers(self):
        lines=[make_band(2,1),make_band(2,2),make_band(1,1)]
        calls=[]
        def ask(prompt,stage,pic,limit):
            calls.append(prompt)
            if len(calls)==1:
                return {'rows':[dict(id=i+1,text=s,confidence=96) for i,s in enumerate(('日月','春秋','好'))]}
            raise ValueError('服务中断')
        session=note_fine.Session(ask,noop,noop)
        with patch.object(bands,'bands',return_value=lines),patch.object(align,'recognize',return_value={}):
            items,report,mixed=note_review.extract(None,[((0,0,220,220),1)],session,fine=True)
        self.assertEqual(''.join(g.label for g in items),'日月春秋好')
        self.assertTrue(mixed)
        self.assertFalse(any(g.recommended for g in items))
        self.assertIn('服务中断',report)
        self.assertIn('取消预选',report)
        self.assertEqual(len(calls),2)

    def test_practice_crossing_stroke_only_joins_disputed_halves(self):
        band=make_band(2)
        with patch.object(align,'recognize',return_value={}):
            g=align.Alignment(band,['人乙','人又'],noop)
        g.pitch=90.
        g.cuts=[8,75,142]
        g.cost=np.zeros(151)
        g.cost[75]=.17
        g.local=True
        g.probs={(0,2):{'父':.65}}
        halves=[align.Piece(8,75,'人',.68,{'人':.72},.17,.68,.88,.12),
                align.Piece(75,142,'乙',.68,{'乙':.36},.17,.64,.83,.12)]
        # Two real characters with clear paper in the middle remain intact.
        self.assertEqual(g.repair_splits(halves,practice=True),halves)
        band.ink[42:51,34:117]=255
        band.raw=255-band.ink
        self.assertEqual(g.repair_splits(halves),halves)
        joined,=g.repair_splits(halves,practice=True)
        self.assertEqual(joined.label,'父')
        glyph=joined.glyph(band,0,0)
        self.assertIn('人乙',glyph.reason)
        self.assertFalse(glyph.recommended)
        self.assertEqual(glyph.ink.tobytes(),band.ink[:,8:142].tobytes())
        g.texts=['人乙','人乙']
        self.assertEqual(g.repair_splits(halves,practice=True),halves)

    def test_local_disagreement_does_not_auto_select(self):
        band=make_band(1)
        p=align.Piece(1,74,'春',.98,{'香':.92},.01,.84,.9,.11)
        sample=p.glyph(band,0,0)
        session=note_fine.Session(lambda *_:dict(rows=[[1,'春']]),noop,noop)
        note_review._inspect(session,[(band,p,sample)],True)
        self.assertFalse(sample.recommended)
        self.assertIn('香',sample.reason)

    def test_mixed_notes_recheck_digits_prevent_letter_edits_and_skip_identifiers(self):
        records=['看了3本书。','我写了Hello。','Good morning','ABC','id_Url','Key12','树']
        calls=[]
        def ask(prompt,stage,pic,limit):
            calls.append(prompt)
            if prompt.startswith(note_review.CASE_CHECK):
                self.assertNotIn('id_',prompt)
                self.assertNotIn('Key12',prompt)
                return dict(rows=[dict(id=2,text='World'),dict(id=3,text='Goodmorning'),
                                  dict(id=4,text='abc')])
            ids=[1,2,3,4,5,6] if len(calls)==1 else [7] if len(calls)==2 else (
                [1,2,3,4,5] if len(calls)==3 else [6,7])
            values=['看了本书。','我写了Hello。','GOOd morning','ABC','id_Url','Key12','树'] if len(calls)<=2 else [
                '看了3本书。','我写了HELLO。','GOOd mOrning','ABC','id_URL','KEY12','树']
            return dict(rows=[dict(id=i,text=values[i-1],confidence=92) for i in ids])
        session=note_fine.Session(ask,noop,noop)
        results=note_review._read(session,[make_band(8)]*len(records),True)
        self.assertEqual(calls[2:4],[bands.TRANSCRIBE_MIXED]*2)
        self.assertEqual(len(calls),5)
        self.assertEqual(results[0][1][0],'看了3本书。')
        self.assertEqual(results[1][1][0],'我写了Hello。')
        self.assertEqual(results[2][0][0],'Goodmorning')
        self.assertEqual(results[3][0][0],'ABC')
        self.assertEqual(results[4][0][0],'id_Url')
        self.assertEqual(results[5][0][0],'Key12')
        tile=align.Piece(0,75,'O',.94,{'口':.94},.0,.8,.9,.2).glyph(make_band(1),0,0)
        self.assertNotIn('口',tile.alternatives)
        self.assertIn('0',tile.alternatives)
        self.assertIn('o',tile.alternatives)
        self.assertFalse(tile.recommended)

    def test_wide_digit_does_not_swallow_neighboring_strokes(self):
        band=make_band(2)
        with patch.object(align,'recognize',return_value={}):
            graph=align.Alignment(band,['0分'],noop)
        wide=next(e for e in graph.edges if e[:2] in graph.ascii_gap)
        self.assertGreater(graph.ascii_gap[wide[:2]],0)
        score=graph._score('0',*wide)
        no_penalty=graph._score('分',*wide)
        detached=graph._score('H',*wide)
        graph.ascii_gap.clear()
        self.assertGreater(score,graph._score('0',*wide))
        self.assertEqual(no_penalty,graph._score('分',*wide))
        self.assertEqual(detached,graph._score('H',*wide))

    def test_missing_row_retried_once_excluded_row_left_alone(self):
        calls=[]
        def ask(prompt,stage,pic,limit):
            calls.append(stage)
            if len(calls)==1:
                return dict(rows=[dict(id=1,text=''),dict(id=2,text='春')])
            return dict(rows=[dict(id=3,text='月')])
        session=note_fine.Session(ask,noop,noop,fine=False)
        result=note_review._read(session,[make_band(1)]*3,False)
        self.assertEqual(len(calls),2)
        self.assertIn('[3]',calls[-1])
        self.assertFalse(result[0])
        self.assertEqual(result[2][0][0],'月')

    def test_missing_ids_after_two_views_retry_only_unanswered_known_rows(self):
        calls=[]
        def ask(prompt,stage,pic,limit):
            calls.append((prompt,stage))
            if len(calls)<=2:
                return dict(rows=[dict(id=1,text=''),dict(id=2,text='春'),
                                  dict(id=3,text='错'),dict(id=3,text='重')])
            self.assertEqual(prompt,bands.TRANSCRIBE_RETRY)
            self.assertIn('3',stage)
            self.assertGreater(pic.height,2*85)
            return dict(rows=[dict(id=3,text='雨',confidence=95),dict(id=2,text='改')])
        session=note_fine.Session(ask,noop,noop)
        found=set()
        result=note_review._read(session,[make_band(1)]*3+[make_band(1,0)],True,recovered=found)
        self.assertEqual(len(calls),3)
        self.assertEqual(found,{2})
        self.assertEqual(result[0],[])
        self.assertEqual(result[1],[('春',0.),('春',0.)])
        self.assertEqual(result[2],[('雨',.95)])
        self.assertNotIn(3,result)

    def test_missing_row_retry_is_bounded_and_reserves_review_budget(self):
        session=note_fine.Session(lambda *_:dict(rows=[]),noop,noop)
        lines=[make_band(1)]*10
        self.assertFalse(note_review._read(session,lines,True))
        self.assertEqual(session.calls,8)  # four batch requests, four standalone
        session.calls=32
        self.assertFalse(note_review._read(session,lines,True))
        self.assertEqual(session.calls,36)

    def test_suggestions_require_one_unique_source_and_one_han_edit(self):
        texts={0:'继续练宇再练宇。',2:'步行到□，B3区。'}
        self.assertEqual(note_proof._suggestions([[3,'行到□','行到家']],texts),{(2,3):'家'})
        for bad in ([1,'练宇','练字'],[2,'行到□','行到家'],[3,'行到□','步到家'],
                    [3,'行到□','行到学校'],[3,'B3区','B三区'],[3,'行到□','行到A'],
                    [True,'续练宇','续练字'],[3,'未找到','未找道'],[3,None,'无效']):
            self.assertFalse(note_proof._suggestions([bad],texts))
        self.assertFalse(note_proof._suggestions([[3,'行到□','行到家'],[3,'到□，','到校，']],texts))

    def test_proof_does_not_rewrite_verified_ink_or_context_only_guesses(self):
        lines=[make_band(12)]*3+[make_band(12,2)]
        layout={}
        placed={}
        for n,band in enumerate(lines):
            parts=[]
            for j,c in enumerate('天天练宇是一种好习惯。' if n<3 else '这行属于另外一组笔迹。'):
                p=align.Piece(j*75,(j+1)*75,c,.93,{'字':.9} if n<2 else {'宇':.9},0,.8,.8,.12)
                parts.append(p)
                if j==3:
                    g=p.glyph(band,n,j)
                    g.verified=n==0
                    placed[n,j]=g
            layout[n]=parts
        def ask(prompt,stage,pic,limit):
            self.assertNotIn('另外',stage)
            return dict(rows=[[i,'练宇是','练字是'] for i in range(1,5)])
        session=note_fine.Session(ask,noop,noop)
        note_proof.proof(session,lines,layout,placed)
        self.assertEqual(session.calls,1)
        self.assertEqual([placed[i,3].label for i in range(3)],['宇','字','宇'])
        self.assertTrue(all(not placed[i,3].recommended for i in range(3)))
        self.assertIn('宇',placed[1,3].alternatives)
        self.assertTrue(placed[1,3].retried)
        self.assertFalse(placed[3,3].reason)

    def test_unknown_word_needs_a_similar_shape_on_another_line_by_the_same_writer(self):
        band=make_band(1)
        layout,placed={},{}
        for n in range(4):
            p=align.Piece(0,75,'□',.85,{},0,.7,.8,.12,suggestion='甲')
            layout[n]=[p]
            g=p.glyph(band,n,0)
            if n==2:
                g.writer=2
            if n==3:
                g.tile=Image.new('L',(128,128),0)
                ImageDraw.Draw(g.tile).line((0,0,120,120),fill=255,width=3)
            placed[n,0]=g
        note_proof.repeated(layout,placed)
        self.assertEqual([g.label for g in placed.values()],['甲','甲','□','□'])
        self.assertTrue(all(not g.recommended for g in placed.values()))

    def test_irregular_page_yields_to_existing_path(self):
        session=note_fine.Session(lambda *_:self.fail('unexpected model call'),noop,noop)
        self.assertIsNone(note_review.extract(None,[],session,fine=True))


if __name__=='__main__':
    unittest.main()
