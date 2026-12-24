# SPDX-License-Identifier: AGPL-3.0-only
"""Offline checks for local review of saved answers and the explicit blind-read action."""
from dataclasses import replace
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image,ImageDraw

from handwriting.assistant.ink_access import Access
from handwriting.assistant import ink_ai as ai
from handwriting.assistant import ink_answer_review as review
from handwriting.assistant import ink_blanks
from handwriting.assistant import ink_photo
from handwriting.assistant import ink_tools
from handwriting import profiles


def noop(*_):
    pass


def page():
    image=Image.new('RGB',(1000,460),'#eae8e2')
    draw=ImageDraw.Draw(image)
    for left,top in [(165,138),(205,250),(545,368)]:
        draw.line((left,top,left+145,top+5),fill='#252421',width=2)
    return image


def sample():
    ink=Image.new('L',(77,48))
    ImageDraw.Draw(ink).line((12,6,42,6,34,41),fill=242,width=7)
    return ink


def entry(**changes):
    marks=review._png(sample(),(100,100))
    context=review._png(page(),(360,120))
    return replace(review.Answer(2,1,1,33,'a + b',18.,-2.,'',context,marks),**changes)


class LocalReview(unittest.TestCase):
    def test_capture_has_no_effect_on_ink_and_includes_unfilled_lines(self):
        image=page()
        curves=ink_blanks.detect(image)
        self.assertEqual(len(curves),3)
        answer=[dict(line=3,text='O(n²)'),dict(line=1,text='甲')]
        photo=ink_photo.Photo(image)
        sheet=review.Sheet(photo.paper.scale)
        with patch.object(ink_tools,'handwriting',return_value=sample()),patch.object(ai,'ask') as ask:
            rows=ink_blanks.place_answers(photo,curves,answer,{},19,proof=sheet)
            original,plain=ink_blanks.fill(image,curves,answer,{},19)
            self.assertEqual(plain,rows)
            self.assertEqual(original.tobytes(),photo.image().tobytes())
            a,b,c=sheet.finish(photo.image(),curves,dict(filled=rows),{61:3},1,2,dict(line=1,number=62))
            ask.assert_not_called()
        self.assertEqual((a.number,b.number,c.number),(62,None,61))
        self.assertIn('首次',a.hint)
        self.assertFalse(b.text or b.ink)
        self.assertTrue(b.needs_review)
        self.assertEqual(c.text,'O(n²)')
        self.assertTrue(a.ink and c.ink and b.context)
        self.assertFalse(c.needs_review)

    def test_context_is_never_part_of_isolated_marks(self):
        sheet=review.Sheet(1)
        base=np.full((72,107,3),224,np.uint8)
        base[:10,15:90]=24
        after=base.copy()
        after[20:56,56:60]=90
        after[12:16,56:60]=70
        sheet.capture(1,base,after,240,0,(240,335,0,0,70),0)
        ink,box=sheet.marks[1]
        self.assertEqual(box,(296,12,300,56))
        with Image.open(io.BytesIO(ink)) as tile:
            self.assertLess(tile.width,12)
            self.assertGreaterEqual(tile.height,44)
            self.assertEqual(tile.mode,'L')
            self.assertGreater(np.count_nonzero(np.asarray(tile)<110),110)
        sheet.capture(2,base,base,240,0,(240,335,0,0,70),0)
        self.assertEqual(sheet.marks[2],(b'',None))

    def test_exports_keep_their_own_final_draft_and_pdf_order(self):
        with TemporaryDirectory() as temp:
            root=Path(temp).resolve()
            src=root/'original.png'
            page().save(src)
            data=src.read_bytes()
            reviews={}
            box=ink_tools.Toolbox([src],Access(replace(profiles.current,work=root)),reviews=reviews)
            with patch.object(ink_tools,'handwriting',return_value=sample()):
                for text in ('replaced','first','second'):
                    box.call('fill_blanks',dict(file=1,answers=[dict(line=2,text=text)]))
            self.assertFalse(reviews)
            box.call('export_file',dict(format='png',pages=[2,3]))
            box.call('export_file',dict(format='pdf',pages=[3,2]))
            self.assertEqual(list(reviews),box.outputs)
            one,two,pdf=reviews.values()
            self.assertEqual([one[1].text,two[1].text],['first','second'])
            self.assertEqual([(a.output_page,a.text) for a in pdf if a.text],[(1,'second'),(2,'first')])
            self.assertIsNot(pdf[1],two[1])
            self.assertEqual(data,src.read_bytes())
            self.assertEqual(len(list(root.iterdir())),4)

    def test_explicit_official_only_and_missing_or_duplicate_ids(self):
        pending=entry(text='秘密字样123',source=72,number=110573)
        with patch.object(ai,'ask',return_value='{"rows":[[1,"X"],[1,"Y"],[2,"B"]]}') as ask:
            for config in (ai.Config(),ai.Config(endpoint='https://service.example',vision=True)):
                with self.assertRaises(ValueError):
                    review.check(config,[pending],noop,noop)
            ask.assert_not_called()
            self.assertEqual(review.check(ai.Config(ai.DEEPSEEK,ai.FLASH,vision=True),[pending],noop,noop),1)
            self.assertEqual(pending.read,'')
            self.assertTrue(pending.differs)
            messages=ask.call_args.args[1]
            self.assertEqual([m['role']for m in messages],['system','user'])
            sent=json.dumps(messages,ensure_ascii=False)
            self.assertNotIn(pending.text,sent)
            self.assertNotIn('110573',sent)
            self.assertEqual(len(messages[-1]['content']),2)
            self.assertEqual(messages[-1]['content'][-1]['type'],'image_url')

    def test_difference_compares_complete_text_except_ascii_spaces(self):
        a=entry(read='a+b')
        self.assertFalse(a.differs)
        for read in ['A+b','a+b、','a+b²','','□']:
            self.assertTrue(replace(a,read=read).differs)
        self.assertFalse(replace(a,read=None).differs)

    def test_interruption_keeps_completed_groups_and_retries_only_pending(self):
        entries=[entry(line=i+1) for i in range(24)]+[entry(text='',ink=b'')]
        calls=[]
        def read(config,images):
            calls.append(len(images))
            return dict.fromkeys(range(len(images)),'a+b')
        def stop():
            if calls:
                raise InterruptedError
        with patch.object(review,'transcribe',side_effect=read):
            config=ai.Config(ai.DEEPSEEK,ai.FLASH,vision=True)
            with self.assertRaises(InterruptedError):
                review.check(config,entries,noop,stop)
            self.assertEqual(sum(bool(e.read) for e in entries),20)
            self.assertEqual(review.check(config,entries,noop,noop),0)
            review.check(config,entries,noop,noop)
        self.assertEqual(calls,[20,4])
        self.assertIsNone(entries[-1].read)


class DesktopReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
        from PySide6.QtWidgets import QApplication
        cls.app=QApplication.instance() or QApplication([])

    def test_navigation_filters_and_local_preview_do_not_send(self):
        from handwriting.ui.ink_widgets import AnswerDialog
        items=[entry(),entry(line=2,text='<b>原文</b>',read='<i>提示</i>'),
               entry(line=3,text='',hint='未填',ink=b'')]
        with patch.object(ai,'ask')as ask:
            dlg=AnswerDialog(None,items,'example',True)
            self.addCleanup(dlg.close)
            dlg.show()
            self.app.processEvents()
            self.assertEqual(dlg.pick.count(),3)
            self.assertFalse(dlg.photo.image.isNull())
            self.assertFalse(dlg.read.autoDefault())
            dlg.following.click()
            self.assertIn('<b>原文</b>',dlg.target.text())
            dlg.filter.setCurrentIndex(1)
            self.assertEqual(dlg.pick.count(),2)
            dlg.filter.setCurrentIndex(2)
            self.assertEqual(dlg.pick.currentData(),1)
            dlg.filter.setCurrentIndex(3)
            self.assertEqual(dlg.pick.currentData(),2)
            self.assertTrue(dlg.ink.image.isNull())
            self.assertFalse(dlg.following.isEnabled())
            dlg.close()
            ask.assert_not_called()

    def test_chat_links_are_local_and_clear_with_conversation(self):
        from PySide6.QtCore import QUrl
        from handwriting.ui import studio
        with TemporaryDirectory() as temp,patch('handwriting.render.ink_preload.selection'), \
             patch('handwriting.ui.ink_tablet.TabletPanel.bind',lambda *a:None), \
             patch.object(ai.Config,'load',return_value=ai.Config(ai.DEEPSEEK,ai.FLASH,vision=True,key='test')):
            output=Path(temp)/'sample.png'
            page().save(output)
            window=studio.Studio()
            self.addCleanup(window.close)
            def launch(title,work,done,onerror=None):
                done(work(noop,noop))
            def agent(*args,reviews,**kwargs):
                reviews[output]=[entry()]
                return 'ok',[output],[]
            window.request.setPlainText('填写附件')
            with patch.object(window,'launch',launch),patch.object(ink_tools,'agent',agent):
                window.send()
            self.assertIn('逐空核对',window.chat.toPlainText())
            self.assertIn('answers:0',window.chat.toHtml())
            with patch.object(window,'review_answers') as open_review:
                window.open_output(QUrl('answers:0'))
                open_review.assert_called_once_with(0)
                window.clear_chat()
                self.assertEqual(window.answer_reviews,{})
                window.open_output(QUrl('answers:0'))
                open_review.assert_called_once_with(0)
            window.close()
            self.app.processEvents()


if __name__=='__main__':
    unittest.main()
