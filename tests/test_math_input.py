# SPDX-License-Identifier: AGPL-3.0-only
"""Regression checks for automatic handwritten equations and Markdown math."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')

from handwriting.render import hand_layout
from handwriting.assistant import ink_ai
from handwriting.render import ink_contours
from handwriting.formula import ink_math
from handwriting.render import ink_modes
from handwriting.render import ink_preload
from handwriting.render import ink_release
from handwriting.assistant import ink_tools
from handwriting.formula import math_input
from handwriting import profiles
from handwriting.ui import studio
from handwriting.formula.math_fit import write
from handwriting.formula.math_ink import Pen


FIRST = r'X\sim U(a,b)'
SECOND = r'E(X)=\frac{a+b}{2},\quad D(X)=\frac{(b-a)^2}{12}'
PASTED = '若 '+FIRST+'\\\n\\\n'+SECOND
MARKED = '若 $'+FIRST+'$\n$'+SECOND+'$'


def expressions(text,automatic=True):
    return [m.expr for m in math_input.read(text,automatic).spans]


class Recognition(unittest.TestCase):
    def test_original_chat_paste_and_offsets(self):
        for source in (PASTED,MARKED,'若 '+FIRST+'\n'+SECOND,PASTED.replace('\n','\r\n')):
            with self.subTest(source=source):
                result=math_input.read(source)
                self.assertEqual(expressions(source),[FIRST,SECOND])
                self.assertEqual(result.plain().strip(),'若')
                self.assertEqual(result.source,source)
                self.assertEqual(len(result.plain()),len(source))
                self.assertEqual(len(result.layout()),len(source))
                self.assertEqual(result.layout().count('\n'),1)
                self.assertEqual(result.spans[0].start,2)
                self.assertEqual(result.spans[1].end,len(source))
                self.assertLess(result.spans[0].end,result.spans[1].start)

    def test_explicit_and_automatic_inside_prose(self):
        text=r'求 $a$、\(x^2\)、\[y=2\] 与 z=\sqrt{2}，再代入 x²+y²=z²。'
        explicit=['a','x^2','y=2']
        self.assertEqual(expressions(text),explicit+[r'z=\sqrt{2}','x²+y²=z²'])
        self.assertEqual(expressions(text,False),explicit)
        self.assertEqual(expressions(PASTED,False),[])
        self.assertEqual(expressions(MARKED,False),[FIRST,SECOND])
        self.assertEqual(expressions('If x=1 then y=2.'),['x=1','y=2'])
        self.assertEqual(expressions('1. 求 x_1+x_2 的值。'),['x_1+x_2'])

    def test_markup_in_code_and_prices_are_literal(self):
        tick=chr(96)
        for text in (
            'Hello, Paper!\nAa Bb Cc   0123456789',
            'R4 Mini 1.96 GiB，2026-12-24 18:00，电话 010-12345678',
            '价格 $20，原价 $30，今天只需 $15.50', 'Cost $2.50 and $3.50',
            r'\$20',r'$HOME/bin',r'$PATH and $HOME','a+b@example.com',
            r'C:\work\x_1\f=3.txt','https://example.org/view?x=1&y=2',
            'report_v2.pdf，foo=bar，文件 x_1.png','C++17','2026/12/21',
            'if (x == 1) return 2;',tick+'x=1 '+r'$\frac{1}{2}$'+tick,
            tick*3+'python\nx=1\n$x^2$\n'+tick*3,
            '方程 x=', '普通文字\\\n\\\n下一行',
        ):
            with self.subTest(text=text):
                self.assertEqual(expressions(text),[])
        self.assertEqual(expressions('价格 $20，另算 $x+1$'),['x+1'])
        self.assertEqual(expressions('Cost $20 and $x^2$'),['x^2'])
        self.assertEqual(expressions(tick+'a=1'+tick+'，令 b=2'),['b=2'])

    def test_mathwriting_notation(self):
        for expr in (r'\frac{1}{2}',r'\sqrt{x^2+y^2}',r'x=\frac{-b\pm\sqrt{b^2-4ac}}{2a}',
                     r'\sum_{k=1}^{n}k=\frac{n(n+1)}{2}',r'\int_0^1 x^2 dx=\frac{1}{3}',
                     r'\lim_{x\to0}\frac{\sin x}{x}=1',r'X_i\sim N(\mu,\sigma^2)',
                     r'e^{i\pi}+1=0',r'\alpha+\beta=\gamma',r'\mathbb{R}',
                     'x²+y²=z²','x∈ℝ','0<x<1','a₁+a₂=a₃','1 + 2 = 3','3×4=12','E=mc²',
                     '若 X~U(a,b)'):
            with self.subTest(expr=expr):
                expect='X∼U(a,b)' if '~' in expr else expr
                self.assertEqual(expressions(expr),[expect])
                self.assertGreater(write(expect,Pen(78)).a.max(),100)

    def test_display_equations_fences_and_matrices(self):
        ticks=chr(96)*3
        one=r'a=\frac{3}{2}'
        for src in ('$$\n'+one+'\n$$',r'\['+'\n'+one+'\n'+r'\]',
                    r'\begin{equation}'+one+r'\end{equation}',
                    *(ticks+name+'\n'+one+'\n'+ticks for name in ('math','latex','tex'))):
            self.assertEqual(expressions(src),[one])
            self.assertTrue(math_input.read(src).spans[0].display)
            self.assertEqual(math_input.read(src).layout().count('\n'),0)
        for src in ('$$\nx=1\ny=2\n$$', r'$$x&=1\\y&=2$$',
                    r'\begin{align*}x&=a+b\\y&=c\end{align*}',
                    r'A=\begin{pmatrix}2&1\\-1&0\end{pmatrix}',
                    r'f(x)=\begin{cases}x^2&x>0\\0&x\le 0\end{cases}'):
            with self.subTest(src=src):
                (expr,)=expressions(src)
                self.assertFalse(math_input.read(src).plain().strip())
                self.assertGreater(write(expr,Pen(78)).h,95)

    def test_mixed_paragraph_and_code(self):
        equation=r'f(x)=\frac{1}{\sqrt{2\pi}\sigma}\exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)'
        source=('𠀋、𡈽、𠊎、𪚥。密度写作： $$ '+equation+r' $$ 其中 $\mu$ 和 $\sigma$。'
                r'平均 $O(n\log n)$，最坏 $O(n^2)$，变量 $n$。'
                'GB2312、UTF‑8、C++、'+chr(96)+'previous_response_id'+chr(96))
        expected=[equation,r'\mu',r'\sigma',r'O(n\log n)','O(n^2)','n']
        reading=math_input.read(source)
        self.assertEqual(expressions(source),expected)
        self.assertEqual([s.display for s in reading.spans],[True]+[False]*5)
        self.assertEqual(expressions(source.replace('$','')),expected[:-1])
        self.assertIn('previous_response_id',reading.plain())

    def test_wrapping_keeps_closing_punctuation_with_formula(self):
        source='甲$x$，乙'
        cells=[(i,10*j,10*j+10) for j,i in enumerate((0,1,4,5))]
        self.assertEqual(list(hand_layout.line_ranges(source,cells,20)),[(0,1),(1,3),(3,4)])
        self.assertEqual(ink_tools.wrap_text('前（$a$）后',2),'前\n（$a$）\n后')

    def test_adjacent_inline_and_block_markers(self):
        for text in ('$a$$$b$$$c$', '$a$ $$b$$ $c$', '$a$\n$$b$$\n$c$'):
            reading=math_input.read(text,False)
            self.assertEqual([s.expr for s in reading.spans],['a','b','c'])
            self.assertEqual([s.display for s in reading.spans],[False,True,False])
            self.assertFalse(reading.plain().strip())
        self.assertEqual(expressions('$a$$b$'),['a','b'])
        self.assertEqual(expressions('价格 $20，另算 $$x+1$$'),['x+1'])

    def test_quad_separates_adjacent_equations(self):
        widths=[write('x=1,'+gap+' y=2',Pen(41)).w for gap in ('',r'\quad',r'\qquad')]
        self.assertLess(widths[0],widths[1])
        self.assertLess(widths[1],widths[2])
        with self.assertRaises(ValueError):
            write(r'\quad',Pen())

    def test_width_estimation_never_rewrites_or_splits_formula(self):
        for formula in (SECOND,'$$\nx=1\ny=2\n$$',r'\(x^2+y^2\)'):
            text='山水'+formula+'风月'
            for width in (1,8,50):
                wrapped=ink_tools.wrap_text(text,width)
                self.assertIn(formula,wrapped)
                self.assertEqual(wrapped.replace('\n',''),text.replace('\n',''))

    def test_text_mode_cannot_leak_out_of_preview(self):
        reading=math_input.read('x=1',False)
        with math_input.use(reading):
            self.assertIsNone(ink_math.prepare('x=1',42,None,None))
            self.assertTrue(math_input.current('y=2').spans)
        self.assertTrue(math_input.current('x=1').spans)
        with self.assertRaisesRegex(ValueError,'第 2 行公式'):
            with patch.object(ink_math,'writer',return_value=Pen()):
                ink_math.prepare('第一行\n'+r'$\unknown$',42,None,None)


class StudioFormulas(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=studio.QApplication.instance() or studio.QApplication([])

    def setUp(self):
        root=Path(self.enterContext(TemporaryDirectory()))
        registry=profiles.Registry(root)
        self.enterContext(patch.object(profiles,'registry',registry))
        self.enterContext(patch.object(ink_ai,'SETTINGS',root/'private/ai.json'))
        self.enterContext(patch.object(ink_ai.Config,'load',return_value=ink_ai.Config(assist=False)))
        self.enterContext(patch.object(studio.TabletPanel,'bind',lambda *args:None))
        self.enterContext(patch.object(ink_preload,'selection'))
        self.addCleanup(profiles.activate,profiles.current)
        self.addCleanup(ink_preload.switch_variant,ink_release.VARIANT)
        profiles.activate(registry.create('临时试写'))
        ink_modes.restore()

    def window(self):
        w=studio.Studio()
        self.addCleanup(w.close)
        w.setAttribute(studio.Qt.WA_DontShowOnScreen)
        w.setStyleSheet(studio.STYLE)
        w.launch=lambda title,job,done,onerror:done(job(lambda msg:None,lambda:None))
        return w

    def test_highlights_source_style_and_persistence(self):
        w=self.window()
        self.assertTrue(w.auto_math.isChecked())
        text='𠮷字'+PASTED
        w.test_text.setPlainText(text)
        self.assertEqual(len(w.test_text.extraSelections()),2)
        item=w.test_text.extraSelections()[0]
        self.assertEqual(item.cursor.selectionStart(),5)
        self.assertIn(FIRST,item.cursor.selectedText())
        self.assertEqual(w.test_text.toPlainText(),text)
        self.assertFalse(w.test_text.document().isUndoAvailable())
        cursor=w.test_text.textCursor()
        cursor.setPosition(5)
        cursor.setPosition(6,studio.QTextCursor.KeepAnchor)
        w.test_text.setTextCursor(cursor)
        w.char_controls[0].setValue(140)
        w.apply_char_style()
        w.auto_math.click()
        self.assertFalse(w.test_text.extraSelections())
        self.assertEqual(w.test_text.toPlainText(),text)
        self.assertEqual(w.selected_char_styles(text)[4]['size'],1.4)
        self.assertEqual(w.test_text.textCursor().selectedText(),'X')
        w.test_text.setPlainText(MARKED)
        self.assertEqual(len(w.test_text.extraSelections()),2)
        w.close()
        saved=w.gallery_path.read_text('utf8')
        self.assertNotIn('frac',saved)
        self.assertFalse(json.loads(saved)['auto_math'])
        self.assertFalse(self.window().auto_math.isChecked())

    def test_empty_profile_real_render_both_papers(self):
        w=self.window()
        for index in (1,3):
            w.paper.setCurrentIndex(index)
            w.test_text.setPlainText(SECOND)
            w.preview()
            self.assertTrue(w.preview_has_math)
            self.assertTrue(w.preview_pages)
            initial=w.preview_image.tobytes()
            w.test_text.setPlainText('$'+SECOND+'$')
            w.preview()
            self.assertEqual(w.preview_image.tobytes(),initial)
        w.auto_math.click()
        w.test_text.setPlainText(SECOND)
        w.preview()
        self.assertIn('暂无模型',w.gallery_hint.text())

    def test_rendered_display_has_no_delimiter_rows(self):
        for text in ('$$\n'+SECOND+'\n$$',r'\['+SECOND+r'\]',SECOND):
            a=ink_tools.handwriting(text,78)
            b=ink_tools.handwriting('$'+SECOND+'$',78)
            np.testing.assert_array_equal(np.asarray(a),np.asarray(b))
        masks=list(ink_tools.handwriting_pages('$$\nx=1\ny=2\n$$\n'+SECOND,28,900,200,1,1,0,0,None,0))
        self.assertEqual(len(masks),2)
        self.assertTrue(all(m.getbbox() for m in masks))

    def test_display_splits_prose_but_keeps_editor_offsets(self):
        for block in ('$$ x=1 $$',r'\[x=1\]','$$\nx=1\n$$'):
            source='𠀋甲 '+block+r' 乙 $n$'+'\n\n丙'
            _,style=ink_math.prepare(source,36,None,lambda body:(iter(()),None))
            rows=list(hand_layout.logical_lines(source.split('\n'),style))
            self.assertEqual([d for _,_,d in rows],[False,True,False,False,False])
            self.assertEqual([start for _,start,_ in rows],
                             [0,3,3+len(block),source.index('\n\n')+1,source.index('丙')])
            self.assertEqual([s.strip() for s,_,display in rows if not display],['𠀋甲','乙 $n$','','丙'])
            self.assertEqual(set(style['formulas']),{3,source.index('$n$')})

    def test_display_only_page_centered_after_weight_and_height_fit(self):
        def fresh_bitmap(mask,weight):
            return Image.fromarray(np.asarray(mask))
        with patch.object(ink_tools,'apply_weight',fresh_bitmap):
            for src in ('$$x=1$$',r'\[x=1\]',r'$x=1$',r'\(x=1\)'):
                (mask,)=ink_tools.handwriting_pages(src,12,800,400,1,1,0,.5,None,0)
                for height in (400,12):
                    bounds=ink_contours.outline(mask,(15,0,815,height),1).boundingRect()
                    if math_input.read(src).spans[0].display:
                        self.assertAlmostEqual(bounds.center().x(),415,places=4)
                    else:
                        self.assertAlmostEqual(bounds.left(),15,places=4)

    def test_tall_display_uses_equal_clearance_and_keeps_blank_lines(self):
        import random
        for extra in ('','\n\n'):
            text=r'$a$ $$\frac{1}{\sqrt{2\pi}\sigma}$$'+extra+r'$x^2$'
            tiles,style=ink_tools.handwriting_inputs(text,78)
            rows=list(hand_layout.positioned_rows(text.split('\n'),tiles,random.Random(78),
                                                  1,1.2,.9,style,None,0,1000))
            self.assertEqual(len(rows),3)
            (a,ay),(b,by),(c,cy)=rows
            before=by-ay-a.shape[0]
            after=cy-by-b.shape[0]
            self.assertGreater(before,15)
            self.assertEqual(after-before,123 if extra else 0)
            x=np.nonzero(b)[1]
            self.assertLessEqual(abs(x.min()+x.max()+1-1000),1)

    def test_detected_formula_does_not_consume_neighboring_text(self):
        source='甲'+FIRST+'，乙\n$$\nx=1\n$$\n丙'
        seen=[]
        def plain(text):
            seen.append(''.join(text.split()))
            self.assertFalse(math_input.current(text).spans)
            return iter(()),None
        _,style=ink_math.prepare(source,36,None,plain)
        self.assertEqual(seen,['甲，乙丙'])
        self.assertEqual(list(style['formulas']),[1,source.index('$$')])
        self.assertEqual(len(style['formula_text']),len(source))
        self.assertEqual(style['formula_text'].count('\n'),2)


if __name__=='__main__':
    unittest.main()
