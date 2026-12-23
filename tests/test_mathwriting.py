# SPDX-License-Identifier: AGPL-3.0-only
import json
import os
from pathlib import Path
import random
import shutil
import string
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from handwriting import profiles
from handwriting.render import hand_layout
from handwriting.assistant import ink_tools
from handwriting.formula import ink_math
from handwriting.formula import math_layout as ml
from handwriting.formula.math_ink import Pen,MODEL
from handwriting.formula.math_fit import write
from handwriting.formula.math_style import Style
from handwriting.formula.math_transfer import WEIGHTS,apply,describe,parameters,vector
from tools.write_math import from_references,crops


@unittest.skipUnless(MODEL.is_file(), "需安装数学公式模型")
class MathWriting(unittest.TestCase):
    def test_command_guide(self):
        def example(label):
            if label==r'\frac':return r'\frac{1}{2}'
            if label in {chr(92)+x for x in 'dot hat tilde vec overline underline sqrt'.split()}:
                return label+'{x}'
            if label==r'\prime':return 'x'+label
            return label
        from handwriting.formula.math_page import PageFeatures, parameters as page_parameters, PAGE_MODEL
        z=page_parameters(PAGE_MODEL.stat().st_mtime_ns, WEIGHTS.stat().st_mtime_ns)
        reference=PageFeatures(32,0.,tuple(z['mean']))
        labels=sorted(Pen().bank)
        self.assertEqual(len(set(labels)),229)
        commands=[f'${example(c)}$' for c in labels]
        text='\n'.join(commands)
        with ink_math.page_reference(reference),patch('handwriting.formula.ink_math.writer',side_effect=AssertionError):
            _,info=ink_math.prepare(text,116,'inkr4-photo',None)
        formulas=info['formulas']
        self.assertEqual([text[i:end] for i,(end,b) in formulas.items()],commands)
        self.assertTrue(all(b.a.max()>110 for end,b in formulas.values()))

    def test_archive(self):
        with np.load(MODEL,allow_pickle=False) as z:
            self.assertEqual(int(z['samples']),6423)
            self.assertEqual(len(set(z['labels'])),229)
            self.assertEqual(z['paths'].shape,(3,z['offsets'][-1],40,2))
            self.assertTrue(np.isfinite(z['paths']).all())
        for p in (Pen(),Pen(style=Style(.18,.85,.08))):
            for label in p.bank:
                b=p.glyph(label)
                self.assertGreater(int(b.a.max()),100,label)

    def test_shapes(self):
        single=write('x',Pen())
        for text in (r'\frac{a+b}{c}',r'x_i^2',r'\sqrt[3]{x}',
                     r'\sum_{i=1}^{n}i',r'\int_0^1 xdx',r'\vec{x}+\hat{x}',
                     r'\begin{cases}1&x>0\\0&x\le0\end{cases}',
                     r'\left[\begin{matrix}1&2\\&4\\\end{matrix}\right]',
                     r'\frac{}{*:-\alpha\vdash\top}',r'\mathbb{R}\not\equiv\mathbb{Q}'):
            b=write(text,Pen())
            self.assertGreater(b.h,single.h,text)
            self.assertGreater(b.w,0)
            self.assertGreater(int(b.a.max()),120)
        self.assertEqual(ml.tokens('√{α}≤π×∞'),ml.tokens(r'\sqrt{\alpha}\leq\pi\times\infty'))
        np.testing.assert_array_equal(write(r'\sqrt[]{x}',Pen()).a,write(r'\sqrt{x}',Pen()).a)

    def test_nonoverlap(self):
        a=ml.Formula(r'\frac{1}{2}').render()
        blank=~(a.a>30).any(axis=1)
        self.assertGreater(blank[:a.axis].sum(),4)
        self.assertGreater(blank[a.axis:].sum(),4)
        self.assertGreater((a.a>80).sum(axis=1).max(),a.w*.6)
        for expr in (r'\sqrt{1}',r'\sqrt{\frac12}',r'\sqrt{x^2+y^2}'):
            b=ml.Formula(expr).render()
            n,_,stats,_=cv2.connectedComponentsWithStats(np.uint8(b.a>65))
            self.assertGreaterEqual(n,3)
            self.assertGreater(stats[1:,2].max(),b.w*.88)

    def test_errors(self):
        for text in ('','x^','x__1','x^2^3',r'\frac{1}',r'\unknown',r'\input{foo}',
                     'x'*513,'{'*34+'a'+'}'*34,r'\begin{matrix}a&b',r'\sqrt[3{x}'):
            with self.assertRaises(ValueError,msg=text): write(text,Pen())

    def test_unicode_input(self):
        examples = [
            ('x²+y²=z²','x^2+y^2=z^2'),
            ('a₁₂+bᵢ',r'a_{12}+b_i'),
            ('（ｘ＋１）²＝４','(x+1)^2=4'),
            ('𝑥⁻¹∈ℝ',r'x^{-1}\in\mathbb{R}'),
            ('α≤β⇔β≥α',r'\alpha\le\beta\Leftrightarrow\beta\ge\alpha'),
            ('∛8=2',r'\sqrt[3]8=2'),
            ('A∩B=∅',r'A\cap B=\emptyset'),
            ('∴1+⋯+n',r'\therefore 1+\cdots+n'),
            ('60°',r'60^{\circ}'),
        ]
        for plain,tex in examples:
            with self.subTest(plain=plain):
                self.assertEqual(ml.tokens(plain),ml.tokens(tex))
                np.testing.assert_array_equal(write(plain,Pen(53)).a,write(tex,Pen(53)).a)

    def test_scalable_delimiters(self):
        for expr in (r'\binom{n}{2}',r'\begin{aligned}y&=a+b\\x&=c\end{aligned}',
                     r'\left|\frac{2}{x}\right|',r'\left.\frac{2}{x}\right|_1^3',
                     r'\left\langle \frac{x}{y},z\right\rangle',r'\begin{Vmatrix}1&0\\0&1\end{Vmatrix}'):
            b=write(expr,Pen())
            self.assertGreater(b.h,90,expr)
        for expr in (r'\binom{n}',r'\left(x',r'\right.',r'\left x y \right)'):
            with self.assertRaises(ValueError,msg=expr):write(expr,Pen())

    def test_seed(self):
        s=r'x=\frac{-b\pm\sqrt{b^2-4ac}}{2a}'
        a,b,c=[write(s,Pen(seed)).a for seed in (1,1,2)]
        np.testing.assert_array_equal(a,b)
        self.assertFalse(np.array_equal(a,c))

    def test_closed_loops(self):
        for style in (Style(),Style(.13,.88,.084)):
            p=Pen(42,style)
            for label in (r'\infty',r'\theta'):
                for _ in range(32):
                    a=p.glyph(label).a
                    _,_,stats,_=cv2.connectedComponentsWithStats(np.uint8(np.pad(a,1)<80))
                    self.assertEqual(sum(stats[2:,4]>10),2,label)

    def test_no_samples(self):
        with TemporaryDirectory() as tmp,patch('handwriting.render.ink_preload.selection'):
            old=profiles.current
            self.addCleanup(profiles.activate,old)
            p=profiles.Profile('empty','empty',Path(tmp))
            profiles.activate(p)
            a=ink_tools.handwriting(r'$\frac{1}{2}$',42)
            self.assertTrue(a.getbbox())
            p.models.mkdir()
            (p.models/'math-calibration.json').write_text(json.dumps({'owner':'original'}))
            b=ink_tools.handwriting(r'$\frac{1}{2}$',42)
            self.assertEqual(a.tobytes(),b.tobytes())

    def test_index_and_wrap(self):
        s='甲$x^2$乙 $y$'
        def plain(t):
            self.assertEqual(t,'甲     乙    ')
            return iter([np.full((96,96),200,np.uint8)]*2),None
        with patch('handwriting.formula.ink_math.writer',return_value=Pen()):
            masks,style=ink_math.prepare(s,42,None,plain)
        cells=list(hand_layout.glyphs(s,masks,random.Random(1),1,1,style,None,0))
        self.assertEqual([c[0] for c in cells],[0,1,6,8])
        self.assertIn('$x^2$',ink_tools.wrap_text(s,1))
        self.assertIsNone(ink_math.prepare('价格 $20',42,None,plain))

    def test_pagination(self):
        s='\n'.join([r'$\sqrt{\frac{1+x}{1-x}}$']*4)
        with patch('handwriting.formula.ink_math.writer',return_value=Pen()):
            pages=list(ink_tools.handwriting_pages(s,42,340,220,1,1,1,0,None,0))
        self.assertEqual(len(pages),4)
        for p in pages: self.assertIsNotNone(p.getbbox())

    def test_formula_agent_and_blank(self):
        from PIL import Image
        from handwriting.assistant import ink_blanks
        with TemporaryDirectory() as tmp, patch('handwriting.render.ink_preload.selection'), patch('handwriting.assistant.ink_tools.ask') as remote:
            p=profiles.Profile('p','空档案',Path(tmp).resolve())
            p.models.mkdir()
            saved=profiles.current
            profiles.activate(p)
            try:
                tools=ink_tools.Toolbox([])
                info=json.loads(tools.call('model_info',{})[0])
                self.assertTrue(info['公式']['ready'])
                self.assertFalse(info['公式']['requires_symbol_samples'])
                self.assertFalse(info['汉字']['ready'])
                self.assertFalse(info['英数']['ready'])
                sample=ink_tools.SYSTEM.split('JSON 示例 ',1)[1].split('。',1)[0]
                block=json.loads(sample)
                self.assertEqual(block['text'],r'$x^2+\frac{1}{2}$')
                _,pages=tools.call('render',dict(file=0,blocks=[block]))
                self.assertLess(pages[0].convert('L').getextrema()[0],120)
                bg=Image.new('RGB',(1000,250),'white')
                curves=[(180,820,0.,0.,165.)]
                answer=dict(text=r'$\frac{1}{2}$',line='L1')
                filled,metrics=ink_blanks.fill(bg,curves,[answer],{'height':46,'jitter':0},123)
                y,x=np.nonzero(np.asarray(filled.convert('L'))<180)
                self.assertTrue(180<x.min()<x.max()<820)
                self.assertTrue(80<y.min()<y.max()<165)
                self.assertEqual(metrics[0]['height'],46)
                remote.assert_not_called()
            finally:profiles.activate(saved)

    def test_shared_checkpoint(self):
        state=parameters(WEIGHTS.stat().st_mtime_ns)
        self.assertEqual(state['version'],2)
        self.assertGreaterEqual(state['sources']['writers'],480)
        self.assertEqual(state['sources']['development_pages'],1)
        self.assertEqual(set(state['centers']),set(string.digits+string.ascii_letters))
        self.assertEqual(set(state['warp']['labels']),set(state['adapters']))
        for token in ('original','IMG_','Users/','owner','math-calibration','profile_id'):
            self.assertNotIn(token,WEIGHTS.read_text('utf8'))
        self.assertIsNone(vector(state,None,{}))
        with self.assertRaises(ValueError):
            vector(state,np.full(6,np.nan),{})

    @staticmethod
    def handwriting_sample(shift=0,weight=4):
        a=np.zeros((96,96),np.uint8)
        for j in (20,48,76):
            cv2.line(a,(j+shift,10),(j,83),255,weight)
        for j in (15,48,80):
            cv2.line(a,(10,j),(85,j-shift//2),255,weight)
        return a

    def test_reference_transfer(self):
        a=self.handwriting_sample(0,3)
        b=self.handwriting_sample(10,6)
        for refs in ({'田':a},{'E':a},{'田':a,'A':b}):
            p=from_references(refs,3)
            self.assertGreater(len(p.controls),120)
            self.assertFalse(p.letters)
            q=from_references(dict(refs,**{'+':b,'=':a,'ε':b}),3)
            np.testing.assert_array_equal(write('x+1=2',p).a,write('x+1=2',q).a)
        first=write(r'\int_0^1 x\,dx',from_references({'田':a})).a
        second=write(r'\int_0^1 x\,dx',from_references({'田':b})).a
        self.assertFalse(np.array_equal(first,second))
        with self.assertRaises(ValueError):from_references({'=':b})
        with self.assertRaises(ValueError):from_references({'田':a*0})
        with self.assertRaises(ValueError):from_references({'田':a.astype(float)})

    def test_fresh_folder(self):
        from PIL import Image
        with TemporaryDirectory() as folder:
            path=Path(folder)
            a=self.handwriting_sample()
            Image.fromarray(255-a).save(path/'7530-1.png')
            Image.fromarray(a).save(path/'E.png')
            Image.fromarray(a).save(path/'002b.png')
            items=dict(crops(path))
            self.assertEqual(set(items),{'田','E'})
            np.testing.assert_array_equal(items['田'],items['E'])
            layer=Image.new('RGBA',(96,96),(0,0,0,0))
            layer.putalpha(Image.fromarray(a))
            layer.save(path/'X.png')
            np.testing.assert_array_equal(dict(crops(path))['X'],a)

    @staticmethod
    def page_sample(shift=0):
        image=np.full((212,560),255,np.uint8)
        for j in range(2):
            for k in range(9):
                x,y=25+k*58,18+j*103
                cv2.line(image,(x+8*shift,y),(x,y+65),0,2+shift)
                cv2.line(image,(x-8,y+37),(x+40,y+37-4*shift),0,2+shift)
                cv2.circle(image,(x+21,y+30),15,0,2)
        return image

    def test_unlabelled_pages(self):
        from handwriting.formula import math_page
        from tools.write_math import render
        page=self.page_sample(1)
        before=page.copy()
        f=math_page.measure(page)
        self.assertEqual(f.components,18)
        self.assertEqual(len(f.values),106)
        self.assertFalse(math_page.writer(f).letters)
        expr=r'x²+1=\frac{a}{b}'
        im=render(expr,page=page)
        self.assertEqual(render(expr,page=f).tobytes(),im.tobytes())
        self.assertNotEqual(render(expr,page=self.page_sample(3)).tobytes(),im.tobytes())
        self.assertNotEqual(render(expr,page=f,seed=5).tobytes(),im.tobytes())
        np.testing.assert_array_equal(page,before)
        with self.assertRaises(ValueError):render(expr,{'田':page},page=f)
        for bad in (np.zeros_like(page),np.full_like(page,255),page[:10],
                    page.astype(float),np.stack([page,page]),np.random.default_rng(42).integers(0,256,page.shape,dtype=np.uint8)):
            with self.assertRaises(ValueError):math_page.measure(bad)
        with patch.object(math_page,'PAGE_MODEL',Path('missing-page.npz')):
            with self.assertRaisesRegex(ValueError,'整页'):math_page.writer(f)

    def test_temporary_page_isolation(self):
        from handwriting.formula import math_page
        from concurrent.futures import ThreadPoolExecutor
        a,b=[math_page.measure(self.page_sample(k)) for k in (0,3)]
        def output():
            return ink_math.prepare('$1+2=3$',43,None,None)[1]['formulas'][0][1].a.tobytes()
        with patch('handwriting.formula.ink_math.writer',side_effect=lambda *args:Pen(43)) as profile:
            normal=output()
            with ink_math.page_reference(a):
                first=output()
                self.assertNotEqual(first,normal)
                with ThreadPoolExecutor(1) as pool:
                    self.assertEqual(pool.submit(output).result(),normal)
                with self.assertRaisesRegex(ValueError,'中断'):
                    with ink_math.page_reference(b):
                        self.assertNotEqual(output(),first)
                        raise ValueError('中断')
                self.assertEqual(output(),first)
            self.assertEqual(output(),normal)
            self.assertEqual(profile.call_count,3)

    def test_isolated_cli(self):
        """A new hand must work without the profile store and training cache."""
        from PIL import Image
        root=Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as folder:
            path=Path(folder)
            for folder in ('handwriting','handwriting/formula','tools'):
                (path/folder).mkdir(parents=True, exist_ok=True)
                shutil.copyfile(root/folder/'__init__.py',path/folder/'__init__.py')
            for file in (root/'handwriting/formula').glob('math_*.py'):
                shutil.copyfile(file,path/'handwriting/formula'/file.name)
            shutil.copyfile(root/'tools/write_math.py',path/'tools/write_math.py')
            installed=path/'shared_models'/'mathwriting'
            installed.mkdir(parents=True)
            for file in MODEL.parent.iterdir():
                if file.suffix in ('.json','.npz'):shutil.copyfile(file,installed/file.name)
            inputs=path/'手写字'
            inputs.mkdir()
            Image.fromarray(255-self.handwriting_sample(7,5)).save(inputs/'田.png')
            Image.fromarray(self.handwriting_sample(2,3)).save(inputs/'0031.png')
            # Unsupported symbols must be skipped before decoding image content.
            (inputs/'002B.png').write_bytes(b'ignored')
            out=path/'试写.png'
            cmd=[sys.executable,'-B','-m','tools.write_math',r'\sqrt{a+b}<\frac{3}{2}',
                 '--refs',str(inputs),'--out',str(out)]
            env=dict(os.environ,PYTHONPATH='',PYTHONIOENCODING='utf8')
            result=subprocess.run(cmd,cwd=path,capture_output=True,env=env,timeout=60)
            self.assertEqual(result.returncode,0,result.stderr.decode('utf8','replace'))
            saved=out.read_bytes()
            with Image.open(out) as im:
                self.assertEqual(im.format,'PNG')
                self.assertLess(im.getextrema()[0],100)
                self.assertGreater(im.width,150)
            result=subprocess.run(cmd,cwd=path,capture_output=True,env=env,timeout=60)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('文件已存在',result.stderr.decode('utf8','replace'))
            self.assertEqual(out.read_bytes(),saved)
            self.assertFalse((path/'profiles').exists())
            sample=path/'整页.png'
            Image.fromarray(self.page_sample(2)).save(sample)
            page=path/'页面结果.png'
            cmd=[sys.executable,'-B','-m','tools.write_math','x²+y²=z²','--page',str(sample),'--out',str(page)]
            result=subprocess.run(cmd,cwd=path,capture_output=True,env=env,timeout=60)
            self.assertEqual(result.returncode,0,result.stderr.decode('utf8','replace'))
            with Image.open(page) as im:self.assertLess(im.getextrema()[0],100)
            self.assertFalse((path/'profiles').exists())
            self.assertFalse((path/'tmp').exists())

    def test_profile_latin_uses_no_math_signs(self):
        from handwriting.training import latin_model
        saved=profiles.current
        calls=[]
        def fake(chars,rng):
            calls.extend(chars)
            return [self.handwriting_sample() for c in chars]
        with TemporaryDirectory() as folder,patch('handwriting.render.ink_preload.selection'):
            profile=profiles.Profile('p','样本',Path(folder))
            profile.models.mkdir()
            (profile.models/'latin.pt').touch()
            (profile.models/'math-calibration.json').write_text('invalid',encoding='utf8')
            profiles.activate(profile)
            try:
                with patch.object(latin_model,'predict',side_effect=fake):
                    pen=ink_math.writer(profile,None,13)
                    self.assertEqual(sorted(calls),sorted(string.digits+string.ascii_letters))
                    self.assertIn('+',pen.controls)
                    self.assertNotIn('+',pen.letters)
                    self.assertTrue(write('a+b=1',pen).a.any())
            finally:profiles.activate(saved)

    def test_transfer_counters_and_modes(self):
        model=parameters(WEIGHTS.stat().st_mtime_ns)
        from handwriting.formula.math_ink import LOOPS,has_loops
        for tablet in (True,False):
            for dx,w in ((-8,2),(0,4),(10,7)):
                a=self.handwriting_sample(dx,w)
                pen=apply(Pen(61),describe(a),{},model,tablet=tablet)
                for c,n in LOOPS.items():
                    for j in range(5):self.assertTrue(has_loops(pen.glyph(c).a,n),(c,w))
                for label in pen.bank:
                    self.assertGreater(int(pen.glyph(label).a.max()),100,label)
        self.assertEqual(ml.tokens('εϵ∈'),[r'\varepsilon',r'\epsilon',r'\in'])
        self.assertFalse(np.array_equal(write('ε',Pen()).a,write('ϵ',Pen()).a))

    def test_missing_transfer(self):
        with patch('handwriting.formula.math_transfer.WEIGHTS',Path('missing-transfer-parameters.json')):
            with self.assertRaisesRegex(ValueError,'迁移模型'):
                apply(Pen(),describe(self.handwriting_sample()),{})
            self.assertIsInstance(apply(Pen(),None,{}),Pen)

    def test_deterministic_repetitions(self):
        a=self.handwriting_sample()
        def run():
            return write('A+A+A',apply(Pen(19,letters={'A':a}),None,{'A':describe(a)})).a
        np.testing.assert_array_equal(run(),run())

    def test_motion_fields(self):
        state=parameters(WEIGHTS.stat().st_mtime_ns)
        m=state['motion']
        self.assertEqual((m['training'],m['targets'],m['probes']),(513,49568,9))
        self.assertEqual(len(set(m['labels'])),97)
        self.assertTrue(set(m['labels'])<=set(state['adapters']))
        a=from_references({'田':self.handwriting_sample(0,2)},8)
        b=from_references({'田':self.handwriting_sample(10,6)},8)
        self.assertNotEqual(a.motion['+'],b.motion['+'])
        self.assertEqual(a.motion['x'],b.motion['x'])
        self.assertTrue(all(max(abs(x),abs(y))<=.55 and 0<noise<1
                            for x,y,noise in a.motion.values()))
        # Training inputs do not mutate public or previously loaded pens.
        self.assertFalse(Pen().motion)
        self.assertFalse(Pen().controls)
        original={c:v[2] for c,v in a.controls.items()}
        write(r'\int_0^1 x^2 dx=\frac13',a)
        self.assertEqual(original,{c:v[2] for c,v in a.controls.items()})

    def test_learned_line_placement(self):
        from handwriting.formula.math_rhythm import place
        ref=describe(self.handwriting_sample())
        def render(text,enabled):
            p=apply(Pen(42),ref,{})
            self.assertIsNotNone(p.placement)
            p.structure=None
            if not enabled:p.placement=None
            return write(text,p).a
        for expr in (r'1+2=3',r'2x-5<7',r'\int f(x) dx'):
            a=render(expr,True)
            self.assertFalse(np.array_equal(a,render(expr,False)))
            np.testing.assert_array_equal(a,render(expr,True))
        for expr in (r'\frac{1+2}{3}',r'\sqrt{x+y}',r'\sum_{i=1}^{n} x_i',
                     r'\begin{pmatrix}1&0\\0&1\end{pmatrix}','x','A'*29):
            np.testing.assert_array_equal(render(expr,True),render(expr,False))
        p=apply(Pen(),ref,{})
        for c in ('.',r'\cdot'):
            dot=p.glyph(c)
            placed=place([c],[dot],p,p.placement)
            np.testing.assert_array_equal(placed.a,dot.a)
        # If a compact local copy omits the optional line parameters, keep
        # the previous layout, without loading any per-writer override.
        with patch('handwriting.formula.math_rhythm.PATH',Path('missing-rhythm-parameters.json')):
            p=apply(Pen(42),ref,{})
            self.assertIsNone(p.placement)
            fallback=write('1+2=3',p).a
        np.testing.assert_array_equal(fallback,render('1+2=3',False))

    def test_learned_structures(self):
        from handwriting.formula import math_structure
        ref=describe(self.handwriting_sample(4,4))
        def pen():
            return apply(Pen(87),ref,{})
        p=pen()
        self.assertIsNotNone(p.structure)
        self.assertEqual(p.structure['train'],16000)
        self.assertEqual(len(p.structure['coef']['both']),len(math_structure.features([],10,20)))
        def output(expr,enabled=True):
            p=pen()
            if not enabled:p.structure=None
            result=write(expr,p)
            self.assertEqual(p.curve_noise,1.)
            self.assertGreater(int(result.a.max()),100)
            return result.a
        for expr in (r'1+2=3',r'2x-5<7',r'\alpha+\beta=\pi',r'\begin{pmatrix}1&0\\0&1\end{pmatrix}'):
            np.testing.assert_array_equal(output(expr),output(expr,False))
        for expr in (r'x_i^2',r'\frac{1+2}{3}',r'\sqrt{x+y}',r'\sum_{i=1}^{n} x_i',
                     r'\left|\frac{2}{x_0}\right|',r'A=\begin{pmatrix}a_1&a_2\\b_1&b_2\end{pmatrix}'):
            a=output(expr)
            self.assertFalse(np.array_equal(a,output(expr,False)))
            np.testing.assert_array_equal(a,output(expr))
        expr=r'\frac{1}{2}'
        b=write(expr,p)
        blank=~(b.a>30).any(axis=1)
        self.assertGreaterEqual(blank[:b.axis].sum(),4)
        self.assertGreaterEqual(blank[b.axis:].sum(),4)
        self.assertGreater((b.a>80).sum(axis=1).max(),b.w*.6)
        with patch.object(math_structure,'PATH',Path('missing-structure.json')):
            q=pen()
            self.assertIsNone(q.structure)
            previous=write(expr,q).a
        np.testing.assert_array_equal(previous,output(expr,False))


if __name__=='__main__': unittest.main()
