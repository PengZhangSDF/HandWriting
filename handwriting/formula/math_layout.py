# SPDX-License-Identifier: AGPL-3.0-only
"""Recursive box layout for inline handwriting. No shell or TeX engine."""
import re
from copy import copy
import unicodedata
import numpy as np
from handwriting.formula import math_structure
from handwriting.formula import math_rhythm
from handwriting.formula.math_ink import (ACCENTS, ALIAS, BIG, SYN, TOKEN, WORDS, Box, Pen, merge, resize)

_SUPERSCRIPTS = dict(zip('⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱᵃᵇᶜᵈᵉᶠᵍʰʲᵏˡᵐᵒᵖʳˢᵗᵘᵛʷˣʸᶻ',
                         '0123456789+-=()niabcdefghjklmoprstuvwxyz', strict=True))
_SUBSCRIPTS = dict(zip('₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ',
                       '0123456789+-=()aehijklmnoprstuvx', strict=True))
_SCRIPTS = re.compile('['+''.join(_SUPERSCRIPTS)+']+|['+''.join(_SUBSCRIPTS)+']+')
_UNICODE = {c:'\\'+s for c,s in zip('⇔∅≡∝⊥⊙⊕⊗⊖∧∨¬∋⊃⊇∠≪≫≃≅←↦⟶⌊⌋⌈⌉⟨⟩∬⋅∘ℏ∼⋮ϕϑςϖ∥',
            'Leftrightarrow emptyset equiv propto perp odot oplus otimes ominus wedge vee neg ni supset supseteq angle ll gg simeq cong leftarrow mapsto longrightarrow lfloor rfloor lceil rceil langle rangle iint cdot circ hbar sim vdots varphi vartheta varsigma varpi |'.split(),strict=True)}
_UNICODE.update({c:r'\mathbb{'+s+'}' for c,s in zip('ℕℤℚℝℂℙ','NZQRCP',strict=True)})
_UNICODE.update({'…':r'\ldots','⋯':r'\cdots','∴':r'\therefore','∵':r'\because','°':r'^{\circ}',
                 '∛':r'\sqrt[3]', '∜':r'\sqrt[4]', '∓':r'\mp', '∶':':', '△':r'\triangle',
                 '（':'(', '）':')','，':',','：':':','；':';','＋':'+','－':'-','＝':'=','＜':'<','＞':'>',
                 '［':'[','］':']','／':'/','｜':'|','！':'!','％':r'\%'})
_UNICODE.update({chr(k+0xfee0):chr(k) for k in range(33,127) if chr(k).isalnum()})
_UNICODE_TABLE = str.maketrans({k:' '+s+' ' for k,s in _UNICODE.items()})
_DELIMS = {'(':')','[':']',r'\{':r'\}'}
_SIZABLE = {'(',')','[',']','|',r'\|',r'\{',r'\}',r'\langle',r'\rangle',
            r'\lfloor',r'\rfloor',r'\lceil',r'\rceil','.'}


def readable_input(expr):
    """Keep adjacent script digits together, and separate commands from text."""
    if len(expr)>10000:raise ValueError('公式太长，请拆成多行')
    if not expr.isascii():
        def script(match):
            part = match[0]
            which, table = ('^',_SUPERSCRIPTS) if part[0] in _SUPERSCRIPTS else ('_',_SUBSCRIPTS)
            body = ''.join(table[c] for c in part)
            return which + (body if len(body)==1 else '{'+body+'}')
        expr = _SCRIPTS.sub(script,expr)
        # Mathematical alphanumeric characters pasted from an equation editor.
        expr = ''.join(unicodedata.normalize('NFKC',c) if 0x1d400<=ord(c)<=0x1d7ff else c for c in expr)
        expr = expr.translate(_UNICODE_TABLE)
    return expr


def tokens(expr):
    out = []
    blackboard = []
    level = 0
    for t in TOKEN.findall(readable_input(expr)):
        if t==r'\mathbb':
            blackboard.append(level+1)
            continue
        if t=='{': level+=1
        if t=='}':
            if blackboard and blackboard[-1]==level: blackboard.pop()
            level-=1
        if t==']' and out[-2:]==[r'\sqrt','[']:
            out.pop()
            continue
        if blackboard and len(t)==1 and t.isascii() and t.isupper():
            t=r'\mathbb{'+t+'}'
            if blackboard[-1]>level: blackboard.pop()
        if t in (r'\displaystyle',r'\limits',r'\,',r'\!',r'\;',r'\:',r'\ ',
                 r'\textstyle',r'\nolimits', r'\big',r'\Big',r'\bigl',r'\bigr'):
            continue
        if t in ALIAS:
            t = '-' if t=='−' else '\\'+ALIAS[t]
        if t.startswith('\\'):
            name = SYN.get(t[1:],t[1:])
            if name in ('lVert','rVert','parallel'): name='||'
            if name=='dots':name='ldots'
            if name in ('dbinom','tbinom'):name='binom'
            if name=='bmod':name='mod'
            if name in WORDS:
                out.extend(name)
                continue
            t = {'vert':'|','|':'|','||':r'\|'}.get(name,'\\'+name) if t!=r'\|' else t
        out.append(t)
    if blackboard: raise ValueError('缺少黑板粗体参数')
    if len(out)>512: raise ValueError('公式太长，请拆成多行')
    return out


def row(items,gap):
    if len(items)==1: return items[0]
    x,parts = 0,[]
    for b in items:
        parts.append((b,x,-b.axis))
        x += b.w+gap
    return merge(parts)


def scripts(base,sup,sub,big,rules=None):
    if not sup and not sub: return base
    top = resize(sup,rules['sup'] if rules else .61) if sup else None
    low = resize(sub,rules['sub'] if rules else .61) if sub else None
    if big:
        w = max(b.w for b in (base,top,low) if b)
        parts = [(base,(w-base.w)//2,-base.axis)]
        if top: parts.append((top,(w-top.w)//2,-base.axis-top.h-6))
        if low: parts.append((low,(w-low.w)//2,base.bottom+6))
    else:
        parts = [(base,0,-base.axis)]
        dx,up,down = (round(rules[k]) for k in ('offset','up','down')) if rules else (4,13,14)
        if top: parts.append((top,base.w+dx,min(-12,-base.axis+up)-top.h))
        if low: parts.append((low,base.w+dx,max(12,base.bottom-down)))
    return merge(parts)


class Formula:
    def __init__(self,expr,pen=None):
        self.ts = tokens(expr)
        self.i = 0
        self.pen = pen or Pen()
        self.rules = None
        if self.pen.structure and self.pen.placement and math_structure.needed(self.ts):
            self.rules = self.pen.structure['rules']
            # Share the RNG and selected stroke variants, but keep the
            # amplitude setting local to this expression.
            self.pen = copy(self.pen)
            self.pen.curve_noise = self.rules['noise']
            gains = self.pen.structure.get('nib',{}).get(self.pen.nib_mode,{})
            if gains:
                # Only this expression changes. Standalone glyphs, personal
                # letters and subsequent formulas retain their own widths.
                self.pen.controls=self.pen.controls.copy()
                for c,gain in gains.items():
                    if c in self.pen.controls:
                        grid,matrix,width=self.pen.controls[c]
                        self.pen.controls[c]=grid,matrix,width*gain
        self.flat = None

    def peek(self): return self.ts[self.i] if self.i<len(self.ts) else ''

    def pop(self,expect=None):
        t = self.peek()
        if not t or (expect and t!=expect): raise ValueError('公式缺少 '+(expect or '参数'))
        self.i += 1
        return t

    def atom(self,depth):
        if depth>32: raise ValueError('公式嵌套超过 32 层')
        t = self.pop()
        if t=='{':
            b = self.sequence(depth,('}',))
            self.pop('}')
            return b
        if t==r'\\': return self.pen.glyph(r'\backslash')
        if t in (r'\quad',r'\qquad'):
            # Adjacent cells already contribute normal pen spacing. Leave a
            # clear gap between two equations without inventing a pen stroke.
            width = 64 if t==r'\quad' else 128
            return Box(np.zeros((2,max(1,width-self.pen.spacing)),np.uint8),1)
        if t==r'\_':
            line=self.pen.bar(41)
            line.axis=-32
            return line
        if t in ('}','^','_','&',r'\right') or t.startswith(r'\end'):
            raise ValueError('请检查公式中 '+t+' 的位置')
        if t==r'\left':
            left = self.pop()
            inside = self.sequence(depth,(r'\right',))
            self.pop(r'\right')
            right = self.pop()
            if left not in _SIZABLE or right not in _SIZABLE:
                raise ValueError('请检查公式的左右定界符')
            parts = [inside]
            if left!='.':parts.insert(0,self.delimiter(left,inside))
            if right!='.':parts.append(self.delimiter(right,inside))
            return row(parts,7)
        if t in (r'\mathrm',r'\mathbf',r'\mathit',r'\operatorname',r'\text'):
            return self.atom(depth+1)
        if t==r'\binom':
            top, bottom = [resize(self.atom(depth+1),.85) for _ in range(2)]
            w = max(top.w,bottom.w)
            body = merge([(top,(w-top.w)//2,-top.h-6),(bottom,(w-bottom.w)//2,6)])
            return row([self.delimiter('(',body),body,self.delimiter(')',body)],6)
        if t==r'\pmod':
            base = row([self.pen.glyph(c) for c in 'mod']+[self.atom(depth+1)],8)
            return row([self.delimiter('(',base),base,self.delimiter(')',base)],6)
        if t in (r'\cdots',r'\ldots'):
            return row([self.pen.glyph(r'\cdot' if t==r'\cdots' else '.') for _ in range(3)],10)
        if t in (r'\therefore',r'\because'):
            dots = [self.pen.glyph(r'\cdot') for _ in range(3)]
            sign = 1 if t==r'\therefore' else -1
            return merge([(b,x,y*sign-b.axis) for b,(x,y) in zip(dots,((17,-14),(0,14),(34,14)))])
        if t==r'\frac':
            args = []
            size,pad,extra = ((self.rules['frac'],round(self.rules['pad']),round(self.rules['extra']))
                              if self.rules else (.82,8,18))
            for _ in range(2):
                if self.ts[self.i:self.i+2]==['{','}']:
                    # Empty premises/conclusions are valid for inference rules.
                    self.i+=2
                    args.append(Box(np.zeros((1,1),np.uint8),0))
                else:
                    args.append(resize(self.atom(depth+1),size))
            a,b = args
            if a.w==b.w==1: raise ValueError('分式为空')
            bar = self.pen.bar(max(a.w,b.w)+extra)
            w = max(bar.w,a.w,b.w)
            return merge([(bar,(w-bar.w)//2,-bar.axis),(a,(w-a.w)//2,-bar.axis-pad-a.h),
                          (b,(w-b.w)//2,bar.bottom+pad)])
        if t==r'\sqrt':
            idx = None
            if self.peek()=='[':
                self.pop()
                idx = self.sequence(depth,(']',))
                self.pop(']')
            if self.ts[self.i:self.i+2]==['{','}']:
                self.i+=2
                return self.pen.radical(Box(np.zeros((48,43),np.uint8),24),idx)
            return self.pen.radical(self.atom(depth+1),idx,self.rules['hook'] if self.rules else .45)
        if t.startswith(r'\begin{'): return self.matrix(t,depth)
        if t==r'\not':
            base = self.atom(depth+1)
            slash = self.pen.glyph('/')
            slash = resize(slash,.78*base.w/slash.w,(base.h+16)/slash.h)
            return merge([(base,0,-base.axis),(slash,(base.w-slash.w)//2,-base.axis-8)])
        if t[1:] in ACCENTS:
            if self.ts[self.i:self.i+2]==['{','}'] and t==r'\hat':
                self.i+=2
                return self.pen.glyph(t)
            body = self.atom(depth+1)
            if t in (r'\overline',r'\underline'): mark = self.pen.bar(body.w)
            elif t==r'\ddot': mark = row([self.pen.glyph(r'\dot') for _ in range(2)],7)
            else:
                mark = self.pen.glyph(t)
                if t!=r'\dot': mark = resize(mark,max(.4,body.w/mark.w),min(.8,19/mark.h))
            w = max(body.w,mark.w)
            y = body.bottom+6 if t==r'\underline' else -body.axis-6-mark.h
            return merge([(body,(w-body.w)//2,-body.axis),(mark,(w-mark.w)//2,y)])
        result = self.pen.glyph(t)
        if self.rules:
            return math_rhythm.letter_box(t,result,self.pen,self.pen.placement,
                                          self.rules['size'],self.rules['center'])
        return result

    def matrix(self,t,depth):
        env = t[7:-1]
        bounds = {'matrix':'','pmatrix':'()','bmatrix':'[]','vmatrix':'||','cases':r'\{',
                  'aligned':'','gathered':'','Bmatrix':(r'\{',r'\}'),'Vmatrix':(r'\|',r'\|')}
        if env not in bounds: raise ValueError('暂不支持环境 '+env)
        end = r'\end{'+env+'}'
        grid = [[]]
        while True:
            stops = ('&',r'\\',end)
            cell = Box(np.zeros((55,24),np.uint8),27) if self.peek() in stops else self.sequence(depth,stops)
            grid[-1].append(cell)
            sep = self.pop()
            if sep==end: break
            if sep==r'\\':
                if self.peek()==end:
                    self.pop()
                    break
                grid.append([])
        widths = [max(line[i].w for line in grid if i<len(line)) for i in range(max(map(len,grid)))]
        y,parts = 0,[]
        for line in grid:
            x = 0
            axis = max(b.axis for b in line)
            for col,(w,b) in enumerate(zip(widths,line)):
                offset=(w-b.w)//2
                if env=='aligned':offset=w-b.w if col%2==0 else 0
                if env=='cases':offset=0
                parts.append((b,x+offset,y+axis-b.axis))
                x += w+22
            y += axis+max(b.bottom for b in line)+17
        b = merge(parts)
        if not b.a.any(): raise ValueError('矩阵为空')
        b.axis = b.h//2
        if not bounds[env]: return b
        l = r'\{' if env=='cases' else bounds[env][0]
        args = [self.delimiter(l,b),b]
        if env!='cases': args.append(self.delimiter(bounds[env][1],b))
        return row(args,7)

    def delimiter(self,t,b):
        d = self.pen.glyph(t)
        d = resize(d,1,(b.h+12)/d.h)
        d.axis = b.axis+6
        return d

    def sequence(self,depth=0,stop=()):
        items,stack = [],[]
        labels = []
        while self.peek() and self.peek() not in stop:
            t = self.peek()
            b = self.atom(depth+1)
            if t in _DELIMS: stack.append((len(items),t))
            if t in _DELIMS.values() and stack:
                start,left = stack.pop()
                inside = items[start+1:]
                if inside:
                    high = max(x.axis for x in inside)
                    low = max(x.bottom for x in inside)
                    if high+low>90:
                        for pos,old in [(start,items[start]),(None,b)]:
                            new = resize(old,1,(high+low+12)/old.h)
                            new.axis = high+6
                            if pos is None: b=new
                            else: items[pos]=new
            limits = {}
            while self.peek() in ('^','_'):
                which = self.pop()
                if which in limits: raise ValueError('重复的上下标，请用花括号分组')
                limits[which] = self.atom(depth+1)
            items.append(scripts(b,limits.get('^'),limits.get('_'),t[1:] in BIG,self.rules))
            labels.append(t)
        if not items: raise ValueError('公式或分组为空')
        # Preserve top-level cells for learned spacing. Never move a limit,
        # nested argument, accent or matrix independently from its base.
        if depth==0 and len(items)==len(self.ts):
            self.flat=items
        if self.rules:
            return math_structure.compose(items,labels,self.pen,self.rules)
        return row(items,self.pen.spacing)

    def render(self):
        result = self.sequence()
        if not result.a.any():
            raise ValueError('公式缺少可书写的内容')
        return result
