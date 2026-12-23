# SPDX-License-Identifier: AGPL-3.0-only
"""MathWriting trajectory inference and a bounded, non-executing TeX subset."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from handwriting import PROJECT_ROOT
import random
import re

import cv2
import numpy as np

from handwriting.formula.math_style import Style

MODEL = PROJECT_ROOT/'shared_models'/'mathwriting'/'trajectory.npz'
TOKEN = re.compile(r'\\(?:begin|end)\{[A-Za-z]+\}|\\mathbb\{[A-Za-z]\}|\\[A-Za-z]+|\\.|[^\s]')
WORDS = set('sin cos tan cot sec csc arcsin arccos arctan log ln exp lim max min sup inf det gcd dim mod sinh cosh tanh arg rank'.split())
ALIAS = dict(zip('−×÷±∓≤≥≠≈∞∑∏∫∮∂∇→⇒↔∈∉⊂⊆∪∩∀∃·√′',
                 '- times div pm mp le ge ne approx infty sum prod int oint partial nabla rightarrow Rightarrow leftrightarrow in notin subset subseteq cup cap forall exists cdot sqrt prime'.split()))
ALIAS.update(dict(zip('αβγδεζηθικλμνξπρστυφχψωΓΔΘΛΞΠΣΥΦΨΩ',
                      'alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi pi rho sigma tau upsilon phi chi psi omega Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega'.split())))
ALIAS.update({'−':'-',"'":'prime','%':'%','#':'#','ε':'varepsilon','ϵ':'epsilon'})
SYN = dict(leq='le',geq='ge',neq='ne',to='rightarrow',gets='leftarrow',dfrac='frac',tfrac='frac',
           lbrace='{',rbrace='}',lvert='vert',rvert='vert',vert='|',Vert='||',land='wedge',lor='vee',
           cdotp='cdot',widehat='hat',bar='overline',overrightarrow='vec',setminus='backslash')
BIG = set('sum prod bigcap bigcup bigoplus bigvee bigwedge'.split())
ACCENTS = set('hat vec overline underline tilde dot ddot'.split())

# Reject collapsed loops before ranking variants by the writer's slant.
LOOPS = {**dict.fromkeys('069adopq',1),'8':2,
         **{chr(92)+s:1 for s in ('sigma','rho','delta','alpha')},
         **{chr(92)+s:2 for s in ('theta','infty','phi','beta')}}


def loop_count(xy):
    canvas = np.zeros((80,80),np.uint8)
    for stroke in np.rint(40+xy*65).astype(np.int32):
        cv2.polylines(canvas,[stroke],False,1,4)
    _,_,stats,_ = cv2.connectedComponentsWithStats(1-canvas)
    return int((stats[2:,4]>40).sum())


def has_loops(a,required):
    """Check the final raster too. A heavy nib can seal a small counter."""
    _,_,stats,_=cv2.connectedComponentsWithStats(np.uint8(np.pad(a,1)<80))
    return int((stats[2:,4]>10).sum())>=required


@lru_cache(2)
def load(path,stamp):
    bank = defaultdict(list)
    with np.load(path,allow_pickle=False) as z:
        paths,offsets = z['paths'],z['offsets']
        for i,(label,score) in enumerate(zip(z['labels'],z['scores'])):
            bank[str(label)].append((float(score),paths[:,offsets[i]:offsets[i+1]]))
    for label,count in LOOPS.items():
        good = [(s,b) for s,b in bank.get(label,()) if loop_count(b[0])>=count]
        if good: bank[label]=good
    return dict(bank)


def crop(a):
    x,y,w,h = cv2.boundingRect(np.uint8(a>24))
    if not w: raise ValueError('公式笔画缺失')
    return a[y:y+h,x:x+w].copy()


@dataclass
class Box:
    a: np.ndarray
    axis: int
    @property
    def w(self): return self.a.shape[1]
    @property
    def h(self): return self.a.shape[0]
    @property
    def bottom(self): return self.h-self.axis


def resize(b,scale,sy=None):
    sy = scale if sy is None else sy
    w,h = max(1,round(b.w*scale)),max(1,round(b.h*sy))
    if w*h>8000000: raise ValueError('公式过大，请分行')
    return Box(cv2.resize(b.a,(w,h),interpolation=cv2.INTER_AREA if sy<1 else cv2.INTER_CUBIC),round(b.axis*sy))


def merge(items):
    # Each item has a left edge and top relative to the shared math axis.
    top = min(y for b,x,y in items)
    h = max(y+b.h for b,x,y in items)-top
    w = max(x+b.w for b,x,y in items)
    if w*h>8000000 or w>32000 or h>4096: raise ValueError('公式过大，请拆分')
    a = np.zeros((h,w),np.uint8)
    for b,x,y in items:
        dst = a[y-top:y-top+b.h,x:x+b.w]
        np.maximum(dst,b.a,out=dst)
    return Box(a,-top)


class Pen:
    def __init__(self,seed=42,style=Style(),letters=None,path=MODEL):
        self.rng = random.Random(seed)
        self.style = style
        self.letters = letters or {}
        if not path.is_file(): raise ValueError('未安装 MathWriting 公式模型，请按「模型说明」安装 shared_models/mathwriting')
        self.bank = load(path,path.stat().st_mtime_ns)
        self.selected = {}
        self.adapters = {}
        self.line_angle = 0.
        self.latin_scale = 1.
        self.controls = {}
        self.spacing = 9
        self.variation = None
        self.repetitions = set()
        self.layout_coef = None
        self.placement = None
        self.structure = None
        self.curve_noise = 1.
        self.nib_mode = 'full'
        self.motion = {}

    def curves(self,label):
        if label==r'\varepsilon':
            # MathWriting combines both Greek forms in one class. The third
            # mean curve has two lobes. Keep the lunate form for \epsilon.
            modes=self.bank[r'\epsilon']
            b=modes[min(2,len(modes)-1)][1]
            return b[0]+self.rng.uniform(-.48,.48)*self.curve_noise*b[1]+self.rng.uniform(-.42,.42)*self.curve_noise*b[2]
        if label not in self.bank: raise ValueError('暂不支持公式符号 '+label)
        modes = self.bank[label]
        if label not in self.selected:
            def cost(mode):
                score,b = mode
                xy = b[0]
                dx,dy = np.diff(xy,axis=1).reshape(-1,2).T
                keep = abs(dx)<.48*abs(dy)
                lean = np.median(-dx[keep]/dy[keep]) if keep.any() else 0
                return 2*(1-score)+abs(lean-self.style.lean)*.48
            if label in self.adapters:
                self.selected[label] = modes[self.adapters[label][0]][1]
            else:
                self.selected[label] = min(modes,key=cost)[1] if self.style!=Style() else modes[0][1]
        b = self.selected[label]
        center,noise=b[0],self.curve_noise
        if label in self.motion:
            dx,dy,limit=self.motion[label]
            center=b[0]+dx*b[1]+dy*b[2]
            noise=min(noise,limit)
        xy = center+self.rng.uniform(-.48,.48)*noise*b[1]+self.rng.uniform(-.42,.42)*noise*b[2]
        if label in LOOPS and loop_count(xy)<LOOPS[label]: return b[0].copy()
        return xy

    def stroke(self,xy,weight):
        xy = xy-xy.min((0,1))
        up = 3
        pad = int(weight*up)+4
        w,h = np.ceil(xy.max((0,1))*up).astype(int)+2*pad
        if int(w)*int(h)>16000000: raise ValueError('公式笔画过长')
        a = np.zeros((h,w),np.uint8)
        for pts in np.rint(xy*up+pad).astype(np.int32):
            # A mild taper at stroke ends. InkML does not carry pressure.
            for start,end,k in ((0,4,.78),(3,34,1.),(33,40,.82)):
                cv2.polylines(a,[pts[start:end]],False,255,max(1,round(weight*up*k)-1),cv2.LINE_AA)
        return crop(cv2.resize(a,(max(1,w//up),max(1,h//up)),interpolation=cv2.INTER_AREA))

    def preserve_loops(self,a,label,xy,width,target,vertical):
        required=LOOPS.get(label,0)
        if not required or has_loops(a,required):return a
        # Try the predicted shape at a smaller nib width, then nearby
        # class templates. No personal reference is modified in this step.
        candidates=[xy]
        for _,basis in self.bank[label]:
            q=basis[0].copy()
            w,h=np.ptp(q,(0,1))
            q*=target/max(.15,h if vertical else max(w,h))
            q[:,:,0]=q[:,:,0]*self.style.aspect-q[:,:,1]*self.style.lean*.6
            q[:,:,1]+=q[:,:,0]*self.line_angle
            candidates.append(q)
        for q in candidates:
            for weight in (min(width,target*.078),min(width*.77,target*.055),target*.095):
                trial=self.stroke(q,weight)
                if has_loops(trial,required):return trial
        return a

    def bar(self,width):
        xy = self.curves(r'\frac')
        xy[:,:,0] *= width/np.ptp(xy[:,:,0])
        xy[:,:,1] *= min(90,width*.45)
        a = self.stroke(xy,64*self.style.weight)
        return Box(a,len(a)//2)

    def radical(self,inside,index,hook_ratio=.45):
        # Stretch only the roof. Preserve the hook and keep it left of the argument.
        xy = self.bank[r'\sqrt'][0][1][0].copy()
        xy -= xy.min((0,1))
        xy /= xy.max((0,1))
        hook = int(np.clip(inside.h*hook_ratio,30,65))
        x,y = xy[:,:,0],xy[:,:,1]
        x[:] = np.interp(x,[0,.245,1],[0,hook,hook+inside.w+15])
        y[:] *= np.where(x<hook,inside.h+18,22)
        a = self.stroke(xy,self.style.weight*66)
        root = Box(a,inside.axis+15)
        parts = [(root,0,-root.axis),(inside,hook+6,-inside.axis)]
        if index:
            idx = resize(index,.5)
            shift = max(0,idx.w-hook//3)
            parts = [(b,x+shift,y) for b,x,y in parts]+[(idx,0,-root.axis+inside.h//3-idx.h)]
        return merge(parts)

    def glyph(self,label):
        name = label.lstrip('\\')
        if name in ('triangle','bigcirc'):
            return self.glyph(r'\Delta' if name=='triangle' else r'\circ')
        if name=='triangleleft':
            a = cv2.rotate(self.glyph(r'\Delta').a,cv2.ROTATE_90_COUNTERCLOCKWISE)
            return Box(a,len(a)//2)
        if name=='sqsubseteq':
            bracket = self.glyph('[')
            b = resize(bracket,52/bracket.w,45/bracket.h)
            bar = self.bar(55)
            return merge([(b,0,-29),(bar,0,24)])
        if name.startswith('mathbb{') and label not in self.bank and label[-2].isupper():
            # Add an inner stem parallel to the left edge of the capital.
            base = self.glyph(label[-2])
            a = base.a.copy()
            yy = np.flatnonzero((a>100).any(1))
            xx = np.argmax(a[yy]>100,1)
            stem = np.stack([xx+max(6,round(.16*base.w)),yy],1).astype(np.int32)
            cv2.polylines(a,[stem[5:-5]],False,255,3,cv2.LINE_AA)
            return Box(a,base.axis)
        s = self.style
        size = 67*self.rng.uniform(.969,1.031)
        rel,center = 1.,0.
        if name in BIG: rel=1.24
        elif name in ('int','oint','iint'): rel=1.68
        elif name in ('(',')','[',']','{','}','|','/','||'): rel=1.12
        elif name in ('cdot','bullet','.','dot'): rel=.10
        elif name in (',',';','prime'): rel=.30
        elif name in ('times','div','pm','mp','approx','ne','ge','le','infty','rightarrow','leftarrow','Rightarrow') or name in ('+','-','=','<','>'): rel=.78
        elif len(name)==1 and name in 'aceimnorsuvwxz': rel,center=.72,.13
        elif name in ('alpha','pi','omega','sigma','theta','mu','epsilon','varepsilon','delta'): rel,center=.82,.08
        elif len(name)==1 and name in 'gjpqy': rel,center=.96,.22
        if name in ('.',','): center=.43
        if name=='prime': center=-.40
        target = size*rel
        if label in self.letters:
            a = crop(self.letters[label])
            k = target/a.shape[0]
            scale = self.latin_scale if label=='x' else 1.
            # Vary repeated letters within measured bounds. The first
            # occurrence retains the size of the original reference.
            if label in self.repetitions and self.variation is not None:
                dh,dw=[np.clip(self.rng.gauss(0,sigma),-.09,.09) for sigma in self.variation]
                target*=np.exp(dh)
                k*=np.exp(dw)
            self.repetitions.add(label)
            a = cv2.resize(a,(max(3,round(a.shape[1]*k*scale)),round(target)),interpolation=cv2.INTER_CUBIC)
        elif name in ('cdot','dot','.','bullet'):
            a = np.zeros((12,12),np.uint8)
            cv2.circle(a,(6,6),4 if name=='bullet' else 3,255,-1,cv2.LINE_AA)
            a = crop(a)
        else:
            xy = self.curves(label)
            w,h = np.ptp(xy,(0,1))
            vertical = (len(name)==1 and name.isalnum()) or name in ('int','oint','iint','(',')','[',']','|')
            xy *= target/max(.15,h if vertical else max(w,h))
            if name=='=':
                xy[:,:,1] *= .35/max(.25,h/max(w,.01))
            if name=='infty':
                xy[:,:,1] *= .55/max(.2,h/max(w,.01))
            _,ratio,tilt,slope,gain = self.adapters.get(label,(0,1.,0.,0.,1.))
            if label in self.controls or (name=='varepsilon' and r'\epsilon' in self.controls):
                from handwriting.formula.math_warp import deform
                if name=='varepsilon':
                    grid,matrix,weight=self.controls[r'\epsilon']
                    control=np.zeros_like(grid),matrix,weight
                else:
                    control=self.controls[label]
                xy,width = deform(xy,control)
                a = self.stroke(xy,width)
                a = self.preserve_loops(a,label,xy,width,target,vertical)
            else:
                xy[:,:,0] = xy[:,:,0]*s.aspect*ratio-xy[:,:,1]*(s.lean*.6+tilt)
                xy[:,:,1] += xy[:,:,0]*(slope+self.line_angle)
                a = self.stroke(xy,size*s.weight*gain)
        return Box(a,round(len(a)/2-center*size+self.rng.gauss(0,size*s.wobble)))
