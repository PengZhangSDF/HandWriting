# SPDX-License-Identifier: AGPL-3.0-only
"""Local few-shot English writing, shared by the desktop and phone.

References are aligned personal masks. The shared MathWriting trajectory
decoder supplies the pen paths for unseen labels. Generated ink is ephemeral.
"""
import string
import cv2
import numpy as np

ALPHABET=string.ascii_uppercase+string.ascii_lowercase


def _fit(label,mask):
    from handwriting.training.latin_model import geometry
    x,y,w,h=cv2.boundingRect(np.uint8(mask>45))
    if min(w,h)<1:
        raise ValueError('无法生成字母 '+label)
    height,bottom=geometry(label)
    scale=min(height/h,76/w)
    width,height=max(1,round(w*scale)),max(1,round(h*scale))
    left=(96-width)//2
    result=np.zeros((96,96),np.uint8)
    result[bottom-height:bottom,left:left+width]=cv2.resize(mask[y:y+h,x:x+w],(width,height),
        interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_CUBIC)
    return result


class Alphabet:
    def __init__(self,samples,seed=42):
        from handwriting.formula import math_transfer as transfer
        from handwriting.formula.math_ink import Pen
        from handwriting.formula.math_style import baseline
        self.actual={c:v for c,v in samples.items() if c in ALPHABET or c in string.digits}
        features={c:transfer.describe(a) for c,a in self.actual.items()}
        letters=[c for c,x in features.items() if c in ALPHABET and x is not None]
        if not letters:
            raise ValueError('请先核对并导入至少一个清晰的英文字母')
        # Use letter-conditioned measurements: a narrow "i" is not evidence
        # that all the writer's letters should be narrow.
        self.pen=Pen(seed,baseline((0,1,.045),self.actual))
        transfer.apply(self.pen,None,features,encoded=True)
        self.pen.curve_noise=.46
        residuals=[]
        for c in sorted(letters):
            reference=transfer.describe(self.pen.glyph(c).a)
            if reference is not None:
                residuals.append(features[c]-reference)
        n=len(residuals)
        delta=np.median(residuals,axis=0)*n/(n+3) if n else np.zeros(6)
        self.lean=float(np.clip(delta[0],-.16,.16))
        self.aspect=float(np.exp(np.clip(delta[2],-.16,.16)))
        self.weight=float(np.clip(delta[3]*34,-.55,.85))
        self.generated={}

    def tile(self,c):
        if c in self.actual:
            return self.actual[c].copy()
        if c not in ALPHABET+string.digits:
            raise ValueError('仅可补写英文字母和数字')
        if c not in self.generated:
            a=self.pen.glyph(c).a
            h,w=a.shape
            # Expand before shearing to retain detached dots and long tails.
            shift=abs(self.lean)*h
            matrix=np.float32([[self.aspect,-self.lean,3+max(0,self.lean*h)],[0,1,3]])
            a=cv2.warpAffine(a,matrix,(int(np.ceil(w*self.aspect+shift))+6,h+6),flags=cv2.INTER_CUBIC)
            if abs(self.weight)>.02:
                op=cv2.dilate if self.weight>0 else cv2.erode
                fraction=abs(self.weight)
                a=cv2.addWeighted(a,1-fraction,op(a,np.ones((3,3),np.uint8)),fraction,0)
            self.generated[c]=_fit(c,a)
        return self.generated[c].copy()
