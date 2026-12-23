# SPDX-License-Identifier: AGPL-3.0-only
"""Shared cross-script transfer. Only statistics of the current references enter inference."""
from functools import lru_cache
from handwriting import PROJECT_ROOT
import json
import cv2
import numpy as np

from handwriting.formula.math_style import Style

WEIGHTS=PROJECT_ROOT/'shared_models'/'mathwriting'/'transfer.json'


def normalized(a):
    """Keep the original aspect ratio and use a common 56 px ink extent."""
    from handwriting.formula.math_ink import crop
    a=crop(a)
    h,w=a.shape
    k=56/max(w,h)
    return cv2.warpAffine(a,np.float32([[k,0,32-k*w/2],[0,k,32-k*h/2]]),(64,64))


def describe(a):
    """Slant, line angle, log aspect and relative stroke width at a common scale."""
    x,y,w,h=cv2.boundingRect(np.uint8(a>90))
    if max(w,h)<5 or not min(w,h):return None
    k=72/max(w,h)
    b=cv2.warpAffine(a,np.float32([[k,0,42-k*(x+w/2)],[0,k,42-k*(y+h/2)]]),(84,84))
    m=np.uint8(b>90)
    if m.sum()<32 or m.sum()>4500:return None
    # Estimate thickness by area over half the total edge length. In small
    # scans, distance-transform peaks alone quantize most hands to 2-3 bins.
    soft=cv2.GaussianBlur(np.float32(b)*(1/255),(5,5),.7)
    dx=cv2.Sobel(soft,cv2.CV_32F,1,0,scale=.125)
    dy=cv2.Sobel(soft,cv2.CV_32F,0,1,scale=.125)
    width=2*soft.sum()/max(1.,np.hypot(dx,dy).sum())/72
    moments=cv2.moments(soft)
    cross=moments['mu11']/np.sqrt(max(1.,moments['mu20']*moments['mu02']))
    count=int((normalized(a)>110).sum())
    if count<8:return None
    mass=np.log(count)
    blur=cv2.GaussianBlur(b,(9,9),1.7)
    gx=cv2.Sobel(blur,cv2.CV_32F,1,0)
    gy=cv2.Sobel(blur,cv2.CV_32F,0,1)
    def angle(u,v):
        sel=(abs(u)>75)&(abs(v)<.65*abs(u))
        if sel.sum()<16:return 0.
        r=v[sel]/u[sel]
        return float(np.average(r,weights=abs(u[sel])**2/(.1+r*r)))
    return np.array([angle(gx,gy),-angle(gy,gx),np.log(w/h),width,mass,cross],float)


def summarize(values):
    rows=[a for a in values if a is not None]
    return np.median(rows,0) if rows else None


def features(chinese,letters,centers):
    # Normalize by the expected geometry of the source letter. A reference
    # containing only narrow letters must not force every operator to be narrow.
    residuals=[a-np.asarray(centers[c]) for c,a in letters.items() if a is not None and c in centers]
    values=[]
    for part in (chinese,summarize(residuals)):
        values.extend([0.]*7 if part is None else [1.,*part])
    values.append(min(1.,len(residuals)/20.)**.5 if residuals else 1.)
    return np.array(values,float)


@lru_cache(2)
def parameters(stamp):
    model=json.loads(WEIGHTS.read_bytes())
    if model['version']!=2:raise ValueError('公式迁移模型版本不符')
    return model


def correct_acquisition(values,part):
    x=np.clip((values-part['mean'])/part['scale'],-2.5,2.5)
    return x@part['coef']+part['bias']


def spacing(params,x):
    estimate=np.r_[1.,x[8:14]]@params['coef']
    return int(np.clip(round(67*estimate),6,23))


def vector(model,chinese,letters,*,tablet=False,encoded=False):
    inputs=features(chinese,letters,model['centers'])
    if not (inputs[0] or inputs[7]):return None
    if 'inputs' in model:
        if tablet and inputs[0]:inputs[1:7]=correct_acquisition(inputs[1:7],model['inputs']['tablet'])
        if encoded and inputs[7]:inputs[8:14]=correct_acquisition(inputs[8:14],model['inputs']['latin'])
    for start in (0,7):
        if not inputs[start]:inputs[start+1:start+7]=model['mean'][start+1:start+7]
    z=np.clip((inputs-model['mean'])/model['scale'],-2.5,2.5)
    z[8:14]*=inputs[-1]
    z[-1]=1.-inputs[-1]
    if not np.isfinite(z).all():raise ValueError('无效的笔迹特征')
    return z


def predict(model,x):
    if x is None:return None
    y=np.array(model['bias'])+x@model['coef']
    if not np.isfinite(y).all():raise ValueError('无效的笔迹特征')
    tilt,angle,aspect,width=np.clip(y,[-.25,-.16,-.24,.042],[.25,.16,.23,.106])
    return Style(float(tilt),float(np.exp(aspect)),float(width),.032),float(angle)


def apply(pen,chinese,letters,model=None,*,tablet=False,encoded=False):
    if chinese is None and not letters:return pen
    if model is None:
        if not WEIGHTS.is_file():raise ValueError('未安装 MathWriting 公式迁移模型')
        model=parameters(WEIGHTS.stat().st_mtime_ns)
    x=vector(model,chinese,letters,tablet=tablet,encoded=encoded)
    return apply_vector(pen,x,model)


def apply_vector(pen,x,model):
    """Apply the same decoder to supervised crops and unlabelled pages."""
    result=predict(model,x)
    if result is None:return pen
    pen.style,pen.line_angle=result
    pen.adapters=model['adapters']
    pen.latin_scale=model['latin_scale']
    if 'spacing' in model:
        from handwriting.formula import math_rhythm
        pen.spacing=spacing(model['spacing'],x)
        pen.variation=np.clip(np.asarray(model['spacing']['std'])*.28,.012,.06)
        pen.layout_coef=model.get('layout_coef',{}).get('both' if pen.letters else 'chinese')
        if math_rhythm.PATH.is_file():
            pen.placement=math_rhythm.parameters(math_rhythm.PATH.stat().st_mtime_ns)
            from handwriting.formula import math_structure
            if math_structure.PATH.is_file():
                pen.structure=math_structure.parameters(math_structure.PATH.stat().st_mtime_ns)
            pen.nib_mode='few' if x[-1]>.01 else 'full'
    if 'warp' in model:
        from handwriting.formula.math_warp import controls
        pen.controls=controls(model,x)
    if 'motion' in model:
        # Two directions learned from the public trajectories. A common
        # adjustment applies to Latin targets, and mathematical signs can
        # additionally respond to the input hand. Personal bitmaps bypass it.
        motion=model['motion']
        basis=np.asarray(motion['coef'])
        labels=motion['labels']
        if basis.shape!=(len(labels),16,2) or not np.isfinite(basis).all():
            raise ValueError('公式轨迹变化参数异常')
        xy=np.clip(np.einsum('k,ckj->cj',np.r_[1.,x],basis),-.55,.55)
        pen.motion={c:(float(a),float(b),motion['noise']) for c,(a,b) in zip(labels,xy)}
    return pen
