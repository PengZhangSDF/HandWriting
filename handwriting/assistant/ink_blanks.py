# SPDX-License-Identifier: AGPL-3.0-only
"""Detect printed answer lines and seat model-generated handwriting on local baselines."""
import math
import random

import cv2
import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont


def edges(gray):
    # Join the gently curved segments on the same edge before pairing the
    # upper and lower sides of an actual printed rule.
    ls=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    if ls is None:
        return []
    segments=[]
    for x,y,r,b in ls[:,0,:].tolist():
        if abs(r-x)<15 or abs(b-y)>.40*abs(r-x):
            continue
        direction=1 if r>x else -1
        if direction<0:
            x,y,r,b=r,b,x,y
        segments.append([x,y,r,b,direction])
    chains=[]
    for x,y,r,b,d in sorted(segments):
        for chain in chains:
            u,v,s,t,k=chain
            if d==k and abs(s-x)<5 and abs((t+(x-s)*(t-v)/(s-u))-y)<1.9 and abs((b-y)/(r-x)-(t-v)/(s-u))<.13:
                chain[2:4]=[r,b]
                break
        else:
            chains.append([x,y,r,b,d])
    pairs=[]
    for x,y,r,b,d in chains:
        if d<0 or not 39<=r-x<=460:
            continue
        for u,v,s,t,k in chains:
            if k>0 or abs(u-x)>9 or abs(s-r)>9:
                continue
            dy=v-y-(u-x)*(b-y)/(r-x)
            db=t-b-(s-r)*(b-y)/(r-x)
            if 1.3<dy<6 and 1.3<db<6 and abs(dy-db)<2:
                pairs.append(((x+u)/2,(y+v)/2,(r+s)/2,(b+t)/2))
                break
    return pairs


def detect(im):
    scale=1000/im.width
    gray=cv2.resize(np.asarray(im.convert('L')),(1000,round(im.height*scale)),interpolation=cv2.INTER_AREA)
    curves=[]
    for x,y,r,b in edges(gray):
        if min(y,b)<8 or max(y,b)>gray.shape[0]-9 or x<4 or r>996:
            continue
        xx=np.arange(round(x)+1,round(r)-1)
        yy=np.rint(y+(xx-x)*(b-y)/(r-x)).astype(int)
        # Track the ink peak and reject page edges where darkness continues below.
        stripe=gray[yy[None,:]+np.arange(-5,6)[:,None],xx].astype(float)
        ink=stripe[2:9].min(axis=0)
        contrast=np.minimum(stripe[0],stripe[-1])-ink
        valid=contrast>12
        if np.mean(valid)<.74:
            continue
        pos=np.argmin(stripe[2:9],axis=0)-3+yy
        a,m,c=np.polyfit(xx[valid]-x,pos[valid],2)
        if abs(a)*(r-x)**2>34:
            a,m,c=0,(b-y)/(r-x),y
        curves.append([float(x),float(r),float(a),float(m),float(c)])
    # These ids refer to markers, not to question numbers.
    curves.sort(key=lambda q:q[4]+(q[1]-q[0])*q[3]/2)
    return curves


def baseline(curve,x):
    left,right,a,m,c=curve
    dx=x-left
    return a*dx**2+m*dx+c


def annotate(im,curves):
    img=im.convert('RGB').resize((1200,round(1200*im.height/im.width)))
    draw=ImageDraw.Draw(img)
    font=ImageFont.truetype('consolab.ttf',16)
    for i,curve in enumerate(curves,1):
        x,r=curve[:2]
        center=(x+r)/2
        u,v=round(center*1.2),round(baseline(curve,center)*1.2)
        draw.line([(xx*1.2,baseline(curve,xx)*1.2) for xx in range(round(x),round(r))],fill='#008272',width=2)
        draw.rounded_rectangle((u-17,v-21,u+17,v-2),radius=4,fill='#035b52')
        draw.text((u,v-11),'L'+str(i),font=font,fill='white',anchor='mm')
    return img


def fill(im,curves,answers,style,seed):
    from handwriting.assistant.ink_tools import handwriting,number
    if not answers or len(answers)>100:
        raise ValueError('请提供 1 至 100 个横线答案')
    if sum(len(str(entry['text'])) for entry in answers)>1600:
        raise ValueError('答案太长')
    rng=random.Random(seed)
    scale=im.width/1000
    # Render each answer above its own arc with a small independent tilt.
    image=np.array(im.convert('RGB'))
    used=set()
    metrics=[]
    for entry in answers:
        idx=int(str(entry['line']).lstrip('Ll'))
        if idx in used or not 1<=idx<=len(curves):
            raise ValueError('横线编号重复或未检测到该编号')
        used.add(idx)
        curve=curves[idx-1]
        x,r=curve[:2]
        txt=str(entry['text']).strip()
        if not txt or len(txt)>60 or '\n' in txt:
            raise ValueError('横线内容应为非空短答案')
        opt={**style,**entry}
        jitter=number(opt,'jitter',.65,0,1.5)
        typeset=False
        if '$' in txt:
            from handwriting.formula.ink_math import INLINE
            typeset=bool(INLINE.search(txt))
        formula=typeset or any(ch in txt for ch in '()+/=×²³')
        spacing=number(opt,'spacing',.78,.25,2)
        if formula:
            spacing=max(1.12,spacing)
        ink=np.array(handwriting(txt,rng.getrandbits(50),spacing,1,jitter))
        bx,by,bw,bh=cv2.boundingRect(np.uint8(ink>24))
        ink=ink[max(0,by-2):by+bh+2,max(0,bx-2):bx+bw+2]
        # Estimate letter height independently of capitals, dots and ascenders.
        target=number(opt,'height',17,6,65)*rng.uniform(1-.045*jitter,1+.045*jitter)
        if all(c.islower() for c in txt) and not set(txt)&set('bdhfijklpqgy'):
            target*=.81
        factor=target/ink.shape[0]
        width=min((r-x)*.89,ink.shape[1]*factor)
        # Already typeset formulas have a learned aspect ratio. Shrink
        # uniformly on a short rule instead of stretching just one axis.
        if formula and not typeset:
            width=min((r-x)*.91,width*1.12)
        height=min(target,width/ink.shape[1]*ink.shape[0]*(1 if typeset else 1.3))
        if height<5:
            raise ValueError('横线太短，请精简答案 '+txt[:15])
        mid=(x+r)/2+number(opt,'offset',0,-.35,.35)*(r-x)
        mid+=rng.uniform(-1.9,1.9)*jitter
        mid=max(x+width/2+1,min(r-width/2-1,mid))
        gap=number(opt,'gap',1.7,.35,10)+rng.uniform(-.42,.42)*jitter
        angle=number(opt,'angle',0,-8,8)+rng.uniform(-1.2,1.2)*jitter
        tilt=-math.tan(math.radians(angle))
        left=mid-width/2
        # Supersample only a local patch. The original pixels outside stay untouched.
        top=min(baseline(curve,left),baseline(curve,left+width))-height-gap-8
        bottom=max(baseline(curve,left),baseline(curve,left+width))-gap+8
        l=max(0,math.floor((left-6)*scale))
        u=max(0,math.floor(top*scale))
        rr=min(im.width,math.ceil((left+width+6)*scale))
        bb=min(im.height,math.ceil(bottom*scale))
        ss=max(1,min(5,math.ceil(4/scale)))
        yy,xx=np.mgrid[u*ss:bb*ss,l*ss:rr*ss].astype('float32')
        xx=(xx+.5)/(scale*ss)
        yy=(yy+.5)/(scale*ss)
        pitch=curve[3]+2*curve[2]*(mid-x)
        dy=yy-baseline(curve,xx)+gap-tilt*(xx-mid)
        dx=(xx-left)+dy*pitch*.52
        mask=cv2.remap(ink,(dx*ink.shape[1]/width-.5).astype('float32'),
                       ((dy/height+1)*ink.shape[0]-.5).astype('float32'),cv2.INTER_CUBIC)
        # A faint contact shadow and pressure variation multiply the actual paper.
        thickness=number(opt,'weight',.35,0,1)
        if thickness:
            delta=max(1,round(.22*ss*scale))
            mask=cv2.addWeighted(mask,1-thickness,cv2.dilate(mask,np.ones((2*delta+1,2*delta+1),'uint8')),thickness,0)
        mask=cv2.resize(mask,(rr-l,bb-u),interpolation=cv2.INTER_AREA).astype('float32')/255
        shade=number(opt,'shadow',.10,0,.35)
        spread=cv2.GaussianBlur(mask,(0,0),max(.6,scale*.66))
        pressure=np.random.default_rng(seed+idx).normal(1,.03,mask.shape)
        alpha=np.clip(mask*pressure*rng.uniform(1.02,1.12)+spread*shade,0,1)
        pigment=np.array(ImageColor.getrgb(opt.get('color','#172539'))[:3])/255
        area=image[u:bb,l:rr]
        area[:]=np.rint(area*(1-alpha[:,:,None]*(1-pigment))).astype('uint8')
        metrics.append(dict(line=idx,text=txt,height=round(height*scale,1),angle=round(-math.degrees(math.atan(pitch+tilt)),1)))
    return Image.fromarray(image),metrics
