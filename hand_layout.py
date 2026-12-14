# SPDX-License-Identifier: AGPL-3.0-only
"""Compact handwritten lines. Coordinates are expressed in pen ems of 96 pixels."""
import math,random
from PIL import Image,ImageOps
import cv2
import numpy as np
import neural as n

SUB='₀₁₂₃₄₅₆₇₈₉'
SUP='⁰¹²³⁴⁵⁶⁷⁸⁹ᵐ'
MAP=str.maketrans(SUB+SUP+'，。；：、（）','0123456789'+'0123456789m'+',.;:,()')

def row(text,masks,rng,spacing=1.,jitter=1.):
    # Return one tight row and its position with respect to the writing baseline.
    pen=0
    phase=rng.uniform(-3,3)
    slant=rng.uniform(-.08,.035)
    size=rng.uniform(.96,1.04)
    sway=0
    cells=[]
    for i,c in enumerate(text):
        if c.isspace():
            pen+=rng.uniform(27,33)*spacing
            continue
        a=next(masks)
        cn=n.han(c)
        k=1.21 if cn else 1.53
        if c in SUB+SUP:
            k=1.01
        if c=='、':
            k=1.19
        k*=size*rng.uniform(.932,1.055)
        sy=48 if cn else 76
        # Small correlated shifts along a word, with less movement within a pair.
        sway=.62*sway+rng.uniform(-2.9,2.9)
        dy=sway+2.7*math.sin(i*.45+phase)+rng.uniform(-1.6,1.6)
        offset=dy*jitter+(-43 if cn else -55 if c in SUP else 14 if c in SUB else 0)
        t=rng.uniform(-.069,.069)*jitter
        m=np.array([[k*rng.uniform(.9,1.025),k*(slant-t+rng.uniform(-.048,.048))],[t*k,k]])
        trans=np.float32([102,136+offset])-m@np.array([48,sy])
        b=cv2.warpAffine(a,np.float32(np.column_stack([m,trans])),(206,202),flags=cv2.INTER_CUBIC)
        x,y,w,h=cv2.boundingRect(np.uint8(b>34))
        if not w:
            raise ValueError('缺字 '+c)
        b=b[y:y+h,x:x+w]
        if cn:
            b=cv2.addWeighted(b,.55,cv2.dilate(b,np.ones((3,3),np.uint8)),.45,0)
        elif c not in '.,;:':
            b=cv2.addWeighted(b,.36,cv2.erode(b,np.ones((3,3),np.uint8)),.64,0)
        cells.append((round(pen),y,np.uint8(b*rng.uniform(.89,1))))
        gap=rng.uniform(5,10) if cn else rng.uniform(6,10.5)
        if c in ',.，。：；、;':
            gap+=5
        pen+=w+gap*spacing
    if not cells:
        return None,0
    out=np.zeros((202,max(x+a.shape[1] for x,y,a in cells)),np.uint8)
    for x,y,a in cells:
        out[y:y+a.shape[0],x:x+a.shape[1]]=a
    x,y,w,h=cv2.boundingRect(out)
    return out[y:y+h],y-136

def compose(lines,masks,rng,spacing=1.,leading=1.,jitter=1.):
    rows=[]
    for i,line in enumerate(lines):
        a,dy=row(line,masks,rng,spacing,jitter)
        if a is None:
            continue
        h,w=a.shape
        drift=rng.uniform(-.021,.021)*min(w,900)*jitter
        pad=round(abs(drift))+2
        a=cv2.warpAffine(a,np.float32([[1,0,0],[drift/w,1,pad]]),(w,h+pad*2))
        rows.append((a,round(i*123*leading+dy-pad+rng.uniform(-3,3)*jitter)))
    top=min(y for a,y in rows)
    out=np.zeros((max(y+a.shape[0] for a,y in rows)-top,max(a.shape[1] for a,y in rows)),np.uint8)
    for a,y in rows:
        r=out[y-top:y-top+a.shape[0],:a.shape[1]]
        np.maximum(r,a,out=r)
    im=Image.fromarray(out)
    return ImageOps.expand(im.crop(im.getbbox()),18)
