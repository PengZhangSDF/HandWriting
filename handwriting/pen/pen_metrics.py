# SPDX-License-Identifier: AGPL-3.0-only
"""Auditable shape comparisons in native 96-pixel space. No learned evaluator."""
import numpy as np
import cv2
from PIL import Image,ImageFont,ImageDraw

def traits(a):
    bw=(a>90).astype(np.uint8)
    y,x=np.nonzero(bw)
    _,_,components,_=cv2.connectedComponentsWithStats(bw)
    w,h,area=components[1:,2:].T
    marks=np.sum((area>=6)&(area<65)&(np.maximum(w,h)<=14))
    # Independent estimate of dominant pen direction, tilting x along y.
    segments=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(a)[0]
    lean=rise=length=0.
    if segments is not None:
        dx,dy=(segments[:,0,2:]-segments[:,0,:2]).T
        lengths=np.hypot(dx,dy)
        ok=(np.abs(dx)<.53*np.abs(dy))&(lengths>=9.)
        if ok.any():
            lean=float(np.average(np.degrees(np.arctan(dx[ok]/dy[ok])),weights=lengths[ok]))
        hor=(np.abs(dy)<.45*np.abs(dx))&(lengths>=6.)
        if hor.any():
            rise=float(np.average(np.degrees(np.arctan(-dy[hor]/dx[hor])),weights=lengths[hor]))
            length=float(lengths[hor].mean())
    return dict(aspect=float((np.ptp(x)+1)/(np.ptp(y)+1)),vertical_tilt=lean,
                horizontal_rise=rise,horizontal_length=length,
                small_marks=float(marks),components=float(len(area)),ink=float(a.sum()/255))


def compare(a,b):
    A=a.astype(np.float32)/255
    B=b.astype(np.float32)/255
    out={}
    for q in [2,4,8,16]:
        u,v=[im.reshape(96//q,q,96//q,q).mean((1,3)) for im in [A,B]]
        out[f'dice{q}']=float((2*(u*v).sum()+.001)/((u*u+v*v).sum()+.001))
    x,y=(a>90).astype('uint8'),(b>90).astype('uint8')
    dx,dy=[cv2.distanceTransform(1-m,cv2.DIST_L2,5) for m in [x,y]]
    out['ink_distance']=float((dx[y!=0].mean()+dy[x!=0].mean())/2)
    # Fraction of mass moved across 3 × 3 regions.
    regions=[im.reshape(3,32,3,32).sum((1,3))/im.sum() for im in (A,B)]
    out['structure']=float(np.abs(regions[0]-regions[1]).sum()/2)
    return out


def summarize(pred,ref):
    rows=[compare(a,b) for a,b in zip(pred,ref)]
    stats={k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
    for a,b in zip(pred,ref):
        assert a.max()>95 and b.max()>95
    left,right=[[traits(a) for a in group] for group in (pred,ref)]
    for k in left[0]:
        x=np.array([r[k] for r in left])
        y=np.array([r[k] for r in right])
        stats[k+'_mae']=float(np.mean(np.abs(x-y)))
        stats[k+'_mean']=float(x.mean())
        stats[k+'_ref']=float(y.mean())
    return stats


def measure(chars,old,new,ref):
    a,b=[summarize(q,ref) for q in [old,new]]
    stats={'labels':''.join(chars),'old':a,'new':b}
    gains=np.array([compare(y,z)['dice8']-compare(x,z)['dice8'] for x,y,z in zip(old,new,ref)])
    stats['dice8_wins']=int((gains>0).sum())
    rng=np.random.default_rng(33)
    stats['dice8_gain_ci']=np.quantile(rng.choice(gains,size=(2500,len(gains))).mean(1),[.025,.975]).tolist()
    return stats


def report(stats):
    for k,v in stats['old'].items():
        if not k.endswith('_ref'):
            print(k,round(v,4),round(stats['new'][k],4),round(stats['new'].get(k.replace('_mean','_ref'),0),4) if k.endswith('_mean') else '')
    print(stats['dice8_wins'],stats['dice8_gain_ci'])


def comparison(chars,old,new,ref,title,path,columns=4):
    grid=Image.new('RGB',(columns*364+34,((len(chars)+columns-1)//columns)*113+103),'#f2f6f5')
    d=ImageDraw.Draw(grid)
    font=ImageFont.truetype('msyhbd.ttc',21)
    d.text((24,14),title,font=ImageFont.truetype('msyhbd.ttc',26),fill='#16454c')
    for j in range(columns):
        for i,s in enumerate(['五页旧版','逐笔新版','本人实写']):
            d.text((127+j*364+96*i,70),s,font=ImageFont.truetype('msyh.ttc',19),anchor='mm',fill='#17635d')
    for i,c in enumerate(chars):
        x=i%columns*364+18
        y=i//columns*113+91
        d.rounded_rectangle((x,y,x+352,y+104),radius=8,fill='white')
        d.text((x+29,y+50),c,font=font,fill='#186e73',anchor='mm')
        for k,group in enumerate([old,new,ref]):
            grid.paste(Image.fromarray(255-group[i]),(x+60+96*k,y+4))
    grid.save(path)
