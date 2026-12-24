# SPDX-License-Identifier: AGPL-3.0-only
"""Suppress ruled lines and separate adjacent strokes."""
import numpy as np
import cv2

def _derule(ink, center, spacing,raw=None):
    """Suppress only the continuous printed core. Preserve strokes crossing the rule."""
    pad = max(2, round(.07*spacing))
    a, b = max(0, center-pad), min(len(ink), center+pad+1)
    if b-a < 2:
        return
    band = ink[a:b]
    # Profile the ridge locally. The final few centimetres of a curled page
    # can depart from a quadratic fit by more than the actual stroke width.
    radius = max(3, round(.18*spacing))
    blur = cv2.blur(np.float32(band>58), (radius,1))
    coverage = cv2.blur(blur.max(axis=0)[None], (radius*3,1))[0]
    if (coverage>.66).mean()<.28:
        return
    core = (blur>.52) & (coverage>.56)
    # A long finishing stroke can run just above the printed line. Where
    # there is a continuous ridge, only erase the rows supporting that
    # ridge. Fall back to the shorter window on a sharply curling margin.
    continuous=cv2.blur(blur,(max(9,round(1.25*spacing)),1))
    peak=continuous.max(axis=0)
    ridge = core & ((peak<.65)|(continuous>.43*peak))
    # At a bend the long window sees mostly the straight section. Recover the
    # remaining edge of this ridge, stopping at the first strip of clear paper.
    # A uniform dilation here would also erase a parallel finishing stroke.
    kernel=np.ones((3,1),np.uint8)
    for _ in range(max(1,round(.025*spacing))):
        ridge |= core & (cv2.dilate(np.uint8(ridge),kernel)>0)
    # A steep, short bend may fall outside the long-window estimate entirely.
    # Follow only the connected ridge near that interruption. Do not extend
    # the weaker threshold over the writing in the rest of the row.
    missing=core.any(0)&~ridge.any(0)
    if missing.any():
        near=cv2.dilate(np.uint8(missing[None]),np.ones((1,radius),np.uint8))[0]>0
        count,labels=cv2.connectedComponents(np.uint8((blur>.4)&(coverage>.56)))
        linked=np.zeros(count,dtype=bool)
        linked[labels[ridge]]=True
        linked[0]=False
        ridge |= near & linked[labels] & (blur>.43)
    core = cv2.dilate(np.uint8(ridge),np.ones((3,3),np.uint8))>0
    y = np.arange(len(band))[:,None]
    # Continuous handwriting above and below the ridge still crosses it.
    upper = np.maximum.accumulate(np.where(~core & (band>82), y, -100),axis=0)
    lower = np.minimum.accumulate(np.where(~core & (band>82), y, 10000)[::-1],axis=0)[::-1]
    erase=core & (lower-upper > max(5, .082*spacing))
    if raw is not None and erase.any():
        # Contrast normalization can saturate both pen and rule. A finishing
        # stroke can lie *on* the ruling and have no continuation below it.
        # Estimate the printed tone in neighboring columns of the original,
        # and retain only much darker ink connected to a stroke off the rule.
        gray=raw[a:b]
        samples=core.any(0).astype('float32')
        level=np.where(core,gray,255).min(0)*samples
        window=(max(9,round(1.6*spacing)|1),1)
        weight=cv2.blur(samples[None],window)
        tone=cv2.blur(level[None],window)/np.maximum(weight,.01)
        pen=erase & (weight>.72) & (band>78) & (gray<tone-np.maximum(27.,.24*tone))
        if pen.any():
            seed=(band>82)&~core
            if a:
                seed[0]|=pen[0] & (ink[a-1]>82)
            if b<len(ink):
                seed[-1]|=pen[-1] & (ink[b]>82)
            count,labels=cv2.connectedComponents(np.uint8(seed|pen))
            attached=np.zeros(count,dtype=bool)
            attached[labels[seed]]=True
            erase &= ~(pen & attached[labels])
    band[erase] = 0

# note_align.py
def _seam(ink, x, radius):
    """Route a cut between interlocking stroke tips without moving its endpoints too far."""
    # A boundary at x passes between columns x-1 and x. Crossing a pair of
    # dark pixels is expensive. Touching just one is allowed in a narrow gap.
    stripe=ink[:,x-radius-1:x+radius+1].astype('float32')/255
    darkness=np.minimum(stripe[:,:-1],stripe[:,1:])
    center=float(darkness[:,radius].sum())
    if center<.5:
        return
    distance=(np.arange(-radius,radius+1,dtype='float32')/radius)**2
    cost=darkness+.024*distance
    previous=cost[0].copy()
    offsets=np.zeros_like(cost,dtype=np.int8)
    for y in range(1,len(cost)):
        same=previous
        less=np.r_[np.float32(1e5),previous[:-1]]+.031
        more=np.r_[previous[1:],np.float32(1e5)]+.031
        offsets[y]=np.where(less<np.minimum(same,more),-1,np.where(more<same,1,0))
        previous=cost[y]+np.minimum(same,np.minimum(less,more))
    path=np.empty(len(cost),int)
    path[-1]=previous.argmin()
    for y in range(len(path)-1,0,-1):
        path[y-1]=path[y]+offsets[y,path[y]]
    residual=float(darkness[np.arange(len(cost)),path].sum())
    if residual<.62*center:
        return path+x-radius,residual

def enhanced(row,mask,pitch):
    # Work only on a detected long ridge. Keep existing crops bit-identical
    # on unruled rows, including short dashes and the character 一.
    h,w=row.shape
    if h<14 or w<2.25*pitch:return mask
    k=min(111,max(9,int(pitch)//3))|1
    bg=cv2.morphologyEx(row,cv2.MORPH_CLOSE,np.ones((k,k),'u1'))
    diff=cv2.subtract(cv2.blur(bg,(k,k)),row)
    mass=(diff>19).mean(1)
    peaks=np.flatnonzero(mass>.60)
    if not len(peaks):return mask
    peak=float(np.percentile(diff,99.7))
    if peak<14:return mask
    base=max(7.,peak*.13)
    ink=np.clip((diff.astype('f')-base)*(255./max(16.,peak-base)),0,255).astype('u1')
    for group in np.split(peaks,np.where(np.diff(peaks)>1)[0]+1):
        if len(group)>max(6,.13*h):continue
        mid=int(group[mass[group].argmax()])
        _derule(ink,mid,pitch,row)
    # Do not reintroduce an unremoved horizontal line as ink.
    if (ink>68).mean(1).max()>.62:return mask
    return ink


def partition(mask,limits,pitch):
    h,w=mask.shape
    seams={}
    for j in range(1,len(limits)-1):
        x=limits[j]
        radius=int(min(36,.22*pitch,.38*(x-limits[j-1]),.38*(limits[j+1]-x),x-1,w-x-1))
        if radius<2:continue
        change=_seam(mask,x,radius)
        if change is not None:seams[j]=change[0]
    pieces=[]
    for i,(l,r) in enumerate(zip(limits,limits[1:])):
        if i not in seams and i+1 not in seams:
            pieces.append((l,mask[:,l:r],False));continue
        left=seams.get(i,np.full(h,l))
        right=seams.get(i+1,np.full(h,r))
        lo,hi=int(left.min()),int(right.max())
        x=np.arange(lo,hi)
        piece=mask[:,lo:hi].copy()
        piece[(x<left[:,None])|(x>=right[:,None])]=0
        pieces.append((lo,piece,True))
    return pieces
