# SPDX-License-Identifier: AGPL-3.0-only
"""Cross-content references for an anonymous hand. No tuning at inference.

Exact components supply long stroke proportions, spacing and isolated pen
contacts. Other characters with comparable outgoing strokes supply terminal
directions. A photograph contributes only observations made on its pixels.
"""
from functools import lru_cache
import cv2
import numpy as np
import torch
from handwriting.pen import pen_model as pm
from . import geometry as geo
from .universal_analogy import AXES,Q,spans
from .universal_structure import roles


def main_runs(lines):
    p=geo.pack(lines)
    size,i,j=spans(torch.from_numpy(p[None]))
    loc=np.stack([p[i[0],:2],p[j[0],:2]],1)
    return size[0].numpy(),loc


@lru_cache(8192)
def standard(c):
    return main_runs(pm.shape(c))


def aspect(c):
    w,h=np.ptp(pm.shape(c),axis=(0,1))
    return float(w/max(h,1.))


def pixels(e):
    return (e.full_photo if e.full_photo is not None else cv2.resize(e.image,(96,96)))>60


def cloud(e):
    if e.lines is not None:
        return np.vstack([geo.station(s,.45)[0] for s in e.lines])
    y,x=np.nonzero(pixels(e))
    return np.column_stack([x,y]).astype('f')-47.5


def core_width(e):
    # Robust separation of the sides, ignoring projecting corners.
    xy=cloud(e)
    if len(xy)<8:
        return None
    x,y=xy.T
    h=np.ptp(y)
    if h<10:
        return None
    rows=np.rint(y)
    widths=[np.ptp(x[rows==i]) for i in np.unique(rows) if abs(i-(y.min()+y.max())*.5)<.36*h]
    if not widths or np.median(widths)<6:
        return None
    return float(np.median(widths)/h)


def same_slot(c,examples):
    op,names,groups=roles(c)
    if not names:
        return []
    result=[]
    for k in examples:
        o,n,_=roles(k)
        if o==op and len(n)==len(names):
            for i,name in enumerate(names):
                if name==n[i] and name not in '？?':
                    result.append((i,k))
    return result


def box_transfer(c,lines,examples,slots,trace):
    if roles(c)[0]!='⿴':
        return lines
    ratios={}
    for i,k in slots:
        if i!=0:
            continue
        r=core_width(examples[k])
        if r is not None and .25<aspect(k)<2.:
            ratios[k]=r/aspect(k)
    if not ratios:
        return lines
    desired=aspect(c)*np.median(list(ratios.values()))
    w,h=np.ptp(np.vstack(lines),axis=0)
    if min(w,h)<10:
        return lines
    gain=float(np.clip(desired*h/w,.45,1.8))
    trace['frame']=dict(sources=ratios,scale=gain)
    return [np.float32(p*[gain,1]) for p in lines]


def division(c):
    op,names,g=roles(c)
    if op not in ('⿰','⿱') or len(names)!=2 or np.any(np.diff(g)<0):
        return None
    axis=int(op=='⿱')
    p=pm.shape(c)[:,:,axis]
    if not (np.any(g==0) and np.any(g==1)):
        return None
    # A blank band can also occur *inside* one component. Do not split
    # crossing or interlocking groups, or groups separated by less than
    # one nominal stroke width in the standard centreline drawing.
    if p[g==1].min()-p[g==0].max()<2.:
        return None
    return axis,float((p[g==0].max()+p[g==1].min())*.5),int((g==1).sum())


def boundary(e,axis,mid):
    # An unoccupied band is reliable in both modalities. Count the full
    # band once and require substantial ink on both sides.
    v=cloud(e)[:,axis]
    if len(v)<10:
        return None
    v=np.sort(v)
    k=np.arange(1,len(v))
    sep=np.diff(v)
    pos=(v[1:]+v[:-1])*.5
    ok=(k>=.12*len(v))&(k<=.88*len(v))&(abs(pos-mid)<16)
    if not ok.any():
        return None
    j=np.where(ok,sep-.18*abs(pos-mid),-1e4).argmax()
    if sep[j]<2:
        return None
    return float(pos[j]),float(sep[j])


def part_transfer(c,lines,examples,slots,trace):
    info=division(c)
    if not info:
        return lines
    axis,mid,count=info
    if len(lines)<2:
        return lines
    gaps={}
    sources=[]
    for idx,k in slots:
        ref=division(k)
        if idx!=1 or not ref or ref[2]!=count:
            continue
        e=examples[k]
        sep=boundary(e,axis,ref[1])
        if sep is None:
            continue
        split,gap=sep
        gaps[k]=gap
        if e.lines is None:
            continue
        right=[p for p in e.lines if p[:,axis].min()>split]
        if not right or len(right)>=len(e.lines) or len(right)>count+1:
            continue
        if any(a is not b for a,b in zip(e.lines[-len(right):],right)):
            continue
        # Prefer similar layouts and a typical spacing over an outlier.
        sources.append((k,right))
    if not gaps:
        return lines
    gap=float(np.median(list(gaps.values())))
    # Infer the boundary in writing order. Penalize contact cuts and a
    # partition that would give part of the first component to the second.
    opts=[]
    for i in range(1,len(lines)):
        a=np.vstack(lines[:i])[:,axis]
        b=np.vstack(lines[i:])[:,axis]
        if b.mean()<=mid or a.mean()>=mid or b.min()<mid-15:
            continue
        err=abs((a.max()+b.min())*.5-mid)+abs(len(lines)-i-count)*3+max(0,a.max()-b.min())
        opts.append((err,i))
    if not opts:
        return lines
    err,cut=min(opts)
    if err>22:
        return lines
    a,b=lines[:cut],lines[cut:]
    rec=dict(gaps=gaps,axis=axis)
    if sources:
        k,v=min(sources,key=lambda pair:abs(division(pair[0])[1]-mid)+abs(gaps[pair[0]]-gap))
        # When the first mark is already part of a preceding chain,
        # transplant only the free suffix. Never duplicate a joined mark.
        if len(b)<count and len(v)==count:
            v=v[-len(b):]
        b=[p.copy() for p in v]
        rec.update(source=k,contacts=len(v))
    delta=np.zeros(2,'f')
    delta[axis]=np.vstack(a)[:,axis].max()+gap-np.vstack(b)[:,axis].min()
    b=[s+delta for s in b]
    trace['partition']=rec
    return geo.center(a+b)


def photo_run(e,direction,start,end):
    image=pixels(e).astype('uint8')
    axis=AXES[direction]
    normal=np.array([-axis[1],axis[0]])
    best=None
    candidates=cv2.HoughLinesP(image,1,np.pi/180,14,minLineLength=20,maxLineGap=2)
    if candidates is None:
        return None
    for segment in candidates.reshape(-1,2,2).astype('f')-47.5:
        p,q=segment
        if (q-p)@axis<0:
            p,q=q,p
        chord=geo.unit(q-p)
        if chord@axis<.90:
            continue
        error=abs((p+q-start-end)@normal)*.5
        if error>15:
            continue
        score=(q-p)@axis-error
        if best is None or score>best[0]:
            best=(score,p,q)
    if best is None:
        return None
    return best[1:]


def strong_matches(c,examples):
    # Use complete contained components in either direction, requiring
    # multiple strokes. Atomic coincidences supply no pen-run scale.
    names=roles(c)[1]
    for k,e in examples.items():
        if min(len(pm.shape(k)),len(pm.shape(c)))<3:
            continue
        if k in names:
            yield e,pm.shape(c)[roles(c)[2]==names.index(k)],pm.shape(k)
        elif c in roles(k)[1]:
            yield e,pm.shape(c),pm.shape(k)[roles(k)[2]==roles(k)[1].index(c)]


def same_run(query,reference,d):
    if len(query)!=len(reference) or not len(query):
        return False
    axis=AXES[d]
    a=(query[:,-1]-query[:,0])@axis
    b=(reference[:,-1]-reference[:,0])@axis
    # A component label can cover historical variants with different
    # order and stroke types. Check the canonical sequence as well.
    if a.argmax()!=b.argmax() or b.max()<20:
        return False
    u=geo.unit(query[:,-1]-query[:,0])
    v=geo.unit(reference[:,-1]-reference[:,0])
    return bool(np.all((u*v).sum(1)>np.cos(np.pi/6)))


def find_run(lines,axis,start,end):
    # Match by both position normal to the run and displacement along it.
    normal=np.array([-axis[1],axis[0]])
    goal=(start+end)*.5
    matches=[]
    for n,line in enumerate(lines):
        if len(line)<2:
            continue
        d=np.diff(line,axis=0)
        gain=3*(d@axis)-2*geo.length(d)
        arc=np.r_[0,np.cumsum(gain)]
        idx=np.maximum.accumulate(np.where(arc<=np.minimum.accumulate(arc),np.arange(len(arc)),0))
        score=arc-arc[idx]
        for j in np.where((score>=10)&(np.r_[gain,0]<=0))[0]:
            i=idx[j]
            diff=(line[i]+line[j])*.5-goal
            err=abs(diff@normal)
            if err>17:
                continue
            matches.append((score[j]-err-.35*abs(diff@axis),n,i,j))
    return max(matches)[1:] if matches else None


def stretch(lines,n,i,j,axis,desired):
    line=lines[n]
    delta=(line[j]-line[i])@axis
    if delta<8:
        return lines
    # Extend the two ends, leaving points on other contacts untouched.
    gain=float(np.clip(desired/delta,1.,2.5))
    unit=geo.unit(line[j]-line[i])
    length=geo.length(line[j]-line[i])
    offset=((line-line[i])@unit/length).clip(0,1)-.5
    dist=np.r_[0,np.cumsum(geo.length(np.diff(line,axis=0)))]
    falloff=(1.-np.maximum.reduce([dist[i]-dist,dist-dist[j],np.zeros_like(dist)])/length).clip(0,1)
    updated=line+(falloff*offset)[:,None]*(gain-1.)*length*unit
    return [np.float32(updated) if k==n else s for k,s in enumerate(lines)]


def dominant_transfer(c,lines,examples,curves,trace):
    canonical,where=standard(c)
    for d,axis in enumerate(AXES):
        span=canonical[d]
        if span<40:
            continue
        pos=where[d]
        proposed={}
        for e,query,ref in strong_matches(c,examples):
            k=e.label
            if not same_run(query,ref,d):
                continue
            lengths,ends=standard(k)
            if lengths[d]<26 or k not in curves:
                continue
            # The longest pen run of the reference must be in the
            # matched group, not in a surrounding enclosure.
            if (ref@axis).max()-(ref@axis).min()<.95*lengths[d]:
                continue
            if e.lines is not None:
                pair=main_runs(e.lines)[1][d]
            else:
                pair=photo_run(e,d,*ends[d])
                if pair is None:
                    continue
            a,b=pair
            dim=int(d==1)
            observed=abs(float(b[dim]-a[dim]))
            low,high=curves[k][d,[0,-1]]
            if not low<=observed<=high+3 or observed<.7*lengths[d]:
                continue
            proposed[k]=float(observed*span/lengths[d])
        if not proposed:
            continue
        target=np.median(list(proposed.values()))
        found=find_run(lines,axis,*pos)
        if found is None:
            continue
        n,i,j=found
        projection=(pos[1]-pos[0])@axis/span
        lines=stretch(lines,n,i,j,axis,float(target*projection))
        trace.setdefault('dominant',[]).append(dict(direction=d,sources=proposed))
    return lines


def skeleton(e):
    """Two-pass Zhang-Suen thinning, preserving endpoints and junctions."""
    ink=np.pad(pixels(e).astype('uint8'),1)
    while True:
        changed=False
        for step in (0,1):
            p=[ink[:-2,1:-1],ink[:-2,2:],ink[1:-1,2:],ink[2:,2:],
               ink[2:,1:-1],ink[2:,:-2],ink[1:-1,:-2],ink[:-2,:-2]]
            neighbors=sum(p)
            groups=sum((1-a)*b for a,b in zip(p,p[1:]+p[:1]))
            if step:
                cut=(p[0]*p[2]*p[6]==0)&(p[0]*p[4]*p[6]==0)
            else:
                cut=(p[0]*p[2]*p[4]==0)&(p[2]*p[4]*p[6]==0)
            remove=cut&(neighbors>=2)&(neighbors<=6)&(groups==1)&(ink[1:-1,1:-1]>0)
            if remove.any():
                changed=True
                ink[1:-1,1:-1][remove]=0
        if not changed:
            return ink[1:-1,1:-1]


def photo_tails(e):
    ink=skeleton(e)
    count=cv2.filter2D(ink,cv2.CV_16S,np.ones((3,3),'f'),borderType=cv2.BORDER_CONSTANT)
    y,x=np.nonzero((ink==1)&(count==2))
    for a,b in zip(x,y):
        path=[(a,b)]
        while len(path)<20:
            u,v=path[-1]
            options=[(i,j) for i in range(u-1,u+2) for j in range(v-1,v+2)
                     if 0<=i<ink.shape[1] and 0<=j<ink.shape[0] and ink[j,i] and (i,j) not in path]
            if not options:
                break
            if len(options)==1:
                path.append(options[0])
            else:
                # Follow the tangent at a junction; terminate at a sharp
                # ambiguity instead of fabricating a connection.
                direction=geo.unit(np.subtract(path[-1],path[-4:][0]))
                scores=geo.unit(np.asarray(options)-path[-1])@direction
                if scores.max()<.5:
                    break
                path.append(options[int(scores.argmax())])
        if len(path)>10:
            yield np.asarray(path[::-1],dtype='f')-47.5


def tail_measure(e,axis,expected):
    if e.lines is None:
        choices=[]
        for p in photo_tails(e):
            error=geo.length(p[-1]-expected[1])
            tangent=geo.unit(p[-5]-p[0])
            if error>20 or tangent@axis<.75:
                continue
            departure=float(geo.length(p[-1]-p[-5]-4*tangent))
            choices.append((float(error),departure))
        return min(choices)[1] if choices else None
    p=geo.station(e.lines[-1],1.)[0]
    if len(p)<16 or geo.length(p[-1]-expected[1])>22:
        return None
    u=geo.unit(p[-7]-p[-16])
    if u@axis<.72:
        return None
    return float(np.max(geo.length((p[-7:]-p[-7])-np.arange(7)[:,None]*u)))


def exit_transfer(c,lines,examples,trace):
    canonical=pm.shape(c)[-1]
    v=canonical[-1]-canonical[0]
    length=geo.length(v)
    if length<30 or geo.length(np.diff(canonical,axis=0)).sum()>1.12*length:
        return lines
    axis=geo.unit(v)
    p=lines[-1]
    if len(p)<3 or geo.length(p[-1]-canonical[-1])>21:
        return lines
    # Only consider a short feature after an established directed run.
    dist=np.r_[0,np.cumsum(geo.length(np.diff(p,axis=0)))]
    i=np.flatnonzero(dist>=dist[-1]-.25*length)[0]
    major=int(np.argmax(np.abs(axis)))
    j=i+int((p[i:,major]*np.sign(axis[major])).argmax())
    if j>=len(p)-1 or j<1 or dist[j]<16:
        return lines
    a=np.searchsorted(dist,dist[j]-15)
    if a==j or geo.unit(p[j]-p[a])@axis<.7:
        return lines
    others=[]
    for k,e in examples.items():
        s=pm.shape(k)[-1]
        direction=s[-1]-s[0]
        size=geo.length(direction)
        if size<25 or geo.unit(direction)@axis<.93 or geo.length(np.diff(s,axis=0)).sum()>1.12*size:
            continue
        err=geo.length(s[-1]-canonical[-1])+geo.length(direction-v)
        others.append((float(err),k))
    evidence={}
    for _,k in sorted(others)[:20]:
        s=pm.shape(k)[-1]
        bend=tail_measure(examples[k],axis,s[[0,-1]])
        if bend is not None:
            evidence[k]=bend
    if len(evidence)<3:
        return lines
    trace['exit']=dict(evidence=evidence)
    if np.median(list(evidence.values()))>3:
        return lines
    trace['exit']['removed_arc']=float(dist[-1]-dist[j])
    return [*lines[:-1],p[:j+1]]


class AnalogyReader:
    def __init__(self,chars,bundle):
        if not np.array_equal(bundle['axes'].numpy(),AXES) or not np.array_equal(bundle['quantiles'].numpy(),Q):
            raise ValueError('Mismatched pen-run model')
        self.curves=dict(zip(chars,bundle['curves'].numpy(),strict=True))

    @staticmethod
    def reference(examples):
        return {e.label:e for e in examples if e.label in pm.medians()}

    def transfer(self,c,lines,examples,details):
        if c in examples:
            raise ValueError('Reference overlaps query')
        trace={}
        slots=same_slot(c,examples)
        out=geo.center(lines,72.)
        out=exit_transfer(c,out,examples,trace)
        out=dominant_transfer(c,out,examples,self.curves,trace)
        out=part_transfer(c,out,examples,slots,trace)
        out=box_transfer(c,out,examples,slots,trace)
        if not np.isfinite(np.vstack(out)).all():
            raise ValueError('Invalid component transform')
        out=geo.center(out,float(np.ptp(np.vstack(lines),axis=0).max()))
        details.update(analogy=trace,output_span=np.ptp(np.vstack(out),axis=0).tolist(),
                       retained_contacts=len(out))
        return out
