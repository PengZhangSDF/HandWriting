# SPDX-License-Identifier: AGPL-3.0-only
"""Transfer component slant and diagonal reach in local coordinates."""
import numpy as np
from handwriting.pen import pen_model as pm
from . import geometry as geo,parts
from .universal_analogy_reader import cloud,skeleton,same_slot
from .universal_photo_parts import box,roles,interlock,find_sweep,curved_sweep
from .universal_component_paths import edges


def sides(xy):
    """Robust right/left outer envelope slopes from horizontal scan lines."""
    x,y=xy.T
    h=np.ptp(y)
    if h<30:return
    rows=[]
    for j in np.linspace(y.min()+.16*h,y.max()-.16*h,18):
        a=x[abs(y-j)<1.65]
        if len(a)>=2:rows.append((j,a.min(),a.max()))
    if len(rows)<8:return
    v=np.array(rows)
    dy=v[:,None,0]-v[None,:,0]
    pair=dy>.25*h
    if not pair.any():return
    return np.median((v[:,None,1:]-v[None,:,1:])[pair]/dy[pair,None],axis=0)


def frame(c,lines,refs,record):
    if roles(c)[0]!='⿴':return lines
    anchors={k:s for i,k in same_slot(c,refs) if i==0 and (s:=sides(cloud(refs[k]))) is not None}
    if len(anchors)<2:return lines
    actual=sides(np.vstack([geo.station(p,.5)[0] for p in lines]))
    if actual is None:return lines
    goal=np.median(list(anchors.values()),axis=0)
    width=np.ptp(np.vstack(lines)[:,0])
    if width<8:return lines
    delta=np.clip(goal-actual,-.24,.24)
    out=[]
    for p in lines:
        weight=(p[:,0]/width+.5).clip(0,1)
        q=p.copy()
        q[:,0]+=p[:,1]*((1-weight)*delta[0]+weight*delta[1])
        out.append(q)
    record['frame_slant']=dict(sources=list(anchors),observed=goal.tolist(),before=actual.tolist())
    if len(out)>=3:
        top=[]
        for k in anchors:
            # A top edge must be visible in the same trail as the corner.
            for s in strokes_in_photo(refs[k]):
                if np.ptp(s[:,1])<36 or np.ptp(s[:,0])<20:continue
                if s[0,0]>s[-1,0]:s=s[::-1]
                if s[0,1]>-18 or s[0,0]>-5:continue
                a=s[(s[:,1]<-19)&(s[:,0]>0)]
                if not len(a):continue
                corner=a[np.argmin(a[:,1])]
                top.append(float((corner[1]-s[0,1])/(corner[0]-s[0,0])))
                break
        left,right=out[0],out[1]
        if (len(top)>=2 and left[:,0].max()<-4 and np.ptp(left[:,1])>30 and
                right[0,0]<0 and right[0,1]<-15 and right[:,0].max()>6):
            bottom=int(right[:,1].argmax())
            side=right[:bottom+1]
            if len(side)<4 or side[-1,1]<14:return geo.center(out,74.)
            # Fit the long outer runs independently. The turn into the
            # return stroke and all internal strokes keep their own path.
            run=side[(side[:,1]>-15)&(side[:,1]<16)]
            if not len(run):return geo.center(out,74.)
            offset=np.median(run[:,0]-goal[1]*run[:,1])
            corner_y=float(side[:,1].min())
            corner_x=offset+goal[1]*corner_y
            j=int(np.argmin(geo.length(side-[corner_x,corner_y])))
            if not 0<j<bottom or side[j,1]>-15:return geo.center(out,74.)
            l0=np.median(left[:,0]-goal[0]*left[:,1])
            if offset-l0<10:return geo.center(out,74.)
            left[:,0]=l0+goal[0]*left[:,1]
            xy=np.array([corner_x,corner_y])
            # Keep the contact continuous around the bend.
            start_x=l0+goal[0]*corner_y
            start_y=corner_y+np.median(top)*(start_x-corner_x)
            u=right[:j+1]
            t=np.r_[0.,geo.length(np.diff(u,axis=0)).cumsum()]
            right[:j+1]=np.array([start_x,start_y])+((t/t[-1])[:,None])*(xy-[start_x,start_y])
            v=right[j:bottom+1]
            target=offset+goal[1]*v[:,1]
            right[bottom+1:,0]+=target[-1]-v[-1,0]
            v[:,0]=target
            record['frame_slant'].update(top_slopes=top,corner=xy.tolist())
    return geo.center(out,74.)


def extend(p,a,b,extra):
    # Extend below the last crossing rather than stretching the upper half.
    q=p[:b+1].copy()
    steps=geo.length(np.diff(q[a:],axis=0))
    if len(steps)<1 or steps.sum()<.1:return p
    t=np.r_[0.,steps.cumsum()/steps.sum()]
    q[a:]+=t[:,None]**3*extra
    return q


def inset(c,lines,refs,record):
    rule=interlock(c)
    if not rule:return lines
    q,body,n=rule
    sign=np.sign(q[-1,0]-q[0,0])
    m=find_sweep(lines,q)
    if not m:return lines
    j,a,b=m
    p=lines[j]
    if j==len(lines)-1 or geo.length(np.diff(p[b:],axis=0)).sum()>8:return lines
    # How much of the inset height does the main stroke span? Select a
    # reference set by the identity of the lower component, not its area.
    _,names,g=roles(c)
    ref={}
    for k,e in refs.items():
        h=interlock(k)
        if not h or len(h[1])!=len(body):continue
        if names and names[-1] not in ('？','?') and not any(
                name==names[-1] and cnt==len(body) for name,slot,cnt in parts.parts(k)):continue
        obs=curved_sweep(e,sign)
        if obs:ref[k]=obs
    if not ref:return lines
    size=np.median(list(ref.values()),axis=0)
    # Measure stroke projection relative to the embedded body instead of
    # the edge of the image. A pen can descend below the main writing box.
    trailing=np.vstack(lines[j+1:])
    mid,extent=box(trailing)
    if extent.min()<4:return lines
    target=float(np.quantile([s[0] for s in ref.values()],.85))
    diag=float(np.linalg.norm(p[b]-p[a]))
    width=float(np.quantile([s[2]*sign for s in ref.values()],.85))
    lateral=max(0.,width-p[b,0]*sign)
    # Compare the end *relative* to the surrounding inset, so increasing
    # the reach survives final normalization to a common image height.
    depth=[]
    for k in ref:
        xy=cloud(refs[k])
        near=xy[(xy[:,0]*sign<0)&(xy[:,1]>0)]
        if len(near)>10:depth.append(float(ref[k][1]-np.percentile(near[:,1],94)))
    lower=max(0.,size[1]-p[b,1])
    if len(depth)>1:
        lower=max(lower,np.median(depth)+trailing[:,1].max()-p[b,1])
    if lateral<2 and lower<2 and diag>=target:return lines
    gain=np.array([sign*lateral,lower])
    tangent=geo.unit(p[b]-p[a])
    gain+=max(0.,target-np.linalg.norm(p[b]+gain-p[a]))*tangent
    if gain@tangent<0:return lines
    out=list(lines)
    out[j]=extend(p,a,b,gain)
    # Moving the lower writing box upward leaves actual air beneath it.
    # Preserve its aspect. Extra length comes from above and below.
    ratio=diag/max(diag+float(gain@tangent),1.)
    for i in range(j+1,len(lines)):
        out[i]=(out[i]-mid)*ratio+mid-[0.,(1-ratio)*extent[1]]
    record['inset_projection']=dict(sources=ref,displacement=gain.tolist(),body_scale=ratio)
    return geo.center(out,74.)


def strokes_in_photo(e):
    points=np.column_stack(np.nonzero(skeleton(e)))[:,::-1].astype('f')-47.5
    return edges(points)


def paired_fall(c,lines,refs,record):
    _,names,idx=roles(c)
    if len(names)!=2 or names[-1] not in refs:return lines
    e=refs[names[-1]]
    q=pm.shape(c)[idx==1]
    src=pm.shape(e.label)
    if len(q)<4 or len(q)!=len(src):return lines
    # A symmetric pair at the end of a part with a descending centre stem.
    left,right=src[-2:]
    v=left[-1]-left[0]
    w=right[-1]-right[0]
    if v[0]>-12 or v[1]<12 or w[0]<12 or w[1]<12:return lines
    if np.ptp(src[-3,:,1])<42:return lines
    # Follow the stroke across the lower half until it turns upwards.
    xy=cloud(e)
    ink=xy[xy[:,1]>left[0,1]-3]
    if len(ink)<10:return lines
    end=ink[ink[:,0].argmin()]
    if end[0]>left[0,0]-12:return lines
    upper_ink=xy[xy[:,1]<left[0,1]-3]
    if len(upper_ink)<12:return lines
    center=np.median(upper_ink[:,0])
    width=np.ptp(upper_ink[:,0])
    relative=(center-end[0])/max(width,1.)
    if len(lines)<3:return lines
    a=lines[-2]
    if len(a)<2:return lines
    b=int(a[:,0].argmin())
    if b<1 or a[b,1]-a[0,1]<8 or a[b,0]>=a[0,0]-6:return lines
    # Preserve a connection to a different stroke if the same contact
    # continued for longer than just the terminal flick.
    if geo.length(np.diff(a[b:],axis=0)).sum()>8:return lines
    from .universal_photo_parts import split
    start=split(c,lines) or max(0,len(lines)-len(q))
    if start>=len(lines)-2:return lines
    upper=np.vstack(lines[start:-2])
    width=min(np.ptp(q[:-2,:,0]),np.ptp(upper[:,0]))
    anchor=np.median(upper[:,0])
    # Use the opposite fall as a second scale reference. A small top
    # enclosure alone can exaggerate the estimated extension.
    balance=(center-end[0])/max(ink[:,0].max()-center,1.)
    reach=min(relative*width,balance*(lines[-1][:,0].max()-anchor))
    extra=np.clip(reach-(anchor-a[b,0]),0.,.55*width)
    if extra<1:return lines
    out=list(lines)
    out[-2]=extend(a,0,b,np.float32([-extra,.38*extra]))
    record['paired_projection']=dict(source=e.label,offset=float(extra),relative=float(relative))
    return geo.center(out,74.)


def final_bowl(c):
    """Find a lower-right bowl by its top, side and base strokes."""
    op,names,g=roles(c)
    if op!='⿰' or len(names)!=2 or np.sum(g==1)<5:return
    q=pm.shape(c)
    top,bottom=q[-2:]
    middle,span=box(q[-2:].reshape(-1,2))
    if middle[0]<4 or middle[1]<10 or span.min()<7 or span.max()>34:return
    v=bottom[-1]-bottom[0]
    if v[0]<9 or v[0]<2*abs(v[1]):return
    if top[:,0].max()-top[0,0]<.48*span[0] or top[-1,1]-top[0,1]<.32*span[1]:return
    if bottom[:,1].mean()<top[:,1].mean()+.25*span[1]:return
    return middle,span


def terminal_body(c,lines,refs,record):
    desc=final_bowl(c)
    if not desc or len(lines)<3:return lines
    mid,span=desc
    measures={}
    for k,e in refs.items():
        ref=final_bowl(k)
        if not ref:continue
        q,size=ref
        xy=cloud(e)
        # Assign points to the lower component by proximity to its public
        # medians. Only accept a recognisable two-dimensional region.
        target=pm.shape(k)[-2:].reshape(-1,2)
        d=geo.length(xy[:,None]-target).min(1)
        points=xy[(d<.52*size.min())&(xy[:,1]>q[1]-.65*size[1])&(xy[:,0]>0)]
        if len(points)<16:continue
        extent=np.percentile(points,95,axis=0)-np.percentile(points,5,axis=0)
        ratio=extent/size
        if ratio.min()<.4 or ratio.max()>1.85:continue
        measures[k]=ratio
    if len(measures)<3:return lines
    offset,size=box(lines[-1])
    if size.min()<6 or np.linalg.norm((offset-mid)/span)>1.1:return lines
    ratio=np.median(list(measures.values()),axis=0)
    goal=span*ratio
    factor=np.minimum(1.,goal/size).clip(.5,1.)
    if factor.min()>.9:return lines
    # Keep the left edge of the small bowl attached to a longer downstroke.
    anchor=np.array([lines[-1][:,0].min(),offset[1]])
    updated=[*lines[:-1],(lines[-1]-anchor)*factor+anchor]
    stem=lines[-2]
    if np.ptp(stem[:,1])>=2*np.ptp(stem[:,0]) and stem[:,1].max()>offset[1]-size[1]*.3:
        near=stem[np.argmin(abs(stem[:,1]-updated[-1][0,1]))]
        gap=updated[-1][0,0]-near[0]
        if 0<gap<size[0]*.45:
            # Restore the horizontal alignment of the small corner with
            # the supporting stem without creating a new pen contact.
            updated[-1][:,0]-=gap
    record['terminal_body']=dict(sources=list(measures),scale=factor.tolist(),original=size.tolist())
    return geo.center(updated,74.)


def vertical_exit(c,lines,refs,record):
    """Estimate a terminal return from *other* photos with the same suffix."""
    if len(lines)!=1:return lines
    p=lines[0]
    j=int(p[:,1].argmax())
    if j==0 or j+1>=len(p) or p[j,0]<6 or p[j,1]<15:return lines
    y=p[j,1]
    start=np.flatnonzero((p[:j,1]<y-35)&(np.abs(p[:j,0]-p[j,0])<10))
    if not len(start):return lines
    a=int(start[-1])
    if np.ptp(p[a:j+1,0])>10 or np.ptp(p[j:,0])>12:return lines
    from .universal_analogy_reader import photo_tails
    values={}
    for i,k in same_slot(c,refs):
        if i!=1:continue
        opts=[v for v in photo_tails(refs[k]) if v[-1,1]>14 and v[-1,0]>5]
        if not opts:continue
        tail=max(opts,key=lambda v:v[-1,0]+v[-1,1])
        values[k]=float(tail[:,1].max()-tail[-1,1])
    if len(values)<2:return lines
    if np.median(list(values.values()))>1 or y-p[-1,1]<3:return lines
    record['vertical_exit']=dict(evidence=values,return_removed=float(y-p[-1,1]))
    return geo.center([p[:j+1]],74.)
