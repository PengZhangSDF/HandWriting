# SPDX-License-Identifier: AGPL-3.0-only
"""Isolate leading components in photos and match their complete pen paths.

The source is a group of anonymous *other* characters in the same slot.
Disconnected visual islands are kept together when they form a radical.
The donor is an actual pen prefix in the public candidate bank, never a
bridge between adjacent strokes. Refuse to cut a contact crossing the slot.
"""
from functools import lru_cache
import cv2
import numpy as np
import torch
from handwriting.pen import pen_model as pm
from . import geometry as geo
from .universal_analogy_reader import pixels, same_slot, skeleton
from .universal_structure import roles
from .universal_landmark_reader import interlock,find_sweep
from .universal_landmarks import landmarks


def box(p):
    lo,hi=p.min(0),p.max(0)
    return (lo+hi)/2,hi-lo


@lru_cache(10000)
def prefix(c):
    op,names,g=roles(c)
    if op!='⿰' or len(names)!=2 or np.any(np.diff(g)<0):return
    n=int((g==0).sum())
    if n<2 or n>5 or n==len(g):return
    q=pm.shape(c)
    mid,size=box(q[:n].reshape(-1,2))
    if mid[0]>-9 or size[0]>37:return
    return n,mid,size


def isolate(e):
    desc=prefix(e.label)
    if not desc or e.lines is not None:return
    n,mid,size=desc
    ink=pixels(e).astype('uint8')
    count,labels,stats,centers=cv2.connectedComponentsWithStats(ink)
    valid=np.flatnonzero(stats[1:,4]>=5)+1
    if len(valid)<2:return
    left=stats[valid,0].min()-47.5
    # Select complete islands. The projection of the right part can overlap
    # in x, especially under a left-slanted vertical or an extended sweep.
    choose=[j for j in valid if centers[j,0]-47.5<min(-5,left+.34*72)
            and stats[j,0]+stats[j,2]-48<min(3.,mid[0]+size[0]*.5+10)]
    if not choose or len(choose)==len(valid) or len(choose)>n+1:return
    mask=np.isin(labels,choose)
    xy=np.column_stack(np.nonzero(mask))[:,::-1].astype('f')-47.5
    center,span=box(xy)
    if (len(xy)<16 or span[0]>39 or (span/size.clip(5)).min()<.39 or
            (span/size.clip(5)).max()>2.1 or abs(center[1]-mid[1])>20):return
    # Exclude the rest when thinning, so a nearby diagonal cannot become
    # the high or low endpoint of a small isolated stroke.
    graph=skeleton(e)
    thin=graph*mask
    if thin.sum()<6:return
    pts=np.column_stack(np.nonzero(thin))[:,::-1].astype('f')-47.5
    position,extent=box(pts)
    if extent.min()<4:return
    rest=graph*~mask
    rest_points=np.column_stack(np.nonzero(rest))[:,::-1].astype('f')-47.5
    if not len(rest_points):return
    return pts,position,extent,len(choose),float(geo.length(pts[:,None]-rest_points).min())


def signature(pts):
    mid,span=box(pts)
    # Normalise for geometric comparison, retaining absolute spans elsewhere.
    xy=(pts-mid)/span.clip(1)*26+15.5
    a=np.zeros((32,32),'uint8')
    x,y=np.rint(xy).astype(int).T
    a[y,x]=1
    return a,cv2.distanceTransform(1-a,cv2.DIST_L2,3).clip(0,9)


def match(a,b):
    # Bidirectional chamfer dissimilarity.
    return float(a[1][b[0]>0].mean()+b[1][a[0]>0].mean())*.5


def split(c,lines):
    rule=prefix(c)
    if not rule or len(lines)<2:return
    n,mid,size=rule
    out=[]
    for i in range(1,min(n+1,len(lines))):
        p=np.vstack(lines[:i])
        if p[:,0].max()>4:break
        pos,span=box(p)
        b=np.vstack(lines[i:])
        if (span.min()<3 or pos[0]>-9 or (span/size.clip(4)).min()<.3 or
            b[:,0].mean()<pos[0]+11 or b[:,0].min()<p[:,0].min()-4):continue
        # The next down event must belong to the next slot. A rightward
        # sweep of the suffix is free to re-enter later.
        if lines[i][:,0].mean()<pos[0]+max(7.,.32*span[0]):continue
        err=np.abs(np.log((span+3)/(size+3))).sum()+geo.length(pos-mid)/22
        out.append((err,i))
    return min(out)[1] if out else None


def donor(c,bank,records):
    demo=[signature(r[0]) for r in records.values()]
    refs=np.stack([np.r_[r[1],r[2],r[3]] for r in records.values()])
    goal=np.median(refs,axis=0)
    n,mid,size=prefix(c)
    # A detached dot must not be absorbed into a sweeping gesture.
    minimum=int(np.floor(goal[-1]))
    choices=[]
    for idx,p in enumerate(bank['points']):
        raw=geo.strokes(p)
        cut=split(c,raw)
        if not cut or cut<minimum:continue
        lines=raw[:cut]
        xy=np.vstack([geo.station(p,.4)[0] for p in lines])
        center,span=box(xy)
        if (span/goal[2:4]).min()<.4 or (span/goal[2:4]).max()>2.:continue
        sig=signature(xy)
        cost=np.median([match(sig,s) for s in demo])
        cost+=.65*np.abs(np.log(span/goal[2:4])).sum()
        # Compare visible components after rasterisation. Several pen
        # contacts may touch without ever forming a connected gesture.
        im=np.zeros((96,96),'uint8')
        for line in lines:
            cv2.polylines(im,[np.rint(line+48).astype('i')],False,1,2)
        cost+=abs(cv2.connectedComponents(im)[0]-1-goal[4])
        choices.append((cost,idx,lines,center,span))
    if not choices:return
    cost,ix,lines,center,span=min(choices,key=lambda x:x[0])
    if cost>4.5:return
    return lines,center,span,goal,int(bank['ids'][ix]),float(cost)


def position(c,lines,bank,refs,details):
    rule=prefix(c)
    if not rule:return lines
    cut=split(c,lines)
    if not cut:return lines
    sources={}
    for i,k in same_slot(c,refs):
        if i!=0:continue
        desc=isolate(refs[k])
        if desc:sources[k]=desc
    if len(sources)<3:return lines
    item=donor(c,bank,sources)
    if not item:return lines
    donor_lines,center,span,goal,idx,cost=item
    tail=lines[cut:]
    # Position relative to the entire body rather than to the sloping edge
    # of its longest projecting stroke. Keep the right part intact.
    other=np.vstack(tail)
    position=goal[:2].copy()
    position[0]=min(position[0],other[:,0].mean()-goal[2]/2-5)
    scale=np.clip(goal[2:4]/span,.58,1.75)
    block=[(p-center)*scale+position for p in donor_lines]
    a,b=[np.vstack([geo.station(p,1.)[0] for p in group]) for group in [block,tail]]
    # Keep the horizontal order along scan lines with ink on both sides.
    # A lower diagonal can extend under the neighbouring component.
    gap=np.clip(np.median([v[4] for v in sources.values()]),2.5,8.)
    dx=a[:,None,0]-b[:,0]
    dy=np.abs(a[:,None,1]-b[:,1])
    move=max(0.,(dx+np.sqrt((gap**2-dy**2).clip(0)))[dy<gap].max(initial=0.))
    if move>goal[2]:return lines
    block=[p-[move,0.] for p in block]
    position[0]-=move
    result=geo.center(block+tail,74.)
    details['optical_prefix']=dict(sources=list(sources),contacts=len(block),old_contacts=cut,
                                   public_template=idx,span=goal[2:4].tolist(),position=position.tolist(),
                                   chamfer_px=cost)
    return result


def curved_sweep(e,sign):
    """Follow connected ink beyond the straight portion of a curved sweep."""
    desc=interlock(e.label)
    if not desc:return
    canonical,body,n=desc
    if (canonical[-1,0]-canonical[0,0])*sign<=0:return
    # Align adjacent diagonal bands. A curved path can continue through an
    # intersection, but cannot skip white pixels or go backwards along it.
    graph=skeleton(e)
    y,x=np.nonzero(graph)
    if len(x)<12:return
    xy=np.column_stack([x,y]).astype('f')-47.5
    if sign<0:x=95-x
    order=np.argsort(x+y)
    length=np.zeros((96,96),'f')
    origin=np.full((96,96),-1,'i')
    for i in order:
        u,v=int(x[i]),int(y[i])
        d=geo.length(xy[i]-canonical[0])
        if d<17 and xy[i,1]<-9:
            length[v,u]=17-d
            origin[v,u]=i
        for dx,dy in [(1,0),(0,1),(1,1),(2,-1),(-1,2)]:
            a,b=u-dx,v-dy
            if not (0<=a<96 and 0<=b<96) or origin[b,a]<0:continue
            if dx+dy==1 and (dx<0 or dy<0):
                # Require a real intervening pixel for the small sideways
                # steps needed to follow a pen with a changing slope.
                step=(a+int(np.sign(dx)),b+int(np.sign(dy)))
                if not graph[step[1],95-step[0] if sign<0 else step[0]]:continue
            score=length[b,a]+(dx+dy)*.7071-abs(dx-dy)*.18
            if score>length[v,u]:
                length[v,u]=score
                origin[v,u]=origin[b,a]
    best=[]
    for i in np.nonzero((xy[:,0]*sign>7)&(xy[:,1]>3))[0]:
        start=origin[y[i],x[i]]
        if start<0:continue
        d=xy[i]-xy[start]
        if d[1]<22 or d[0]*sign<12 or abs(d[0])>1.8*d[1]:continue
        quality=length[y[i],x[i]]-.28*geo.length(xy[i]-canonical[-1])
        best.append((quality,start,i))
    if not best:return
    _,a,b=max(best)
    size=float(geo.length(xy[a]-xy[b]))
    return size,float(xy[b,1]),float(xy[b,0])


def lengthen(c,lines,refs,details):
    desc=interlock(c)
    if not desc:return lines
    q,body,n=desc
    sign=np.sign(q[-1,0]-q[0,0])
    matched=find_sweep(lines,q)
    if not matched:return lines
    i,a,b=matched
    p=lines[i]
    if i+1>=len(lines) or geo.length(np.diff(p[b:],axis=0)).sum()>8:return lines
    actual=geo.length(p[b]-p[a])
    evidence={}
    for k,e in refs.items():
        sample=curved_sweep(e,sign)
        if sample:evidence[k]=sample
    if len(evidence)<3:return lines
    # The upper tail of the writer's connected sweeps measures how far
    # the stroke can extend without displacing its nested component.
    length,depth,_=np.quantile(list(evidence.values()),.8,axis=0)
    delta=np.clip(length-actual,0,actual*.45)
    if delta<1 or depth<=p[b,1]:return lines
    unit=geo.unit(p[b]-p[a])
    reach=min(delta,(depth-p[b,1])/max(unit[1],.25))
    t=np.linspace(0.,1.,b-a+1) if b>a else np.zeros(1)
    s=p[:b+1].copy()
    s[a:]+=reach*(t*t)[:,None]*unit
    out=list(lines)
    out[i]=s
    details['curved_sweep']=dict(sources=evidence,increase=float(reach),contact=int(i))
    return geo.center(out,74.)


@lru_cache(10000)
def crosses(c):
    """Only test interior crossings with four substantial, distinct arms."""
    pts,v,ids,kind,l=landmarks(c)
    q=pm.shape(c)
    out=[]
    ind=np.flatnonzero(kind==3)
    for a,b in ind.reshape(-1,2):
        if abs(v[a]@v[b])>.56:continue
        reach=[]
        for i in (a,b):
            length=(q[ids[i]]-pts[a])@v[i]
            reach.extend([length.max(),-length.min()])
        if min(reach)>=10:
            out.append((pts[a],v[a],v[b]))
    return tuple(out)


def junction_mass(c,im):
    """One common centre must support both traces on both sides of the crossing."""
    tests=crosses(c)
    if not tests:return
    spec=torch.as_tensor(np.array(tests),device=im.device,dtype=torch.float32)
    u=spec[:,1:]
    # Rotation and translation are shared by all four arms.
    theta=torch.linspace(-.38,.38,5,device=im.device)
    cos,sin=theta.cos(),theta.sin()
    R=torch.stack([cos,sin,-sin,cos],1).view(5,2,2)
    direction=u[:,None]@R
    dist=im.new_tensor([-10.,-7.,-4.,0.,4.,7.,10.],dtype=torch.float32)
    z=direction[:,:,:,None,:]*dist[:,None]
    d=torch.arange(-10,11,2,device=im.device)
    offsets=torch.cartesian_prod(d,d).float()
    grid=spec[:,0,None,None,None,None,:]+z[:,:,None]+offsets[:,None,None,:]
    grid=(grid/48).reshape(1,-1,14,2)
    x=im[:,None].float()/im.amax((1,2))[:,None,None,None].clamp_min(1.)
    # A local max pool tolerates one raster pixel of position noise.
    x=torch.nn.functional.max_pool2d(x,3,1,1)
    parts=[]
    for a in x.split(64):
        r=torch.nn.functional.grid_sample(a,grid.expand(len(a),-1,-1,-1),align_corners=False)
        r=r.reshape(len(a),len(spec),5,len(offsets),2,7)
        left,right=r[...,:3].mean(5),r[...,4:].mean(5)
        support=torch.minimum(left,right).amin(4)
        support=torch.minimum(support,r[...,3].amin(4))
        parts.append(support.amax((2,3)))
    return torch.cat(parts,0)


def reference_level(examples):
    strong=[]
    for e in examples:
        if not crosses(e.label):continue
        r=junction_mass(e.label,torch.as_tensor(e.image,device='cpu')[None])
        strong.extend(r.flatten().tolist())
    return float(np.median(strong)) if len(strong)>=4 else None


def admission(c,episode,options,valid,details):
    level=episode.get('crossing')
    if level is None or not crosses(c):return valid
    values=junction_mass(c,torch.as_tensor(options['bank']['images'],device=valid.device))
    shared=values.amin(1)
    threshold=torch.minimum(shared[valid].median(),shared.new_tensor(level))
    details['photo_junction']=dict(count=len(crosses(c)),reference=level,minimum=float(threshold))
    return valid&(shared>=threshold)
