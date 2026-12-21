# SPDX-License-Identifier: AGPL-3.0-only
"""Transfer local connections, frame placement and returning movements.

Only consume the anonymous context and the public training pool. Separate
observed ink from predicted contact choices. Never insert straight bridges
between events assigned to different strokes.
"""
import numpy as np
import torch
from functools import lru_cache
from .universal_photo_parts import pm,box,split,prefix,isolate,roles,same_slot
from .universal_articulation import inside,inner,arc
from .universal_envelope import strokes_in_photo
from .universal import geo,parts


@lru_cache(maxsize=12000)
def segments(c):
    op,names,g=roles(c)
    groups={}
    for i,k in enumerate(names):
        if k in '？?':continue
        ix=np.flatnonzero(g==i)
        if len(ix)<2 or np.ptp(ix)+1!=len(ix):continue
        if len(ix)!=len(parts.description(k)[1]):continue
        groups[i]=(k,int(ix[0]),int(ix[-1]+1))
    return groups


def embedded(c,observations):
    # Look up the query as a simple subcomponent. Location is taken from
    # the dictionary's order, never from a substring or the final n strokes.
    n=len(pm.shape(c))
    if not 3<=n<=6:return {}
    out={}
    for k,x in observations.items():
        for _,(name,a,b) in segments(k).items():
            if name==c and b-a==n and b<=len(x)+1:out[k]=x[a:b-1]
    return out


def contact_mode(v):
    # Compute the full count distribution. Rounding the sum can create
    # spurious joins even if most mass is still on all-separate.
    distribution=np.ones(1)
    for p in v:distribution=np.convolve(distribution,[1.-p,p])
    return len(v)+1-int(distribution.argmax()),distribution


def eligibility(c,profile,pool,count,valid,details):
    sources=embedded(c,profile)
    if not sources:return valid
    n=len(pm.shape(c))
    v=np.median(list(sources.values()),axis=0)
    # Use the expected number only to admit attested abbreviated forms.
    # The temporal and spatial evidence must agree on where to combine.
    desired,prob=contact_mode(v)
    if v.sum()<1. or desired>=details['contact_stage']['before'] or desired<1:return valid
    candidates=count==desired
    if candidates.sum()<3:return valid
    target=torch.as_tensor(v,device=count.device)
    motion=pool[:,n:2*n-1]
    align=((motion-target)**2).mean(1)
    # Preserve the direction and placement of all the principal strokes.
    coverage=pool[:,:n].mean(1)
    mask=candidates&(coverage>=coverage[candidates].median())
    candidates=mask&(align<=align[mask].median())
    details['embedded_links']=dict(sources=list(sources),links=v.tolist(),contacts=desired,probability=prob.tolist(),
                                  available=int(candidates.sum()))
    return candidates


def joined_prefix(c,lines,refs,readings,details):
    # A branch point in a skeleton can split a continuous pen gesture.
    # Use the pictures to select a physically one-contact public prefix.
    rule=prefix(c)
    if not rule or rule[0]!=2 or split(c,lines)!=2:return lines
    _,center,size=rule
    examples={}
    for side,k in same_slot(c,refs):
        if side or k not in readings:continue
        visible=isolate(refs[k])
        if not visible:continue
        examples[k]=visible
    if len(examples)<3:return lines
    linked=[k for k,s in examples.items() if s[3]==1 and readings[k][0]>.5]
    if len(linked)<=len(examples)/2:return lines
    from .universal_photo_parts import signature,match
    sketches={k:signature(examples[k][0]) for k in linked}
    origins=np.stack([examples[k][1] for k in linked])
    sizes=np.stack([examples[k][2] for k in linked])
    choices=[]
    # Trace a single path through the skeleton of a separated source,
    # including both sides of an observed crossing. Never bridge an air gap.
    for k in linked:
        pts=examples[k][0]
        path=geodesic(pts)
        if path is None:continue
        m,span=box(path)
        if (span/examples[k][2].clip(1)).min()<.78:continue
        stroke=signature(geo.station(path,.6)[0])
        cost=np.median([match(stroke,a) for a in sketches.values()])
        cost+=np.abs(np.log((span+3)/(np.median(sizes,0)+3))).mean()
        choices.append((cost,k,path))
    if not choices:return lines
    _,k,p=min(choices,key=lambda row:row[0])
    target,extent=box(np.vstack(lines[:2]))
    mid,span=box(p)
    goal=(p-mid)*np.clip(np.median(sizes,0)/span.clip(1),.75,1.35)+target
    rest=np.vstack(lines[2:])
    # Keep the extent and gap distinct from the new trajectory's curvature.
    gap=(rest[None,:,0]-goal[:,None,0])
    close=abs(rest[None,:,1]-goal[:,None,1])<3.
    goal[:,0]-=max(0.,3.-gap[close].min(initial=3.))
    details['joined_prefix']=dict(sources=list(examples),connected=linked,shape=k,old_count=2,
                                  posterior={u:float(readings[u][0]) for u in examples})
    return geo.center([goal,*lines[2:]],74.)


def geodesic(pts):
    import heapq
    points=set(map(tuple,np.rint(pts+47.5).astype('i').tolist()))
    neighbors={}
    for x,y in points:
        neighbors[x,y]=[(x+i,y+j) for i in range(-1,2) for j in range(-1,2)
            if (i or j) and (x+i,y+j) in points and
            not (i and j and ((x+i,y) in points or (x,y+j) in points))]
    if len(points)<6:return
    ends=[p for p,v in neighbors.items() if len(v)==1]
    if len(ends)<2:return
    start=min(ends,key=lambda p:(p[1],p[0]))
    heap=[(0.,start)]
    dist={start:0.}
    prev={}
    while heap:
        d,u=heapq.heappop(heap)
        if d!=dist[u]:continue
        for v in neighbors[u]:
            w=d+np.hypot(v[0]-u[0],v[1]-u[1])
            if w>=dist.get(v,np.inf):continue
            prev[v]=u
            dist[v]=w
            heapq.heappush(heap,(w,v))
    end=max(ends,key=lambda p:(dist.get(p,-1),p[0],p[1]))
    if end==start:return
    trail=[end]
    while trail[-1]!=start:trail.append(prev[trail[-1]])
    if len(trail)<.68*len(points):return
    return geo.smooth_line(np.float32(trail[::-1])-47.5,.9,1.1)


def frame_inputs(c,refs,observed):
    if roles(c)[0]!='⿴' or 1 not in segments(c):return {}
    name,a,b=segments(c)[1]
    sources={}
    for k,e in refs.items():
        if k not in observed:continue
        for side,(key,i,j) in segments(k).items():
            if key!=name or j-i!=b-a:continue
            sources[k]=(i,j,observed[k][i:j-1])
    return sources


def terminal_pair(k,e,i,j,contact):
    q=pm.shape(k)
    a,b=q[j-2:j]
    if max(arc(a),arc(b))>19:return
    mid,span=box(q[i:j].reshape(-1,2))
    bottom=np.minimum(a[:,1].min(),b[:,1].min())
    if bottom<mid[1]:return
    paths=strokes_in_photo(e)
    opts=[]
    for p in paths:
        d,s=box(p)
        if p[:,1].min()<bottom-6 or abs(d[0]-mid[0])>span[0]*.5:continue
        if s[0]>.65*span[0] or s[1]>.55*span[1]:continue
        opts.append(p if p[0,1]<=p[-1,1] else p[::-1])
    opts.sort(key=lambda p:p[:,1].mean())
    if contact>.5 and len(opts)==1 and np.ptp(opts[0][:,1])>.12*span[1]:return opts
    if contact<.5 and len(opts)==2 and opts[1][:,1].min()>opts[0][:,1].max()+2:return opts


def center_inner(c,lines,refs,readings,details):
    sources=frame_inputs(c,refs,readings)
    if not sources or len(lines)<5:return lines
    _,a,b=segments(c)[1]
    q=pm.shape(c)
    if a!=2 or b!=len(q)-1 or len(lines)<a+3:return lines
    left,upper=lines[:a]
    base=lines[-1]
    if (np.ptp(left[:,1])<28 or left[:,0].max()>0 or np.ptp(base[:,0])<14 or
            base[:,1].mean()<15 or upper[:,1].min()>-16 or upper[:,1].max()<15):return lines
    top=upper[:,1].min()
    bottom=base[:,1].mean()
    l=np.median(left[:,0])
    if not (upper[:,0]>0).any():return lines
    r=np.median(upper[upper[:,0]>0,0])
    if not np.isfinite(r) or r-l<14:return lines
    # Estimate the outer vertical direction from both side runs, removing
    # the widening of the lower corners. The interior shares this axis.
    frame=details.get('frame_slant',{})
    if 'observed' not in frame:return lines
    slopes=frame['observed']
    slope=float(np.mean(slopes))
    center_y=(top+bottom)*.5
    width,height=r-l,bottom-top
    out=[left.copy(),upper.copy()]
    out[0][:,0]=l+slope*(left[:,1]-center_y)
    corner=np.argmin(geo.length(upper-np.array(frame.get('corner',[r,top]))))
    tip=int(upper[:,1].argmax())
    if not 0<corner<tip:return lines
    # Preserve the return in a margin, without running into a small body.
    u=out[1]
    v=u[corner:tip+1]
    v[:,0]=r+slope*(v[:,1]-center_y)
    if tip+1<len(u):
        turn=upper[tip+1:]-upper[tip]
        scale=min(1.,.22*height/max(1.,-turn[:,1].min()),.25*width/max(1.,-turn[:,0].min()))
        u[tip+1:]=u[tip]+turn*scale
    t=np.linspace(0,1,corner+1)
    origin=upper[0,0] if 'corner' not in frame else l+slope*(u[0,1]-center_y)
    u[:corner+1,0]=origin*(1-t)+u[corner,0]*t
    inner_paths=lines[a:-1]
    if np.vstack(inner_paths)[:,1].min()<top-1:return lines
    m,sz=box(np.vstack(inner_paths))
    if sz.min()<5:return lines
    target=np.array([(l+r)*.5,center_y])
    size=np.array([width,height])
    standard=box(q[a:b].reshape(-1,2))[1]/np.ptp(q,axis=(0,1)).clip(5)
    fit=size*np.minimum(standard,[.70,.70])
    body=[(p-m)*fit/sz+target for p in inner_paths]
    replaced=None
    for k,(i,j,link) in sources.items():
        marks=terminal_pair(k,refs[k],i,j,link[-1])
        if not marks or len(body)<2:continue
        # Only substitute detached, complete movement groups in the lower
        # part of the enclosed component. Never truncate a crossing.
        pos=int(len(body))
        while pos and body[pos-1][:,1].min()>center_y+.035*height:pos-=1
        if pos==len(body) or pos==0:continue
        mid,span=box(np.vstack(marks))
        if span[1]<4:continue
        head=np.vstack(body[:pos])
        lo=max(head[:,1].max()+3.,target[1]+.06*height)
        hi=target[1]+fit[1]/2
        if hi-lo<7:continue
        wanted=min(hi-lo,span[1]*fit[1]/np.ptp(pm.shape(k)[i:j,:,1]).clip(5))
        middle=np.array([target[0],(lo+hi)*.5])
        scale=np.array([min(1.,.4*fit[0]/max(2.,span[0])),wanted/span[1]])
        body=body[:pos]+[(p-mid)*scale+middle for p in marks]
        replaced=dict(shape=k,join_probability=float(link[-1]),contacts=len(marks))
        break
    floor=base.copy()
    mid,span=box(base)
    floor[:,0]=(floor[:,0]-mid[0])*width/span[0]+target[0]+slope*(bottom-center_y)
    details['frame_inner']=dict(sources=list(sources),axis=slope,interior=fit.tolist(),marks=replaced)
    return geo.center(out+body+[floor],74.)


def returning(p):
    if len(p)<4 or p[0,1]>-12 or p[-1,1]>8 or p[-1,0]<0:return
    low=int(p[:,1].argmax())
    if low==0 or low==len(p)-1:return
    v=p[-1]-p[low]
    if v[0]<=18 or v[1]>=-18 or p[low,1]-p[0,1]<36:return
    return np.r_[v/72, np.ptp(p,axis=0)/72,
                 arc(p[low:])/max(1.,arc(p)), p[low,0]/36]


def shell(c,lines,refs,bank,details):
    # A partial enclosure can be written in a single returning movement,
    # going down the side then turning back to sweep over the insert.
    # Keep the already isolated body; never cut a fused shell and insert.
    if 'inner_component' not in details:return lines
    ins=inner(c)
    if not ins:return lines
    group=details['inner_component']['contacts']
    if len(lines)-group<2:return lines
    outer=pm.shape(c)[:-ins[1]]
    if len(outer)<2 or outer[-1,-1,0]-outer[-1,0,0]<22:return lines
    samples={}
    for k,e in refs.items():
        if not e.lines:continue
        movement=returning(e.lines[0])
        if movement is not None:samples[k]=movement
    if len(samples)<2:return lines
    goal=np.median(list(samples.values()),axis=0)
    options=[]
    for index,pts in enumerate(bank['points']):
        paths=geo.strokes(pts)
        if len(paths)<3:continue
        first=paths[0]
        desc=returning(first)
        if desc is None:continue
        body=inside(c,paths)
        if not body or len(body)!=len(paths)-1:continue
        # Score actual motion, then contour agreement of the covering
        # strokes in both directions. A stretched shortcut cannot win.
        source=np.vstack([geo.station(p,1.)[0] for p in outer])
        q=geo.station(first,1.)[0]
        dist=geo.length(q[:,None]-source)
        error=(dist.min(0).mean()+dist.min(1).mean())/12
        loss=error+np.linalg.norm(desc-goal)
        options.append((loss,index,first))
    if not options:return lines
    cost,index,first=min(options,key=lambda t:t[0])
    details['returning_shell']=dict(sources=list(samples),eligible=len(options),
        original=len(lines)-group,template=int(bank['ids'][index]),contacts=1)
    return geo.center([first]+lines[-group:],74.)


def adapt(c,lines,refs,bank,readings,online,details):
    if c in refs:raise ValueError('Reference overlaps query')
    if online:return shell(c,lines,refs,bank,details)
    lines=joined_prefix(c,lines,refs,readings,details)
    return center_inner(c,lines,refs,readings,details)
