# SPDX-License-Identifier: AGPL-3.0-only
"""Transfer interlocking geometry, preserve joint coverage and connected runs."""
from functools import lru_cache
import cv2
import numpy as np
import torch
from .universal import geo,pm,tensor,parts
from .universal_analogy_reader import cloud,same_slot,division,photo_run,skeleton
from .universal_junction_reader import connected_exit
from .universal_landmarks import errors,landmarks


@lru_cache(10000)
def ordered_blocks(c):
    """Infer one unlabelled side when the complementary suffix is known."""
    seq,assignment=parts.description(c)
    if not seq or seq[0] not in '⿱⿸⿰⿹' or len(assignment)!=len(pm.shape(c)):
        return None
    g=[x[0] if x else None for x in assignment]
    if 1 not in g or g[-1]!=1:
        return None
    idx=g.index(1)
    if not idx or g[idx:]!=[1]*(len(g)-idx) or any(x not in (None,0) for x in g[:idx]):
        return None
    return seq[0],idx


@lru_cache(10000)
def interlock(c):
    pair=ordered_blocks(c)
    if not pair:
        return None
    op,i=pair
    if op not in '⿱⿸⿹' or len(pm.shape(c))-i<3:
        return None
    head,body=pm.shape(c)[:i],pm.shape(c)[i:]
    v=head[:,-1]-head[:,0]
    options=[]
    for j,(dx,dy) in enumerate(v):
        if dy<34 or abs(dx)<15 or abs(dx)>1.65*dy:
            continue
        sign=np.sign(dx)
        margin=sign*head[j,-1,0]-(body[:,:,0]*sign).max()
        if margin<2 or head[j,-1,1]<body[:,:,1].min()+5:
            continue
        options.append((float(dy+abs(dx)),j))
    if not options:
        return None
    _,j=max(options)
    return head[j],body,i


def find_sweep(lines,canonical):
    start,end=canonical[0],canonical[-1]
    direction=geo.unit(end-start)
    side=np.sign(direction[0])
    options=[]
    for i,p in enumerate(lines):
        if len(p)<2:
            continue
        # The extending part is allowed to bend, even inside another contact.
        arc=np.r_[0,np.cumsum(geo.length(np.diff(p,axis=0)))]
        candidates=np.flatnonzero((p[:,1]>0)&(p[:,0]*side>5))
        for j in candidates:
            if not j:continue
            d=p[j]-p[:j]
            direct=d@direction
            ok=(direct>23)&(direct>.72*(arc[j]-arc[:j]))&(d[:,1]>20)&(side*d[:,0]>7)
            if not ok.any():continue
            score=direct-.42*geo.length(p[:j]-start)
            a=int(np.argmax(np.where(ok,score,-1e5)))
            options.append((score[a]-.3*geo.length(p[j]-end),i,a,int(j)))
    if not options:return None
    _,i,a,j=max(options)
    return i,a,j


def proportions(e):
    shape=interlock(e.label)
    if shape is None:return None
    canonical,body,n=shape
    axis=np.sign(canonical[-1,0]-canonical[0,0])
    if e.lines is not None:
        match=find_sweep(e.lines,canonical)
        if match is None:return None
        i,a,b=match
        if i+1>=len(e.lines):return None
        p=e.lines[i]
        start,end=p[a],p[b]
        group=np.vstack(e.lines[i+1:])
        # Eliminate other outer strokes spanning most of the glyph.
        group=group[(group[:,1]>body[:,:,1].min()-12)&(group[:,0]*axis<end[0]*axis-3)]
        if len(group)<5:return None
        span=np.ptp(group,axis=0)
    else:
        direction=2 if axis<0 else 3
        pair=photo_run(e,direction,canonical[0],canonical[-1])
        if pair is None:return None
        start,end=pair
        xy=cloud(e)
        q=body.reshape(-1,2)
        d1=geo.length(xy[:,None]-canonical).min(1)
        d2=geo.length(xy[:,None]-q).min(1)
        group=xy[(d2<d1)&(d2<12)&(xy[:,1]>q[:,1].min()-6)]
        if len(group)<12:return None
        span=np.ptp(group,axis=0)
    if span.min()<7 or geo.length(end-start)<24:
        return None
    return np.r_[geo.length(end-start),span]


def transfer_sweep(c,lines,refs,details):
    shape=interlock(c)
    if not shape:return lines
    canonical,body,n=shape
    matched=find_sweep(lines,canonical)
    if not matched:return lines
    i,a,b=matched
    if i>=len(lines)-1:return lines
    p=lines[i]
    sign=np.sign(canonical[-1,0]-canonical[0,0])
    evidence={}
    base=np.ptp(body,axis=(0,1))
    matches=[]
    for k,e in refs.items():
        alt=interlock(k)
        if alt is None or sign*(alt[0][-1,0]-alt[0][0,0])<=0:continue
        value=proportions(e)
        if value is None:continue
        dims=np.ptp(alt[1],axis=(0,1))
        diff=geo.length(np.log(dims.clip(1)/base.clip(1)))
        normalized=value[1:]*base/dims.clip(1)
        matches.append((diff,k,np.r_[value[0],normalized]))
    # Match the aspect of the inset. A wide roof and a small closed
    # insert have different relations even when the sweeping pen agrees.
    for diff,k,value in sorted(matches)[:4]:
        if diff<=.5 or not evidence:evidence[k]=value
    if not evidence:
        return lines
    lengths=np.stack(list(evidence.values()))
    ratios=lengths[:,1:]/lengths[:,:1]
    sweep=np.quantile(lengths[:,0],.8)
    length=geo.length(p[b]-p[a])
    # Jointly budget the long stroke and the inset body. Preserve the
    # body aspect and relative contact placement within the inset.
    offset=np.ptp(body,axis=(0,1))
    focus=(body.min((0,1))+body.max((0,1)))/2
    sub=[]
    for j in range(i+1,len(lines)):
        q=lines[j]
        if np.linalg.norm((q.mean(0)-focus)/offset.clip(10))<.95:
            sub.append(j)
    if not sub:return lines
    stack=np.vstack([lines[j] for j in sub])
    extent=np.ptp(stack,axis=0)
    center=(stack.max(0)+stack.min(0))/2
    if min(extent)<5:return lines
    desired=np.median(ratios,axis=0)
    current=extent/length
    ratio=np.sqrt(np.prod(desired/current)).clip(.58,1.25)
    # Decrease the cost of extrapolating beyond the public range when
    # the other letters have a projecting stroke and a small interior.
    growth=np.clip(max(sweep/length,1/np.sqrt(ratio)),1.,1.45)
    # Budget length and body independently so extending the dominant
    # stroke cannot also enlarge a secondary inset.
    scale=np.clip(np.minimum(ratio,1/growth),.65,1.)
    out=[q.copy() for q in lines]
    for j in sub:
        out[j]=(out[j]-center)*scale+center
    # A small return at the end of the sweep can turn an ordinary left
    # fall into a hook. Distinguish a loose tail from a real connection.
    tail=geo.length(np.diff(p[b:],axis=0)).sum()
    if tail<=.35*length:
        u=p[:b+1].copy()
        tangent=geo.unit(p[b]-p[a])
        weight=((u-p[a])@tangent/length).clip(0,1)
        weight[:a]=0.
        u+=weight[:,None]**2*(growth-1)*length*tangent
        out[i]=u
    details['interlocking']=dict(sources={k:v.tolist() for k,v in evidence.items()},growth=float(growth),
                                  body_scale=float(scale),stroke=int(i),body=sub)
    return geo.center(out,74.)


@lru_cache(8192)
def through_axis(c):
    q=pm.shape(c)
    # A single stem spans the core of two or more transverse strokes.
    idx=landmarks(c)[2][landmarks(c)[3]==3]
    for i in set(idx.tolist()):
        if (idx==i).sum()<2:continue
        stem=q[i]
        a=np.ptp(stem,axis=0)
        if a[1]>60 and a[0]<.35*a[1] and abs(stem[:,0].mean())<13:
            return True
    return False


def stem_envelope(c,lines,refs,details):
    if not through_axis(c):return lines
    candidates={}
    for k,e in refs.items():
        if through_axis(k) and parts.layout(c)[0]==parts.layout(k)[0]:
            span=np.ptp(cloud(e),axis=0)
            gain=span[0]/max(span[1],1.)/(np.ptp(pm.shape(k)[:,:,0])/72)
            candidates[k]=float(gain)
    if len(candidates)<2:return lines
    width=np.ptp(pm.shape(c)[:,:,0])
    w,h=np.ptp(np.vstack(lines),axis=0)
    desired=width*np.median(list(candidates.values()))
    gain=float(np.clip(desired*h/(72*max(w,1.)),.65,1.4))
    details['central_stem']=dict(scale=gain,sources=candidates)
    return geo.center([s*[gain,1.] for s in lines],74.)


def preserve_internal_runs(c,raw,lines,refs,details):
    """Avoid dropping an internal mark when a reference suffix is shorter."""
    region=details['analogy'].get('partition')
    if not region or not region.get('source') or len(raw)<2:return lines
    frame=division(c)
    if not frame:return lines
    axis,mid,n=frame
    if n<=region['contacts'] or region['contacts']!=1:return lines
    tail=raw[-1]
    template=pm.shape(c)[-n:]
    # Test for a directed run near the preceding canonical stroke.
    anchor=template[-2]
    v=geo.unit(anchor[-1]-anchor[0])
    d=np.diff(tail,axis=0)
    dist=geo.length(tail[:-1,None]-anchor).min(1)
    main=geo.length(anchor[-1]-anchor[0])
    amount=(d@v).clip(0)[dist<9].sum()
    if amount<.25*main:return lines
    disk=geo.center(raw,74.)
    last=disk[-1]
    new=connected_exit(c,[last],refs,details)
    if not details.get('chain_suffix'):return lines
    # connected_exit recenters the stand-alone path. Restore the original
    # scale and placement using the unchanged prefix before the shared run.
    j=details['chain_suffix']['start']
    if j<1:return lines
    ratio=geo.length(last[j]-last[0])/max(.01,geo.length(new[0][j]-new[0][0]))
    aligned=(new[0]-new[0][0])*ratio+last[0]
    if not .25<ratio<2:return lines
    details['preserved_internal_run']=float(amount)
    return geo.center([*disk[:-1],aligned],74.)


def initial_sweep(c,lines,record):
    # A reverse approach before an opposing pair of long strokes can
    # resemble two dots. Locate the true entry by matching both its
    # position and the direction of the subsequent uninterrupted run.
    q=pm.shape(c)
    if len(q)<2 or len(lines[0])<5:return lines
    v=q[:2,-1]-q[:2,0]
    if geo.unit(v[0])@geo.unit(v[1])>-.65 or geo.length(v).min()<14:return lines
    p=lines[0]
    axis=geo.unit(v[0])
    l=np.r_[0,np.cumsum(geo.length(np.diff(p,axis=0)))]
    size=geo.length(v[0])
    opts=[]
    for j in np.flatnonzero((l<.95*size)&(l>2)):
        k=np.searchsorted(l,l[j]+.7*size)
        if k>=len(p):continue
        if (p[j]-p[0])@axis>-.15*size or (p[k]-p[j])@axis<.5*size:continue
        if geo.length(p[j]-q[0,0])>.5*size:continue
        opts.append(((p[j]-q[0,0])@axis,int(j)))
    if not opts:return lines
    j=min(opts)[1]
    record['reverse_approach_px']=float(l[j])
    return geo.center([p[j:],*lines[1:]],74.)


def leading_component(c,lines,refs,details):
    # Transfer a compact, isolated left-hand group only when its entire
    # first contact is underrepresented. Never split a cross-group chain.
    from .universal_structure import roles
    op,names,g=roles(c)
    if op!='⿰' or len(names)!=2 or len(lines)<2:return lines
    n=int((g==0).sum())
    if not 2<=n<=4:return lines
    head=pm.shape(c)[:n]
    xy=np.ptp(head,axis=(0,1))
    if xy[1]>44 or xy.min()<7:return lines
    divider=float(head[:,:,0].max()+3)
    if lines[0][:,0].max()>divider or lines[1][:,0].mean()<divider:return lines
    def descriptor(q):
        s=geo.length(np.diff(q,axis=0)).sum()
        return np.r_[np.ptp(q,axis=0),s]
    matches=[]
    for slot,k in same_slot(c,refs):
        e=refs[k]
        if slot or e.lines is None or len(e.lines)<2:continue
        sub=pm.shape(k)[roles(k)[2]==0]
        if len(sub)!=n:continue
        p=e.lines[0]
        cut=sub[:,:,0].max()+4
        if p[:,0].max()>cut or e.lines[1][:,0].mean()<cut:continue
        measured=descriptor(p)
        if measured.min()<5:continue
        matches.append((k,p,measured))
    if len(matches)<2:return lines
    typical=np.median([r[2] for r in matches],axis=0)
    observed=descriptor(lines[0])
    if observed[2]>=typical[2] and observed[:2].min()>=typical[:2].min():return lines
    k,p,_=min(matches,key=lambda r:geo.length(np.log(r[2]/typical)))
    def center(s):return (s.min(0)+s.max(0))*.5
    block=p-center(p)+center(lines[0])
    details['prefix_source']=k
    return geo.center([block,*lines[1:]],74.)


class LandmarkReader:
    def __init__(self,chars,config):
        self.tables=dict(zip(chars,config['table'].split(config['counts']),strict=True))

    @staticmethod
    def reference(examples):
        if examples[0].lines is not None:return None
        rows=[]
        for e in examples:
            ink=skeleton(e)
            degree=cv2.filter2D(ink,cv2.CV_16S,np.ones((3,3),'f'),borderType=cv2.BORDER_CONSTANT)
            n=len(pm.shape(e.label))
            ends=((ink>0)&(degree==2)).sum()
            pieces=cv2.connectedComponents(ink)[0]-1
            rows.append((ends/(2*n),pieces/n,n))
        # Crossing strokes may be one visible island. Local endpoints and
        # islands are complementary lower bounds, not exact lift counts.
        return np.array(rows,dtype=float)

    @staticmethod
    def local(c,episode):
        data=np.asarray(episode['landmark'])
        if data.ndim==1:return data
        near=data[abs(data[:,2]-len(pm.shape(c)))<=1]
        if len(near)<8:near=data
        return np.median(near[:,:2],axis=0).clip(0,1)

    def candidates(self,c,bank):
        p=tensor(bank['points'])
        distance=errors(c,p)
        if c in self.tables:
            table=self.tables[c].to(p.device)
        else:
            # For novel characters, the evaluation authors are absent
            # from the public template pool. Do not fit or cache weights.
            table=torch.quantile(distance,distance.new_tensor([.2,.5,.8,.95]),dim=0).T
        return distance,table

    def feasible(self,c,options,episode,first,details):
        # Predict contact topology before conditioning geometry on it.
        # Observed trajectory input already provides reliable speed and
        # lift evidence. Do not replace it by similarity to print.
        count=options['junctions'][2][:,0]
        if episode['online']:
            valid=count==count[first]
        else:
            # A conservative lower confidence bound on the number of
            # physical contacts from visible islands and endpoints.
            # Discount in proportion to ambiguous endpoints.
            ends,pieces=LandmarkReader.local(c,episode)
            n=len(pm.shape(c))
            # Use endpoints when there is independent support for detached
            # writing. Nearby crossings can merge several contacts visually.
            estimate=ends if pieces>.5 else .5*(ends+pieces)
            minimum=np.ceil(max(0.,n*estimate-(1-ends)))
            # Keep real abbreviations available when the ink is joined.
            valid=count>=min(float(count.max()),float(minimum))
        details['contact_stage']=dict(before=int(count[first]),eligible=int(valid.sum()))
        return valid

    def cost(self,c,options,episode,details):
        dist,table=options['landmarks']
        q,v,idx,kind,length=landmarks(c)
        n=len(length)
        # Directional error, normalized against other writers at each
        # exact location. Rare misses matter more at true intersections.
        residual=((dist-table[:,1])/(table[:,3]-table[:,1]).clamp_min(3.)).clamp(0,2.5)
        cross=residual[:,3*n:]
        cost=residual[:,:3*n].reshape(-1,n,3)
        stroke=cost.mean(2)
        loss=(stroke-.7).clamp_min(0).square().sum(1)
        if cross.size(1):
            loss=loss+cross.square().mean(1)+cross.amax(1).square()
        if episode['online']:
            # Strongly abbreviated writing shifts locations. Do not
            # replace an already likely contact sequence by a different
            # one solely because its points lie closer to print.
            loss=(loss-1).clamp_min(0)
        # For photos, respect the distribution of separate pen marks.
        # One continuous stroke spanning an entire cluster is different
        # from several short omissions. Use the calibrated count tendency.
        if not episode['online']:
            cap=episode['junctions']['cap']
            raw=options['junctions'][2]
            gap=(details['joint_count']-raw[:,0]).clamp_min(0)
            loss=loss+cap[0].clamp_min(0)*gap.square()
            ends,pieces=self.local(c,episode)
            floor=n*(ends+pieces)*.5
            visible=(floor-raw[:,0]).clamp_min(0)
            loss=loss+visible.square()
            details['static_discontinuity']=[float(ends),float(pieces)]
            # Penalise connecting through a boundary where both neighbours
            # have strong evidence of a lift.
            if n>1:
                target=tensor(details['predicted_same_contact'])
                p=episode['edge_pool'][:,n:2*n-1]
                loss=loss+((p-target).clamp_min(0).square()*(1-target)).sum(1)
        details['landmark_sites']=int(len(idx))
        return loss

    @staticmethod
    def place(c,raw,lines,refs,details):
        out=preserve_internal_runs(c,raw,lines,refs,details)
        out=initial_sweep(c,out,details)
        out=leading_component(c,out,refs,details)
        out=transfer_sweep(c,out,refs,details)
        out=stem_envelope(c,out,refs,details)
        details.update(output_span=np.ptp(np.vstack(out),axis=0).tolist(),retained_contacts=len(out))
        return out
