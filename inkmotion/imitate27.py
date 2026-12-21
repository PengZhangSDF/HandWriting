# SPDX-License-Identifier: AGPL-3.0-only
"""Match recurring gestures by direction, contact boundaries and travel.

Only the displacement of an existing trajectory can be transferred. A
complete target glyph can never be taken from the reference observations.
Map each part between its two *public* frames. Retain space for the rest of
the target and keep actual pen-up states when bringing key points closer.
"""
from __future__ import annotations
import torch
import torch.nn.functional as F
from .cadence27 import repeated
from .warp26 import annotations
from .token27 import partition,segments
from .contour27 import smooth


def path_info(path,start,stop):
    # Uniformly spaced samples alone tend to lose a quick hook or a dot.
    # In addition to the ink, preserve every original vertex.
    xy,ok,enter,leave,length,u,v,arc,left,right,part,time,total=annotations(path)
    index=torch.arange(path.size(1),device=path.device)
    inside=(index>=start[:,None])&(index<=stop[:,None])&ok
    arm=inside&(index!=stop[:,None])&(path[:,:,2]>0)
    forward=u*arm[...,None]
    backward=v*F.pad(arm[:,:-1],(1,0))[...,None]
    sample=torch.stack([xy,xy+forward*(length*.33)[...,None],xy+forward*(length*.67)[...,None]],2)
    low=xy.masked_fill(~inside[:,:,None],1.e4).amin(1)
    high=xy.masked_fill(~inside[:,:,None],-1.e4).amax(1)
    centre=.5*(low+high)
    size=(high-low).clamp_min(0.)
    unit=(.86*size+.14*size.amax(1,keepdim=True)).clamp_min(8)
    position=(sample-centre[:,None,None])/unit[:,None,None]
    travel=arc-arc.gather(1,start[:,None])
    duration=travel.gather(1,stop[:,None]).clamp_min(2.)
    phase=(travel[:,:,None]+length[:,:,None]*xy.new_tensor([0.,.33,.67]))/duration[:,None]
    h=F.normalize(forward/unit[:,None],dim=2)
    t=F.normalize(backward/unit[:,None],dim=2)
    incoming=torch.stack([t,h,h],2)
    outgoing=h[:,:,None].expand(-1,-1,3,-1)
    tag=xy.new_tensor([1.,0.,0.])
    first=inside&(enter|(index==start[:,None]))
    last=inside&(leave|(index==stop[:,None]))
    boundaries=torch.stack([first,last],2)[:,:,None]*tag[None,None,:,None]
    valid=torch.stack([inside,arm,arm],2)
    features=torch.cat([position,phase[...,None]*.96,incoming*.16,outgoing*.16,boundaries*.28],3)
    return features,valid,centre,size,unit


def effects(c,st,library,desc):
    result=[]
    for level,a,b,rows in repeated(c,tuple(sorted(st.ranges27))):
        if len(rows)<2 and not rows[0][-1]:continue
        entries=[]
        for confidence,r,s,t,direct in rows:
            p,y,start,stop,valid=st.ranges27[r]
            lo,hi=start[s],stop[t-1]
            active=valid[s:t].all()&(hi-lo>=3)
            features,mask,centre,size,units=path_info(p[None],lo[None],hi[None])
            ok=mask.flatten()
            source=features.flatten(0,2)[ok]
            intact=y[s,14]*y[t-1,15]
            independent=direct and a==0 and b==desc['n']
            slot=partition(r).index((s,t)) if (s,t) in partition(r) else None
            repeated_slot=(a,b) in partition(c)
            gain=(.33+.67*y[s:t,21].mean().clamp(0.,1.))*(.60+.40*intact)
            mass=confidence*gain*active*(size.amin()>4.)
            # When an embedded form is the whole query, trust its direction
            # only. Do not import the position or the enclosing box.
            shift=None
            if slot is not None and repeated_slot and b-a<desc['n']:
                tone=library[r][slot].to(y.device)
                current=desc['frame'][partition(c).index((a,b))]
                base=(y[s:t,21].mean()+.29).clamp(0.,1.)
                shift=((centre[0]-36*tone[:2])*.75+36*current[:2],
                       ((size[0]-48*tone[2:4])*.83+48*current[2:4]).clamp_min(5.),base)
            entries.append((source,mass,intact,y[s:t-1,15],shift,independent))
        result.append((a,b,level,entries))
    return result


def accord(paths,measurement,relations):
    y,start,stop,valid=measurement
    reward=paths.new_zeros(len(paths),3)
    for a,b,level,relations_ in relations:
        if not any(e[-1] for e in relations_):continue
        # A complete embedded motion may have a different enclosing scale.
        # Compare the release pattern, turn locations and direction. Never
        # transfer a partial motion from another contact as a pen lift.
        points,mask,_,_,_=path_info(paths,start[:,a],stop[:,b-1])
        x=points[:,:,0]
        live=mask[:,:,0]
        size=live.sum(1).clamp_min(1)
        contact=y[:,a:b-1,15]
        amount=0.
        vote=torch.zeros_like(reward)
        for ref,w,intact,q,delta,full in relations_:
            if not full or len(ref)==0:continue
            dist=torch.cdist(x,ref[None]).masked_fill(~live[:,:,None],3.)
            gap=dist.amin(2)
            forward=(gap*live).sum(1)/size
            reverse=dist.amin(1).mean(1)
            mismatch=(contact-q).abs().mean(1)
            difference=-(1.75*forward+2.45*reverse+.98*mismatch)
            trust=w*(.42+.58*intact)
            vote+=trust*torch.stack([difference,-mismatch,difference*intact],1)
            amount=amount+trust
        reward+=vote/(amount+.23)
    return reward


def pull(p,measured,relationships):
    y,start,stop,valid=measured
    delta=torch.zeros_like(p[:,:,:2])
    weights=torch.zeros_like(p[:,:,2])
    for a,b,level,items in relationships:
        first,end=start[:,a],stop[:,b-1]
        features,mask,centre,size,units=path_info(p,first,end)
        x=features[:,:,0]
        live=mask[:,:,0]
        active=valid[:,a:b].all(1)&(end>first+2)&(size.amin(1)>3.)
        for ref,trust,intact,contact,shift,full in items:
            if not len(ref):continue
            # Local matches are continuous in direction and contact time.
            # Uncertain alignment attracts very weakly, particularly near
            # the edges of a radically shortened or omitted movement.
            d=torch.cdist(x,ref[None])
            match=(d.square()*-51.).softmax(2)
            motion=(match@ref[:,:2]-x[:,:,:2])*units[:,None]
            agreement=(-5.2*d.amin(2).square()).exp()
            if shift is not None:
                origin,wh,good=shift
                offset=(origin-centre).clamp(-7.,7.)
                resize=(wh-size).clamp(-9.,9.)
                motion+=.73*good*(offset[:,None]+x[:,:,:2]*resize[:,None])
            strength=level/(level+1.7)*trust*(1.28 if full else 1.)
            weight=agreement*live*active[:,None]*strength
            weights+=weight
            delta+=motion.clamp(-8.,8.)*weight[:,:,None]
    return delta/(weights+.49)[...,None]


def imitate(c,p,relations,amount):
    measured=segments(c,p)
    deltas=[]
    for j,info in enumerate(relations):
        q=tuple(t[j:j+1] for t in measured)
        deltas.append(pull(p[j:j+1],q,info))
    return smooth(p,amount*torch.cat(deltas))
