# SPDX-License-Identifier: AGPL-3.0-only
"""Edge- and stroke-aware adjustment after a trajectory is chosen.

The size of a pen gesture comes from repeated *other* characters and
the shared forecasts. Coordinates are bounded even when evidence is weak.
"""
from __future__ import annotations
import torch
from .warp26 import annotations
from .splice27 import centered
from .token27 import segments
from .drawing27 import regularity


def estimate(info,k,gain=1.):
    d=info[k]
    return d['base']+d['scale']*d['goal']*gain


def extent(p,info,amount=.67,power=1.26):
    # Use log aspect to keep a broad horizontal and long vertical in
    # proportion. Do not drive a rare flourish back to a square.
    desired=estimate(info,'body',power)
    confidence=info['body']['trust']
    size=desired[:,:2]*72.
    value=desired[:,2].clamp(-1.5,1.5)
    xy=p[:,:,:2]
    mask=p[:,:,2:]!=0
    span=xy.masked_fill(~mask,-100.).amax(1)-xy.masked_fill(~mask,100.).amin(1)
    jacobian=(span/(span+8)).mean(1)
    actual=((span[:,0]+8)/(span[:,1]+8)).log()
    logchange=(value-actual)/jacobian.clamp_min(.45)
    basic=((size.clamp_min(6.)+1)/(span+1.)).log()
    basic=basic[:,0]-basic[:,1]
    adj=.66*logchange+.34*basic
    reliable=.46+.58*confidence[:,2]
    change=(adj*reliable*amount).clamp(-.22,.22)
    use=(span.amin(1)>11)&(size.amin(1)>8)
    factor=torch.exp(change*use.float())
    out=xy*torch.stack([factor,torch.ones_like(factor)],1)[:,None]
    return centered(torch.cat([out,p[:,:,2:]],2))


def tips(p,info,amount=.65,power=1.15):
    xy,ok,enter,exit_,length,u,v,arc,left,right,part,time,total=annotations(p)
    n=len(p)
    row=torch.arange(n,device=p.device)
    end=ok.sum(1)-1
    target=estimate(info,'tip',power)
    v0=xy[:,0]
    v1=xy[row,end]
    last=part==part[row,end][:,None]
    top=(xy[:,:,1].masked_fill(~(last&ok),-100.)).amax(1)
    rise=top-v1[:,1]
    trust=info['tip']['trust']
    a=(target[:,:2]*36-v0)*(.32+.69*trust[:,:2])
    b=(target[:,2:4]*36-v1)*(.32+.69*trust[:,2:4])
    t=target[:,4]*36
    extra=((rise-t)*(trust[:,4]+.48)).clamp(-9.,9.)
    factor=torch.where((rise>3.)|(t<3.),.45,.14)
    b[:,1]=b[:,1]*(1-factor)+factor*extra
    init=(part==0)*ok
    last=last*ok
    # Preserve a directional return. Permit a whole short mark to move
    # but also permit changes of span at its free end.
    life=right+left
    w0=(1-left/(.28*life+11).clamp(13.,41.)).relu()*init
    w1=(1-right/(.28*life+11).clamp(13.,41.)).relu()*last
    delta=(a.clamp(-8.,8.)[:,None]*w0[:,:,None]+b.clamp(-10.,10.)[:,None]*w1[:,:,None])
    inverse,ok,*_=regularity(p)
    shift=inverse@delta
    return centered(torch.cat([xy+amount*shift,p[:,:,2:]],2))


def parts(c,p,desc,info,amount=.72,power=1.45):
    """Fit position, span and orientation only to credible individual runs."""
    if desc is None or desc['n']<2:return p
    n=desc['n']
    a,start,stop,valid=segments(c,p)
    est=desc['estimate']
    baseline,scale=desc['frame'].chunk(2,1)
    value=torch.lerp(baseline,est,power)
    certainty=(1.13-.85*desc['sd'][:,:,:14].exp().mean(2)).clamp(.16,.88)
    quality=a[:,:,21].clamp(0.,1.)
    mass=(quality*(.45+certainty)).clamp(0,1)*valid
    bounds=desc['layout']
    size=bounds[:,1]-bounds[:,0]
    singles=size==1
    edge=(bounds[:,0]==0)|(bounds[:,1]==n)
    length=a[:,:,18]*75
    move=(value[:,:,:2]-a[:,:,:2])*36.
    wh=a[:,:,2:4]*48
    shape=value[:,:,2:4]*48
    # The centre and occupied span can be meaningful even when the order
    # inside a group is unusual. Downweight the ambiguous extremes.
    rate=((shape-wh)/(wh+4.)).clamp(-.47,.56)*wh/(wh+4.)
    offset=move.clamp(-10.,10.)
    xy,ok,enter,leave,ink,u,v,arc,left,right,part,time,total=annotations(p)
    index=torch.arange(p.size(1),device=p.device)
    inside=(index>=start[:,:,None])&(index<=stop[:,:,None])
    center=a[:,:,:2]*36
    delta=offset[:,:,None]+(xy[:,None]-center[:,:,None])*rate[:,:,None]
    # A line cannot split just because it occupies two intervals.
    contrast=((value[:,:,:10]-baseline[:,:10])/scale[:,:10]).abs().mean(2).clamp(.13,1.1)
    accepted=(wh.amax(dim=2)>4.)&(length>3.)&(start<stop)&(size<n)
    strength=mass*(.75+contrast)*accepted*(.74+1.24*singles+.44*edge)
    w=inside*strength[...,None]
    displacement=(delta*w[:,:,:,None]).sum(1)/(w.sum(1)[:,:,None]+.59)
    inverse,*_=regularity(p)
    correction=inverse@displacement
    correction*=torch.minimum(torch.ones_like(correction[:,:,:1]),9./correction.norm(dim=2,keepdim=True).clamp_min(.01))
    return centered(torch.cat([xy+amount*correction*ok[...,None],p[:,:,2:]],2))
