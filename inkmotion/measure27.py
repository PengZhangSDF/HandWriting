# SPDX-License-Identifier: AGPL-3.0-only
"""Independent head, body, axis and release observations.

Features are evaluated without assuming that the author wrote in the
font's stroke order. A pen-down path returning over itself is one motion.
"""
from __future__ import annotations
import torch
import torch.nn.functional as F
from .warp26 import annotations
from .universal_path import stations


def facts(p):
    xy,ok,start,stop,length,u,v,arc,left,right,part,phase,total=annotations(p)
    n=144
    count=stop.sum(1,keepdim=True)
    last=count-1
    pos,ids,t,_=stations(p,n)
    ix=torch.arange(len(xy),device=p.device)
    end=(ok.sum(1)-1).clamp_min(0)
    init=xy[:,0]
    final=xy[ix,end]
    high=xy.masked_fill(~ok[:,:,None],-100.).amax(1)
    low=xy.masked_fill(~ok[:,:,None],100.).amin(1)
    span=high-low
    # Width, height, centred ink balance and the width relative to the height.
    q=pos.sort(1).values
    central=q[:,[7,23,58,86,120,136]]
    body=torch.cat([span/72,((span[:,0]+8)/(span[:,1]+8)).log()[:,None],
              pos.mean(1)/36,pos.std(1,unbiased=False)/22,central.flatten(1)/36,
              (high-q[:,135])/24,(q[:,8]-low)/24],1)
    life=left+right
    # Distinct starts/ends, side of lift and whether it makes a short isolated mark.
    angles=(u*v).sum(2)
    turns=(1-angles)*~(start|stop)*ok
    count_turn=(turns>1.17).float().sum(1)
    rise=(xy[:,:,1].masked_fill(~(ok&(part==last)),-100.).amax(1)-final[:,1])
    tail=(final[:,0]-xy[:,:,0].masked_fill(~(ok&(part==last)),100.).amin(1))
    direction=xy.roll(-1,1)-xy
    jump=direction*(stop&ok.roll(-1,1))[...,None]
    jump[:,-1]=0
    contact=torch.stack([total[:,0]/360,count[:,0]/9,
                 (life*ok).amax(1)/total[:,0],right[:,0]/total[:,0],
                 left[ix,end]/total[:,0],((life<18)&stop).sum(1)/5,
                 ((life<11)&stop).sum(1)/4,((life>49)&stop).sum(1)/5,
                 count_turn/9,(turns>1.73).sum(1)/7,
                 jump.norm(dim=2).sum(1)/160,jump.norm(dim=2).amax(1)/60],1)
    # Compare true head and tail motion along physical distance, not time or lifts.
    def sample(clock):
        j=torch.searchsorted(arc+length,clock.contiguous(),right=True).minimum(end[:,None])
        index=j[...,None].expand(-1,-1,2)
        vector=u.gather(1,index)
        h=xy.gather(1,index)+vector*(clock-arc.gather(1,j)).clamp_min(0)[...,None]
        return h,vector,part.gather(1,j),j
    _,orientation,_,j=sample(t)
    goals=[]
    for back in (False,True):
        mask=(part==(last if back else 0))&ok
        a=xy.masked_fill(~mask[...,None],100.).amin(1)
        b=xy.masked_fill(~mask[...,None],-100.).amax(1)
        s=init if not back else final
        e=xy[ix,(mask&start).float().argmax(1)] if back else xy[ix,(mask&stop).float().argmax(1)]
        reach=left[ix,end] if back else right[:,0]
        grid=xy.new_tensor([3.,7.,13.,22.,34.,48.,65.])[None]
        z=grid.minimum(total*.84)
        pts,vec,group,_=sample(total-z if back else z)
        stay=group==(last if back else 0)
        seen=(pts-s[:,None])/z[:,:,None].clamp_min(4)
        motion=torch.cat([seen*stay[:,:,None],vec*stay[:,:,None],stay[...,None]],2)
        goals.append(torch.cat([s/36,e/36,reach[:,None]/90,(b-a)/72,
                      (b-s)/40,(s-a)/40,motion.flatten(1)],1))
    # Long strokes in comparable positions. The start of a long line is
    # more reliable than the first point on a preceding leading ornament.
    delta=t-arc.gather(1,j)
    before=(left.gather(1,j)+delta).clamp(0.,8.)
    after=(right.gather(1,j)-delta).clamp(0.,8.)
    a=sample(t-.998*before)[0]
    b=sample(t+.998*after)[0]
    axis=F.normalize(b-a,dim=2)
    straight=((b-a).norm(dim=2)/(before+after).clamp_min(.1)).clamp(0,1)
    advantage=straight**8*((before+after)/16)
    tan=F.normalize(.66*axis+.34*orientation,dim=2)
    angles=tan@xy.new_tensor([[1.,0.,-.70710678,.70710678],[0.,1.,.70710678,.70710678]])
    def attributes(w):
        k=w.sum(1,keepdim=True)
        weight=w/k.clamp_min(.35)
        def mean(z):return (weight[...,None]*z).sum(1)
        centre=mean(pos)
        sd=(mean(pos.square())-centre.square()).clamp_min(0.).sqrt()
        return torch.cat([k*total/(n*80),centre/36,sd/22,mean(tan),mean(axis)],1)
    lines=[]
    slant=[]
    for index in range(4):
        h=angles[:,:,index].relu()**12*(.19+advantage)
        a=attributes(h)
        slant.append(a)
        if index>1:continue
        y=pos[:,:,1-index]
        for spot in [-26.,0.,26.]:
            w=(-.5*((y-spot)/11.)**2).exp()
            lines.append(attributes(w*h))
    return dict(body=body,contact=contact,head=goals[0],tail=goals[1],axis=torch.cat(lines,1),
            slant=torch.cat(slant,1),tip=torch.cat([init/36,final/36,rise[:,None]/36,tail[:,None]/36,
                              (final-q[:,117])/36,(final-q[:,26])/36],1))


def expect(values,prior):
    mu=values.mean(0)
    sd=values.std(0,unbiased=False).clamp_min(.037)
    z=((values-mu)/sd).clamp(-2.85,2.85)
    y=prior@z
    return dict(base=mu,scale=sd,z=z,posterior=y)


def cost(data,p,i,amplify=1.):
    obs=facts(p)
    output={}
    for k,d in data.items():
        x=((obs[k]-d['base'])/d['scale']).clamp(-3.,3.)
        estimate=d['goal'][i]*amplify
        confidence=d['trust'][i]
        prefer=x*estimate
        gap=(x-estimate).abs()
        smooth=torch.where(gap<.94,gap.square()*.53,gap-.47)
        weight=.52+.77*confidence
        value=.63*prefer-.52*smooth
        output[k]=(value*weight).mean(1)
    return output
