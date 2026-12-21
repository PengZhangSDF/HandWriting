# SPDX-License-Identifier: AGPL-3.0-only
"""Localized statistics of actual pen motion, without nominal stroke alignment.

Keep regional and temporal evidence separate. A repeated traversal counts
twice in the motion histogram. A physical lift contributes exactly one
departure, independently of the whiteness of the next interval.
"""
from __future__ import annotations
import torch
import torch.nn.functional as F
from .warp26 import annotations
from .universal_path import stations

L=17
D=96


def windows(xy,t,left,right,first,last):
    # Horizontal bands, vertical bands, corners, early/middle/late motion,
    # the two terminals, and an overall measurement of the pen style.
    x,y=xy.unbind(-1)
    r=x.new_tensor([-26.,0.,26.])[:,None]
    row=(-.5*((y[:,None]-r)/11.).square()).exp()
    col=(-.5*((x[:,None]-r)/11.).square()).exp()
    bend=x.new_tensor([[-21.,-21.],[21.,-21.],[-21.,21.],[21.,21.]])
    corner=(-(xy[:,None]-bend[:,None]).square().sum(-1)/470.).exp()
    phase=x.new_tensor([.11,.37,.63,.89])[:,None]
    periods=(-.5*((t[:,None]-phase)/.115).square()).exp()
    head=first*(-left/37.).exp()
    tail=last*(-right/37.).exp()
    return torch.cat([row,col,corner,periods,torch.stack([head,tail,torch.ones_like(x)],1)],1)


def document(p):
    xy,valid,start,stop,length,out,into,arc,left,right,part,phase,total=annotations(p)
    count=stop.sum(1,keepdim=True)
    first=part==0
    last=part==count-1
    alive=valid.float()
    w=windows(xy,phase,left,right,first,last)*alive[:,None]
    # Short returns, real retracings and isolated contacts are kept, even
    # if they are too small to appear among the equidistant samples.
    turn=((1-(out*into).sum(2)).clamp(0,2)*~(start|stop)*alive)
    roll=out[:,:,0]*into[:,:,1]-out[:,:,1]*into[:,:,0]
    z=length+F.pad(length[:,:-1],(1,0))
    bend=(turn*1.5).clamp(0,1)*(z/(z+3.))
    extras=[]
    scale=xy.new_tensor([1/36,1/36,1/36,1/36,1.,1.,1/96,1/24])
    for active,direction in ((start,out),(stop,into),(bend,F.normalize(out+into,dim=2))):
        label=w*active[:,None]
        mass=label.sum(2,keepdim=True)
        norm=label/mass.clamp_min(.32)
        mean=norm@xy
        spread=(norm@xy.square()-mean.square()).clamp_min(0).sqrt()
        extent=norm@(left+right)[:,:,None]
        angular=norm@direction
        distance=norm@(left+right).clamp_max(24)[:,:,None]
        h=torch.cat([mean,spread,angular,extent,distance],-1)*scale
        extras.append(torch.cat([mass.log1p(),h],2))
    # 3 * 9 = 27
    jump=xy.roll(-1,1)-xy
    pause=stop&valid.roll(-1,1)
    pause[:,-1]=False
    jump=jump*pause[:,:,None]
    motion=torch.stack([turn/3,roll/3,(turn>1.62).float(),(turn>.46).float(),
                  start*(right<17),stop*(left<17),jump.norm(dim=2)/65,jump[:,:,0]/50,jump[:,:,1]/50],2)
    extras.append(w@motion)
    # Measure stable orientations along real contacts. Adjacent contacts
    # never provide the two endpoints of one purported straight movement.
    n=128
    pos,ids,t,_=stations(p,n)
    def sample(tick):
        address=torch.searchsorted(arc+length,tick.contiguous(),right=True).clamp_max(p.size(1)-1)
        idx=address[:,:,None].expand(-1,-1,2)
        d=out.gather(1,idx)
        q=xy.gather(1,idx)+d*(tick-arc.gather(1,address)).clamp_min(0)[:,:,None]
        return q,d,address,part.gather(1,address)
    _,direction,j,_=sample(t)
    x,y=pos.unbind(-1)
    elapsed=left.gather(1,j)+(t-arc.gather(1,j))
    rest=right.gather(1,j)-(t-arc.gather(1,j))
    fields=windows(pos,t/total,elapsed,rest,ids==0,ids==count-1)
    mass=fields.sum(2,keepdim=True)
    h=fields/mass.clamp_min(.12)
    centre=h@pos
    sd=(h@pos.square()-centre.square()).clamp_min(0).sqrt()
    horizontal,vertical=direction.unbind(-1)
    angular=torch.arange(8,device=xy.device)*torch.pi/4.
    v=direction@torch.stack([angular.cos(),angular.sin()])
    hist=h@(v.relu()**8)
    extras.append(torch.cat([centre/36,sd/18,h@direction,hist,mass*(total[:,None]/(n*120.))],2))
    # 51 so far
    extent=[]
    for radius in (4.,11.):
        before=torch.minimum(elapsed,elapsed.new_tensor(radius)).clamp_min(0.)
        after=torch.minimum(rest,rest.new_tensor(radius)).clamp_min(0.)
        # Keep the sample inside the same physical contact at a boundary.
        a=sample(t-before*.995)[0]
        b=sample(t+after*.995)[0]
        letter=b-a
        smooth=F.normalize(letter,dim=2,eps=.01)
        straight=(letter.norm(dim=2)/(before+after).clamp_min(.02)).clamp(0.,1.)
        quality=straight**4*((before+after)/(radius*2))
        extent.append((smooth,quality))
    # Local axes and directional tails of horizontal, vertical and slanting movements.
    tangent=F.normalize(.56*direction+.44*extent[0][0],dim=2)
    angle=tangent@xy.new_tensor([[1.,0.,-.7071068,.7071068],[0.,1.,.7071068,.7071068]])
    for i in range(4):
        gates=angle[:,:,i].relu()**11*(.21+.39*extent[0][1]+.40*extent[1][1])
        partw=fields*gates[:,None]
        reach=partw.sum(2,keepdim=True)
        m=partw/reach.clamp_min(.36)
        loc=m@pos
        var=(m@pos.square()-loc.square()).clamp_min(0).sqrt()
        extras.append(torch.cat([reach*(total[:,None]/(n*55.)),loc/36,var/18,
                     m@tangent,m@extent[1][1][:,:,None]],2))
    # 83 so far. End-relative excursion helps distinguish a small hook
    # from the long return into a connected stroke.
    def endpoint(enter):
        landing=start if enter else stop
        origin=xy if enter else xy.flip(1)
        hit=landing if enter else landing.flip(1)
        label=torch.arange(xy.size(1),device=xy.device)[None]*hit
        ix=label.cummax(1)[0]
        point=origin.gather(1,ix[:,:,None].expand(-1,-1,2))
        point=point if enter else point.flip(1)
        delta=pos-point.gather(1,j[:,:,None].expand(-1,-1,2))
        return torch.cat([h@delta/36,h@delta.abs()/36],2)
    extras.extend([endpoint(True),endpoint(False)])
    intensity=torch.stack([extent[0][1],extent[1][1],
             torch.exp(-elapsed/9.),torch.exp(-rest/9.),(elapsed+rest).clamp_max(120.)/120],2)
    extras.append(h@intensity)
    final=torch.cat(extras,2)
    assert final.shape[1:]==(L,D),final.size()
    return final
