# SPDX-License-Identifier: AGPL-3.0-only
"""Stroke-order-free optical cells and ordered motion cells.

Sample actual ink as eight consecutive strips and nine spatial neighbourhoods.
Gaps in the path interrupt all velocity/turn features. A return on the same
contact is distinct from landing twice in one place. No font or transcript
identifier is needed to construct the cells.
"""
from __future__ import annotations
import torch
import torch.nn.functional as F
from .universal_path import stations

K=8
P=9
W=48
PATCHES=K+P
S=K*20


def paper(images):
    # Spatial spectra and first and second moments. All calculations are
    # on the reference image itself without a synthetic pen ordering.
    im=images.float()/images.amax((2,3),keepdim=True).clamp_min(.5)
    a=F.avg_pool2d(im,3,1,1)
    x=a.roll(1,3)-a.roll(-1,3)
    y=a.roll(1,2)-a.roll(-1,2)
    angles=torch.arange(8,device=im.device)*torch.pi/8.
    orientation=(x*angles.sin()[None,:,None,None]-y*angles.cos()[None,:,None,None]).abs()
    mag=orientation.amax(1,keepdim=True).clamp_min(.0001)
    edges=(orientation/mag)**12*mag
    # Whiten thickness, retaining air above and below the ink.
    weights=a/a.mean((2,3),keepdim=True).clamp_min(.0001)
    edges=edges/edges.mean((1,2,3),keepdim=True).clamp_min(.0001)
    grid=torch.arange(48,device=im.device,dtype=im.dtype)
    yy,xx=torch.meshgrid(grid,grid,indexing='ij')
    t=torch.arange(3,device=im.device,dtype=im.dtype)*12+11.5
    cy,cx=torch.meshgrid(t,t,indexing='ij')
    gx=(xx[None]-cx.flatten()[:,None,None])/12.
    gy=(yy[None]-cy.flatten()[:,None,None])/12.
    basis=torch.exp(-1.7*(gx.square()+gy.square()))
    z=torch.stack([basis,basis*gx,basis*gy,basis*gx.square(),basis*gy.square(),basis*gx*gy],1)
    mass=weights.flatten(2)@z.reshape(-1,48*48).T/144
    hist=edges.flatten(2)@z[:,:3].reshape(-1,48*48).T/144
    hist=hist.reshape(-1,8,P,3).transpose(1,2).reshape(-1,P,24)
    # Optical positions within the neighbourhood, including thin terminal ink.
    def blocks(mask,scale):
        z=F.adaptive_avg_pool2d(mask,(12,12))[:,0]
        return z.reshape(-1,3,4,3,4).transpose(2,3).reshape(-1,P,16)*scale
    thumbnail=blocks(weights,.5)
    plane=mass.view(-1,P,6)
    energy=plane[:,:,:1].clamp_min(.05)
    centre=plane[:,:,1:3]/energy
    val=torch.cat([plane,centre,hist,thumbnail],2)
    assert val.size(-1)==W
    return val


def path(p):
    xy,num,clock,end=stations(p,S)
    pos=xy.reshape(-1,K,S//K,2)
    time=torch.arange(S,device=p.device)[None]
    fields=[]
    def at(radius):
        step=(S*radius/end.clamp_min(1)).round().long().clamp(1,S//4)
        before=(time-step).clamp_min(0)
        after=(time+step).clamp_max(S-1)
        def delta(index,sign):
            valid=(num.gather(1,index)==num)&(time!=index)
            vec=sign*(xy.gather(1,index[...,None].expand(-1,-1,2))-xy)
            return F.normalize(vec,dim=2)*valid[...,None],valid
        u,bu=delta(before,-1)
        v,bv=delta(after,1)
        move=F.normalize(u+v,dim=-1)
        good=bu&bv
        cos=(u*v).sum(2)
        turn=(1-cos)*good
        signed=(u[:,:,0]*v[:,:,1]-u[:,:,1]*v[:,:,0])*good
        x,y=move.unbind(-1)
        f=torch.stack([x,y,x*y,x*x-y*y,turn,signed,cos.relu()**5*good,
                       (~bu).float(),(~bv).float(),(turn>1.45).float()],2)
        return f.reshape(-1,K,S//K,10).mean(2),move
    for radius in (4.,14.):
        v,motion=at(radius)
        fields.append(v)
    grid=torch.arange(8,device=p.device)*torch.pi/4
    directions=torch.stack([grid.cos(),grid.sin()])
    hist=(motion@directions).relu()**7
    fields.extend([hist.reshape(-1,K,S//K,8).mean(2),pos.mean(2)/36,
                   pos.std(2,unbiased=False)/18,(pos.amax(2)-pos.amin(2))/36])
    fields.extend([pos[:,:,0]/36,pos[:,:,-1]/36])
    state=p[:,:,2]
    enter=(state!=0)&F.pad(state[:,:-1]<0,(1,0),value=True)
    stop=state<0
    d=((p[:,:,:2].roll(-1,1)-p[:,:,:2]).norm(dim=2)*(state>0))
    before=d.cumsum(1)-d
    u=before/end.clamp_min(1)
    fraction=(torch.arange(K,device=p.device)+.5)/K
    fit=(1.-(u[:,None]-fraction[None,:,None]).abs()*K).clamp_min(0.)
    for active in (enter,stop):
        strength=fit*active[:,None]
        fields.extend([strength.sum(2,keepdim=True),strength@p[:,:,:2]/36])
    row=num.reshape(-1,K,S//K)
    spread=(row[:,:,-1]-row[:,:,0]).float()
    count=stop.sum(1,keepdim=True).expand(-1,K).float()
    fields.append(torch.stack([spread,count/8,end.expand(-1,K)/320,
                     row[:,:,0]/count.clamp_min(1)],2))
    value=torch.cat(fields,2)
    assert value.shape[2]==W
    return value
