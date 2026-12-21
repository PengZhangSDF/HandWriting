# SPDX-License-Identifier: AGPL-3.0-only
"""Writer-conditional local moments at every canonical stroke.

Each query stroke has three neighbourhoods. Their scale is shared, their
coordinates come from the dictionary. Author and character IDs never enter
the network. Missing time signals cannot enter through the optical branch.
"""
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .universal_structure import roles,pm
GRID=24
VISIBLE=6
CHANNELS=12
SITES=3
FEATURES=CHANNELS*SITES


@lru_cache(10000)
def layout(c):
    q=pm.shape(c)
    op,names,g=roles(c)
    u=np.gradient(q,axis=1)
    u=u/np.linalg.norm(u,axis=2,keepdims=True).clip(.0001)
    n=len(q)
    part=[]
    for i in range(n):
        r=q[g==g[i]].reshape(-1,2)
        part.append(np.r_[r.mean(0)/36,np.ptp(r,axis=0)/72])
    ids=[0,len(q[0])//2,-1]
    sites=q[:,ids]
    return sites,np.column_stack([sites.reshape(n,-1)/36,u[:,ids].reshape(n,-1),
        np.arange(n)/max(1,n-1),np.arange(n)==0,np.arange(n)==n-1,np.full(n,n/12),
        np.ptp(q,axis=1)/72,part]).astype('f')


def raster(im,p=None):
    """Static ink has no implied motion. Ignore pen-up displacement."""
    ink=F.avg_pool2d(im[:,None].float(),48//GRID).flatten(1)
    ink=ink/ink.sum(1,keepdim=True).clamp_min(.001)*100.
    if p is None:return ink[:,:,None]
    xy,t=p[:,:,:2],p[:,:,2]
    delta=(xy.roll(-1,1)-xy)*(t>0)[:,:,None]
    dist=delta.norm(dim=2)
    direction=F.normalize(delta,dim=2)
    first=(t!=0)&F.pad(t[:,:-1]<=0,(1,0),value=True)
    valid=(t>0)&F.pad(t[:,:-1]>0,(1,0))
    turn=(1-(direction*direction.roll(1,1)).sum(2))*valid
    # All event locations are the observed samples. Only the tangent
    # and arc mass are recorded at the midpoints of pen-down segments.
    def deposit(points,values):
        q=((points+48)*GRID/96).long().clamp(0,GRID-1)
        k=q[:,:,1]*GRID+q[:,:,0]
        z=values.new_zeros(len(p),GRID*GRID,values.shape[-1])
        return z.scatter_add_(1,k[:,:,None].expand_as(values),values)
    hit=deposit(xy,torch.stack([first,t<0,turn],2))
    flow=deposit(xy+delta*.5,torch.cat([delta,dist[:,:,None]],2))
    return torch.cat([ink[:,:,None],hit,flow],2)


def sample(c,fields):
    centers=torch.as_tensor(layout(c)[0],device=fields.device).flatten(0,1)
    axis=torch.arange(GRID,device=fields.device)*(96./GRID)+(48./GRID-48.)
    y,x=torch.meshgrid(axis,axis,indexing='ij')
    v=(torch.stack([x,y],2).reshape(1,-1,2)-centers[:,None])/9.
    w=torch.exp(-.5*v.square().sum(2))
    x,y=v.unbind(2)
    basis=torch.stack([w,x*w,y*w,x*x*w,x*y*w,y*y*w],2)
    ink=(fields[:,:,0]@basis.transpose(1,2).flatten(0,1).T).reshape(len(fields),-1,6)
    mass=ink[:,:,:1]
    x,y,xx,xy,yy=(ink[:,:,1:]/mass.clamp_min(.3)).unbind(2)
    obs=torch.stack([mass[:,:,0].log1p(),x,y,xx-x*x,xy-x*y,yy-y*y],2)
    if fields.shape[-1]>1:
        local=w@fields[:,:,1:]
        a,b,t,dx,dy,d=local.unbind(2)
        den=d.clamp_min(5)
        motion=torch.stack([a,b,t.log1p(),dx/den,dy/den,d.log1p()],2)
        obs=torch.cat([obs,motion],2)
    else:obs=F.pad(obs,(0,CHANNELS-VISIBLE))
    return obs.reshape(len(fields),-1,FEATURES)


def standard(x):
    mean=x.mean(0)
    sd=x.std(0,unbiased=False).clamp_min(.11)
    return mean,sd


class StrokeContext(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.geometry=nn.Sequential(nn.Linear(dim,80),nn.SiLU(),nn.Linear(80,64),nn.LayerNorm(64))
        self.key=nn.Linear(64,64)
        self.query=nn.Linear(64,64)
        self.value=nn.Sequential(nn.Linear(65+FEATURES,128),nn.SiLU(),nn.Linear(128,96))
        self.output=nn.Sequential(nn.Linear(161,128),nn.SiLU(),nn.Dropout(.1),nn.Linear(128,FEATURES))

    def forward(self,keys,values,mask,queries,online):
        x=self.geometry(keys)
        q=self.geometry(queries)
        visible=torch.cat([torch.ones_like(online).expand(-1,VISIBLE),online.expand(-1,CHANNELS-VISIBLE)],1)
        clean=values*visible.repeat(1,SITES)[:,None,:]
        v=self.value(torch.cat([x,clean,online[:,None].expand(-1,x.size(1),1)],2))
        def heads(t):return t.reshape(len(t),t.size(1),4,-1).transpose(1,2)
        ctx=F.scaled_dot_product_attention(heads(self.query(q)),heads(self.key(x)),heads(v),
                                         attn_mask=mask[:,None,None,:])
        a=ctx.transpose(1,2).reshape(len(q),q.size(1),96)
        return self.output(torch.cat([q,a,online[:,None].expand(-1,q.size(1),1)],2))
