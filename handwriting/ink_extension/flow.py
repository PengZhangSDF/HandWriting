# SPDX-License-Identifier: AGPL-3.0-only
"""Conditional ink diffusion in pixel space. The network sees masks and style, never target IDs."""
from __future__ import annotations
import math
import torch
from torch import nn
import torch.nn.functional as F

CENTER = .136
UNIT = .307
DIM = 192


def embed(x):
    return (x-CENTER)/UNIT


def ink(x):
    return x*UNIT+CENTER


def trig(t):
    angle = t[:,None,None,None]*(math.pi/2)
    return angle.sin(),angle.cos()


class Condition(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('freq',torch.exp(torch.linspace(0,4.7,48)),persistent=False)
        self.time = nn.Sequential(nn.Linear(96,DIM),nn.SiLU(),nn.Linear(DIM,DIM))
        self.style = nn.Sequential(nn.Linear(128,DIM),nn.SiLU(),nn.Linear(DIM,DIM))

    def forward(self,t,s):
        x = t[:,None]*self.freq[None]*2.
        return F.silu(self.time(torch.cat((x.sin(),x.cos()),1))+self.style(s))


def norm(n):
    return nn.GroupNorm(n//16,n,eps=1.e-5)


class Residual(nn.Module):
    def __init__(self,cin,c):
        super().__init__()
        self.skip = nn.Identity() if cin==c else nn.Conv2d(cin,c,1)
        self.conv = nn.Sequential(norm(cin),nn.SiLU(),nn.Conv2d(cin,c,3,padding=1))
        self.affine = nn.Linear(DIM,c*2)
        self.norm = norm(c)
        self.out = nn.Conv2d(c,c,3,padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self,x,z):
        h = self.conv(x)
        scale,bias = self.affine(z)[:,:,None,None].chunk(2,1)
        v = self.norm(h)*(1.+scale)+bias
        return self.skip(x)+self.out(F.silu(v))


class Attention(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.c = c
        self.inputs = nn.Sequential(norm(c),nn.Conv2d(c,3*c,1))
        self.output = nn.Conv2d(c,c,1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self,x):
        n,c,h,w = x.shape
        q,k,v = self.inputs(x).flatten(2).transpose(1,2).reshape(n,h*w,3,c//32,32).permute(2,0,3,1,4).unbind(0)
        z = F.scaled_dot_product_attention(q,k,v)
        return x+self.output(z.transpose(1,2).reshape(n,h*w,c).transpose(1,2).reshape_as(x))


class Flow(nn.Module):
    def __init__(self,width=64):
        super().__init__()
        a,b,c = width,width*2,width*3
        self.width = a
        self.cond = Condition()
        u = torch.linspace(-1,1,24)
        y,x = torch.meshgrid(u,u,indexing='ij')
        self.register_buffer('xy',torch.stack((x,y))[None],persistent=False)
        self.start = nn.Conv2d(12,a,3,padding=1)
        self.local = Residual(a,a)
        self.local2 = Residual(a,a)
        self.coarse = nn.Conv2d(a,b,3,2,1)
        self.parts = Residual(b,b)
        self.parts2 = Residual(b,b)
        self.down = nn.Conv2d(b,c,3,2,1)
        self.mid = Residual(c,c)
        self.attention = Attention(c)
        self.mid2 = Residual(c,c)
        self.mid3 = Residual(c,c)
        self.up1 = nn.Conv2d(c,b,3,padding=1)
        self.merge1 = Residual(b*2,b)
        self.details1 = Residual(b,b)
        self.up2 = nn.Conv2d(b,a,3,padding=1)
        self.merge2 = Residual(a*2,a)
        self.details2 = Residual(a,a)
        self.output = nn.Sequential(norm(a),nn.SiLU(),nn.Conv2d(a,4,3,padding=1))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self,x,t,content,style):
        z = self.cond(t,style)
        a = F.pixel_unshuffle(x,2)
        q = F.pixel_unshuffle(embed(content),2)
        xy = self.xy
        if xy.shape[-2:]!=a.shape[-2:]:
            xy = F.interpolate(xy,size=a.shape[-2:],mode='bilinear',align_corners=True)
        xy = xy.expand(len(x),-1,-1,-1)
        h = torch.cat((a,q,xy,q.mean(1,keepdim=True),a.mean(1,keepdim=True)),1)
        h = self.start(h.contiguous(memory_format=torch.channels_last))
        low = self.local2(self.local(h,z),z)
        mid = self.parts2(self.parts(self.coarse(low),z),z)
        h = self.mid(self.down(mid),z)
        h = self.mid3(self.mid2(self.attention(h),z),z)
        h = self.up1(F.interpolate(h,scale_factor=2,mode='nearest'))
        h = self.details1(self.merge1(torch.cat((mid,h),1),z),z)
        h = self.up2(F.interpolate(h,scale_factor=2,mode='nearest'))
        h = self.details2(self.merge2(torch.cat((low,h),1),z),z)
        return F.pixel_shuffle(self.output(h),2).float()


@torch.no_grad()
def sample(model,content,style,noise,steps=18,guidance=1.,start=0.,warm=None,order=2):
    """Deterministic angular diffusion solver. Optional warm image for high fidelity."""
    x = noise
    if start:
        a,b = trig(x.new_full((len(x),),start))
        x = a*embed(content if warm is None else warm)+b*x
    if guidance!=1.:
        content = torch.cat((content,content))
        style = torch.cat((style,torch.zeros_like(style)))
    last = None
    angle = math.pi*.5*(1-start)/steps
    alpha,beta = math.cos(angle),math.sin(angle)
    for i in range(steps):
        t = start+(1.-start)*i/steps
        time = x.new_full((len(content),),t)
        if guidance!=1.:
            p,q = model(torch.cat((x,x)),time,content,style).chunk(2,0)
            v = q+guidance*(p-q)
        else:
            v = model(x,time,content,style)
        # Extrapolate angular velocity while retaining the exact sin/cos rotation
        # for the constant target-noise pair in the final step.
        if last is not None and order==2 and i<steps-1:
            correction = v - (alpha*last[1]-beta*last[0])
            velocity = v + .46*correction
        else:
            velocity = v
        last = x,v
        x = x*alpha+beta*velocity
    return ink(x).clamp(0.,1.)
