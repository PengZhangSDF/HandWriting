# SPDX-License-Identifier: AGPL-3.0-only
"""Learn paired release / re-entry locations on an ink-only arc clock.

Time windows retain contact order, including the in-air displacement without
ever rasterising it. Same-count competitors teach where the pen separates.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .universal_path import stations,optical
from .universal_junctions import description
WINDOWS=12
CHANNELS=16
STATIC=31+36
BINS=16
LENGTH=WINDOWS*CHANNELS
SIZE=STATIC+LENGTH+3


def visible(im):
    a=im[:,None].float()/255.
    mass=F.avg_pool2d(a,8,8).flatten(1)
    return torch.cat([optical(a),mass/mass.mean(1,keepdim=True).clamp_min(.001)],1)


def transitions(p):
    """Arrival, departure, incoming/outgoing heading, turn and ink motion."""
    xy,t=p[:,:,:2],p[:,:,2]
    seg=(xy.roll(-1,1)-xy)*(t>0)[:,:,None]
    arc=seg.norm(dim=2).cumsum(1)
    f=arc/arc[:,-1:].clamp_min(.1)
    lift=(t<0)&F.pad(t[:,1:]!=0,(0,1))
    # Ends and starts are paired at the same arc coordinate. A single-point
    # dot can be both an arrival and a departure at that coordinate.
    u=F.normalize(seg,dim=2)
    after=xy.roll(-1,1)
    event=torch.cat([lift[:,:,None],xy/36,after/36,u.roll(1,1),u.roll(-1,1),
                     (after-xy).norm(dim=2,keepdim=True)/72],2)*lift[:,:,None]
    grid=(torch.arange(WINDOWS,device=p.device)+.5)/WINDOWS
    pos=(1-(f[:,:,None]-grid).abs()*WINDOWS).clamp_min(0)
    pos=pos/pos.sum(2,keepdim=True).clamp_min(.001)
    events=pos.transpose(1,2)@event
    # Do not count a pen-up transit as a stroke or a sharp turn.
    v,ids,_,total=stations(p,WINDOWS*10)
    valid=F.pad(ids[:,1:]==ids[:,:-1],(0,1))
    d=F.normalize(v.roll(-1,1)-v,dim=2)*valid[:,:,None]
    cos=(d*d.roll(1,1)).sum(2)
    bend=(1-cos)*valid*F.pad(valid[:,:-1],(1,0))
    turn=(d[:,:,1]*d.roll(1,1)[:,:,0]-d[:,:,0]*d.roll(1,1)[:,:,1])
    turn[:,0]=0
    ink=torch.cat([v/36,d,bend[:,:,None],turn[:,:,None]],2)
    ink=ink.reshape(len(p),WINDOWS,10,-1).mean(2)
    count=(t<0).sum(1)
    span=arc-F.pad(torch.where(t<0,arc,0.).cummax(1).values[:,:-1],(1,0))
    length=span.amax(1,keepdim=True)/total.clamp_min(.1)
    return torch.cat([torch.cat([events,ink],2).flatten(1),count[:,None],total/360,length],1)


def standard(x,ok):
    w=ok[:,:,None].float()
    n=w.sum(1).clamp_min(1)
    mu=(x*w).sum(1)/n
    sd=(((x-mu[:,None]).square()*w).sum(1)/n).sqrt()
    floor=x.new_tensor([.18,.18,.05,.1,.08,.08]*4+[.5,3.,.5,3.,5.,10.,20.]+[.1]*36+
                       ([.12]*10+[.08]*4+[.035]*2)*WINDOWS+[.5,.04,.06])
    return mu,sd.clamp_min(floor)


def codes(x):
    return (x[...,-3].long()-1).clamp(0,BINS-1)


def prior(count,ok):
    hist=ok.new_zeros((len(ok),BINS),dtype=torch.float)
    hist.scatter_add_(1,count,ok.float())
    return (hist/hist.sum(1,keepdim=True).clamp_min(1)).clamp_min(1.e-8).log()


class Routes(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.form=nn.Sequential(nn.Linear(dim,64),nn.SiLU(),nn.Linear(64,48),nn.LayerNorm(48))
        self.source=nn.Sequential(nn.Linear(SIZE+49,256),nn.SiLU(),nn.Linear(256,192))
        self.key=nn.Linear(48,64)
        self.query=nn.Linear(48,64)
        self.context=nn.Sequential(nn.Linear(192+SIZE+49+BINS,384),nn.SiLU(),
                                   nn.Dropout(.1),nn.Linear(384,256),nn.SiLU())
        self.count=nn.Linear(256,BINS)
        self.expected=nn.Linear(256,WINDOWS*24)
        self.step=nn.Sequential(nn.Linear(3*CHANNELS,64),nn.SiLU(),nn.Linear(64,24))
        self.recover=nn.Linear(256,LENGTH)

    def forward(self,forms,query,z,online,match,ok,log_prior):
        b,n,_=z.shape
        x=self.form(forms)
        q=self.form(query)
        logits=(self.key(x).view(b,n,4,16)*self.query(q).view(b,1,4,16)).sum(3)/4
        logits=logits+match[:,:,None]*x.new_tensor([0.,0.,1.,3.])
        intent=logits.masked_fill(~ok[:,:,None],-1.e4).softmax(1)
        obs=torch.cat([z[:,:,:STATIC],z[:,:,STATIC:]*online[:,:,None]],2)
        v=self.source(torch.cat([x,obs,online[:,None].expand(-1,n,1)],2))
        history=(v.reshape(b,n,4,48)*intent[:,:,:,None]).sum(1).flatten(1)
        mean=(obs*ok[:,:,None]).sum(1)/ok.sum(1,keepdim=True).clamp_min(1)
        h=self.context(torch.cat([history,mean,q,online,log_prior.exp()],1))
        return self.count(h)+log_prior,self.expected(h).view(b,WINDOWS,24),self.recover(h)

    def compare(self,expected,z):
        # A transition spans two successive contacts. Neighbouring windows
        # describe the approach and resumption even near a change of speed.
        x=z[...,STATIC:STATIC+LENGTH].reshape(*z.shape[:2],WINDOWS,CHANNELS)
        left=F.pad(x[:,:,:-1],(0,0,1,0))
        right=F.pad(x[:,:,1:],(0,0,0,1))
        k=self.step(torch.cat([left,x,right],3))
        return (k*expected[:,None]).sum((2,3))/WINDOWS**.5
