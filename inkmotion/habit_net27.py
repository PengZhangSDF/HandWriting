# SPDX-License-Identifier: AGPL-3.0-only
"""Conditional distribution over regional pen gestures.

The local compatibility head permits at most two directions of
style interaction per region in addition to a scalar fit estimate.
There is no embedding table indexed by writer or target character.
"""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
from .habits27 import L,D
from .field27 import head,Mix,attend


class Habit(nn.Module):
    def __init__(self,d=112):
        super().__init__()
        self.d=d
        self.register_buffer('center',torch.zeros((L,D*2)))
        self.register_buffer('scale',torch.ones((L,D*2)))
        self.loc=nn.Parameter(torch.randn(L,d)*.22)
        self.layout=nn.Sequential(nn.Linear(2*D,2*d),nn.GELU(approximate='tanh'),nn.Linear(2*d,d))
        self.context=Mix(d,4)
        self.obs=nn.Linear(D,d)
        self.meld=head(d*2,d*2,d)
        self.read=Mix(d,4)
        self.store=head(d*2,d*2,d*2)
        self.vote=head(d*2,d*2,d)
        self.guide=head(d*2,d*2,d)
        self.adjust=head(d*3,d*2,d)
        self.shift=Mix(d,4)
        self.seek=head(d,d*2,d)
        self.reply=head(d*2,d*2,d)
        self.finish=Mix(d,4)
        self.detect=head(2*d,2*d,64)
        self.decode=head(d,d*2,D*2)
        self.goal=head(d,d*2,64)
        self.block=head(d*2,d*2,d)
        self.global_=head(d*2,d*2,d)
        self.gain=nn.Parameter(torch.tensor([2.78,2.03,1.77]))
        self.offset=nn.Parameter(torch.tensor([.2]*10+[0.]*4+[.38]*2+[.22]))

    def frame(self,meta):
        x=((meta-self.center)/self.scale).clamp(-4.8,4.8)
        return self.context(self.layout(x)+self.loc)

    def encode(self,x,frame):
        z=self.obs(x)
        t=frame.expand_as(z)
        return self.read(z+self.meld(torch.cat([z,t],-1)))

    def remember(self,x,frame,ok):
        t=frame.expand_as(x)
        kv=torch.cat([x,t],-1)
        w=self.vote(kv)*ok[:,:,None,None]
        mu=w.sum(1)/ok.sum(1).clamp_min(1)[:,None,None]
        k,v=self.store(kv).flatten(1,2).chunk(2,-1)
        return k,v,mu,ok[:,:,None].expand(-1,-1,L).flatten(1)

    def ask(self,frame,memory):
        k,v,mu,active=memory
        x=frame.expand(len(mu),-1,-1,-1)
        summary=mu[:,None].expand_as(x)
        def read(q):return attend(q.flatten(1,2),k,v,4,active).reshape_as(x)
        q=self.guide(torch.cat([x,summary],-1))
        y=self.shift(x+self.adjust(torch.cat([x,summary,read(q)],-1)))
        z=self.finish(y+self.reply(torch.cat([y,read(self.seek(y))],-1)))
        mean,scale=self.decode(z).float().chunk(2,-1)
        query=self.goal(z).float()
        overall=self.block(torch.cat([z.mean(2),z[:,:,-1]],-1)).float()
        return mean,scale.clamp(-1.65,.9),query,overall

    def candidates(self,obs,frame):
        h=self.encode(obs,frame)
        detail=self.detect(torch.cat([h,frame.expand_as(h)],-1)).float()
        style=self.global_(torch.cat([h.mean(2),h[:,:,-1]],-1)).float()
        return detail,style

    def compare(self,prediction,other):
        mean,scale,query,overall=prediction
        detail,style=other
        def product(a,b):
            a=F.normalize(a.transpose(0,1).flatten(2),dim=2)
            b=F.normalize(b.transpose(0,1).flatten(2),dim=2)
            return a@b.transpose(1,2)
        w=(self.offset.softmax(0)*L).sqrt()[:,None]
        a=product(query*w,detail*w)
        b=product(overall,style)
        c=product(query[:,:,14:16],detail[:,:,14:16])
        g=self.gain.exp().clamp(2.,60.)
        return a*g[0],b*g[1],c*g[2]
