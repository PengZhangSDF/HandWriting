# SPDX-License-Identifier: AGPL-3.0-only
"""Recover a posterior over actual lift counts from images of *reference* characters.

At inference this network never reads an image of the query. The image
conditional posterior is divided by the training prior to infer a hand's
likelihood over lower and upper contact-count ranks on other characters.
"""
import torch
from torch import nn
from .universal_train import layer,Residual
BINS=20


def histogram(counts,valid):
    hist=valid.new_zeros(len(valid),BINS,dtype=torch.float32)
    hist.scatter_add_(1,(counts-1).clamp(0,BINS-1).long(),valid.float())
    return hist/hist.sum(1,keepdim=True).clamp_min(1)


def cdf_grid(prior,n=32):
    # Intersect each discrete count interval with equal mass percentile bins.
    high=prior.cumsum(-1)[:,:,None]
    low=high-prior[:,:,None]
    edge=torch.arange(n,device=prior.device)/n
    return (torch.minimum(high,edge+1./n)-torch.maximum(low,edge)).clamp_min(0)*n


class Lifts(nn.Module):
    def __init__(self):
        super().__init__()
        self.img=nn.Sequential(layer(2,24),Residual(24),layer(24,40,2),
            Residual(40),layer(40,72,2),Residual(72),Residual(72))
        self.logit=nn.Sequential(nn.Linear(144+BINS,128),nn.SiLU(),nn.Linear(128,96),
            nn.SiLU(),nn.Linear(96,BINS))

    def forward(self,x,ref,prior):
        a=x/x.amax((2,3),keepdim=True).clamp_min(.01)
        b=ref/ref.amax((2,3),keepdim=True).clamp_min(.01)
        v=self.img(torch.cat([a,b],1)).float()
        stats=torch.cat([v.mean((2,3)),v.square().mean((2,3)),prior],1)
        return self.logit(stats).float()+prior.clamp_min(1.e-8).log()
