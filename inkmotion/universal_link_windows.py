# SPDX-License-Identifier: AGPL-3.0-only
"""Infer contact continuity for a pair of strokes in an anonymous photo.

Supervise with *real* pen-up events at observed positions. The training
input uses only the raster image and the 2D location and heading of each
side of a transition. Nearby positions at an intersection are a hard
negative if the writer lifted and started a different contact.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .universal_train import layer,Residual


def channels(images,ends):
    # Both anchor points and their immediate tangents. Geometry alone
    # must not tell the network whether these belong to the same path.
    b=len(images)
    im=images[:,None].float()/255.
    xy=ends[:,:,:2]
    direction=ends[:,:,2:]
    dx=xy[:,1]-xy[:,0]
    center=xy.mean(1)
    span=(dx.abs().amax(1)+24.).clamp(32.,86.)
    t=(torch.arange(32,device=im.device)+.5)/32-.5
    y,x=torch.meshgrid(t,t,indexing='ij')
    coords=center[:,None,None]+torch.stack([x,y],2)*span[:,None,None,None]
    patch=F.grid_sample(im,coords/48,mode='bilinear',align_corners=False)
    patch=patch/patch.amax((2,3),keepdim=True).clamp_min(.04)
    anchor=torch.exp(-((coords[:,None]-xy[:,:,None,None])/4.5).square().sum(-1))
    vec=anchor[:,:,None]*direction[:,:,:,None,None]
    return torch.cat([patch,anchor,vec.reshape(b,4,32,32)],1)


class LocalLink(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision=nn.Sequential(layer(7,24),Residual(24),layer(24,48,2),Residual(48),
                                  layer(48,72,2),Residual(72),nn.AdaptiveAvgPool2d((3,3)))
        self.classifier=nn.Sequential(nn.Flatten(),nn.Linear(72*9,96),nn.SiLU(),nn.Linear(96,1))

    def forward(self,im,ends):
        return self.classifier(self.vision(channels(im,ends))).flatten().float()
