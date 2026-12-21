# SPDX-License-Identifier: AGPL-3.0-only
"""Read continuity in reference photos using locally matched path tangents."""
import numpy as np
import torch
from handwriting.pen import pen_model as pm
from . import geometry as geo
from .universal_link_windows import LocalLink
from .universal_envelope import strokes_in_photo
from .universal import tensor,trace_image


def locate(q,paths):
    if not paths:return
    samples=[]
    for p in paths:
        if len(p)<2:continue
        s=geo.station(p,1.5)[0]
        if len(s)<2:continue
        d=geo.unit(np.gradient(s,axis=0))
        samples.append(np.column_stack([s,d]))
    if not samples:return
    cloud=np.vstack(samples)
    targets=q[:,[3,6,8]]
    u=geo.unit(np.gradient(q,axis=1)[:,[3,6,8]])
    angle=(cloud[None,None,:,2:]*u[:,:,None]).sum(-1)
    cost=geo.length(cloud[None,None,:,:2]-targets[:,:,None])+6*(1-abs(angle))
    ids=cost.argmin(-1)
    anchors=cloud[ids].copy()
    anchors[:,:,2:]*=np.sign((anchors[:,:,2:]*u).sum(-1))[:,:,None]
    return anchors,cost.min(-1)


class LinkReader:
    def __init__(self,state):
        net=LocalLink()
        net.load_state_dict(state)
        self.net=net.cuda().eval().requires_grad_(False)

    @torch.inference_mode()
    def observe(self,refs):
        pairs=[]
        costs=[]
        images=[]
        keys=[]
        for k,e in refs.items():
            q=pm.shape(k)
            if len(q)<2 or e.lines is not None:continue
            paths=strokes_in_photo(e)
            data=locate(q,paths)
            if not data:continue
            obs,err=data
            pair=np.stack([obs[:-1,:,None].repeat(3,axis=2),obs[1:,None,:].repeat(3,axis=1)],axis=3)
            costs.append(err[:-1,:,None]+err[1:,None,:])
            pairs.append(pair)
            images.extend([trace_image(paths)]*(len(q)-1))
            keys.append((k,len(q)-1))
        if not pairs:return {}
        pair=tensor(np.concatenate(pairs))
        err=tensor(np.concatenate(costs))
        im=tensor(np.stack(images))
        d=(pair[:,:,:,0,:2]-pair[:,:,:,1,:2]).norm(dim=-1)
        w=(-err/10.).exp()*(d>5.)
        inputs=pair.flatten(0,2)
        logits=[]
        for i,s in enumerate(inputs.split(512)):
            ids=torch.arange(i*512,i*512+len(s),device=im.device)//9
            logits.append(self.net(im[ids],s))
        pred=torch.cat(logits).reshape_as(w).sigmoid()
        weight=w.sum((1,2))
        prob=((pred-.5)*w).sum((1,2))/weight.clamp_min(1.)+.5
        return dict(zip([k for k,n in keys],np.split(prob.cpu().numpy(),np.cumsum([n for k,n in keys])[:-1])))
