# SPDX-License-Identifier: AGPL-3.0-only
"""Separate missing ink, detached taps and in-contact direction changes."""
import torch
from torch.nn import functional as F
from handwriting.pen import pen_model as pm


def marks(c,images,p):
    """Visible support on canonical positions and actual contact lengths."""
    im=images.float()[:,None]
    im=im/im.amax((2,3),keepdim=True).clamp_min(.001)
    q=torch.as_tensor(pm.shape(c),device=im.device,dtype=torch.float32)
    extent=(q[:,1:]-q[:,:-1]).norm(dim=2).sum(1)
    fields=[]
    # Evaluate ink at two radii to separate absent marks from displacement.
    for kernel in [3,7]:
        val=F.grid_sample(F.max_pool2d(im,kernel,1,kernel//2),
                          (q/48)[None].expand(len(im),-1,-1,-1),align_corners=False)[:,0]
        support=val.mean(2)
        short=(-extent/12).softmax(0)
        fields.extend([support@short,support.mean(1),support.amin(1),val[:,:,-2:].mean((1,2))])
    if p is None:
        return torch.stack(fields,1)
    state=p[:,:,2]
    xy=p[:,:,:2]
    d=xy.roll(-1,1)-xy
    length=d.norm(dim=2)*(state>0)
    contact=F.pad((state[:,:-1]<0).long().cumsum(1),(1,0))
    seg=torch.zeros_like(length).scatter_add_(1,contact,length)
    start=(state!=0)&F.pad(state[:,:-1]<0,(1,0),value=True)
    live=start.float().sum(1)
    n=torch.arange(seg.shape[1],device=seg.device)[None]<live[:,None]
    z=F.normalize(d,dim=2)
    turn=(1-(z*z.roll(1,1)).sum(2)).clamp(0,2)*(state>0)*F.pad(state[:,:-1]>0,(1,0))
    bend=torch.zeros_like(length).scatter_add_(1,contact,turn)
    total=length.sum(1).clamp_min(.01)
    fields.extend([((seg<10)*n).sum(1),((seg<22)*n).sum(1),seg.amax(1)/total,
                   (seg.square().sum(1)/total.square()),(bend>.85).sum(1),bend.amax(1),
                   ((bend>1.6)*seg).sum(1)/total,turn.sum(1)/len(q)])
    return torch.stack(fields,1)


def normalized(v):
    sd=v.std(0,unbiased=False).clamp_min(v.new_tensor([.045]*8+[.4,.4,.05,.04,.4,.3,.05,.03]))
    mu=v.mean(0)
    return ((v-mu)/sd).clamp(-4,4),mu,sd
