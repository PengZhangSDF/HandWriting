# SPDX-License-Identifier: AGPL-3.0-only
"""Public empirical distributions of exposed pen runs. No private examples.

A maximum subarray in each direction finds a run even in the middle of a
chain. Reset at lifts. The angle penalty permits mild curvature and noise,
while large turns start a new run. Fit distributions separately by content.
"""
import numpy as np
import torch
# Undirected axes, ordered by normal writing direction for directed paths.
AXES=np.array([[1.,-.18],[0.,1.],[-.74,1.],[.86,1.]],'f')
AXES/=np.linalg.norm(AXES,axis=1,keepdims=True)
Q=np.linspace(.02,.98,49,dtype='f')


def spans(points):
    """Length projected on the dominant coordinate, start and end indices."""
    p=points[:,:,:2].float()
    state=points[:,:,2]
    d=p[:,1:]-p[:,:-1]
    unit=torch.as_tensor(AXES,device=p.device)
    v=d@unit.T
    # 1 - 3 (1 - cos(theta)). Reversals and right angles lose quickly.
    gain=3*v-2*torch.linalg.vector_norm(d,dim=2,keepdim=True)
    gain=torch.where(state[:,:-1,None]==1,gain,-160.)
    total=torch.nn.functional.pad(gain.cumsum(1),(0,0,1,0))
    low,indices=total.cummin(1)
    end=(total-low).argmax(1)
    start=indices.gather(1,end[:,None])[:,0]
    b=torch.arange(len(p),device=p.device)[:,None]
    diff=p[b,end]-p[b,start]
    return torch.stack([diff[:,0,0],diff[:,1,1],-diff[:,2,0],diff[:,3,0]],1),start,end
