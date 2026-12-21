# SPDX-License-Identifier: AGPL-3.0-only
"""Joint anonymous path selection and conditional movement, no user weights."""
from __future__ import annotations
import torch
from .warp26 import Warp
from .sequence_reader26 import ArcReader
from .features26 import DEST,digest,SPLIT
from .flow26 import candidates,regularize,adapt
from .universal import tensor


class InkReader(ArcReader):
    def __init__(self,name='atlas'):
        super().__init__(name)
        f=DEST/'warp.pt'
        ck=torch.load(f,map_location='cpu',weights_only=True)
        if (ck['schema']!='warp26/1' or ck['split']!=digest(SPLIT.read_bytes())
                or ck['sequence']!=digest((DEST/'sequence.pt').read_bytes())):
            raise ValueError('Incompatible shared deformation model')
        self.warp=Warp()
        self.warp.load_state_dict(ck['state'])
        self.warp.eval().requires_grad_(False).cuda()
        self.sha=digest((self.sha+digest(f.read_bytes())).encode())

    @torch.inference_mode()
    def displacement(self,pool,a,ids):
        # Transfer shifts ONLY. All strokes and the topology of their
        # endpoints come from a whole independently selected public path.
        p=tensor(pool.bank['points'])[ids]
        ref=torch.cat([a['h'][:,0],a['delta'][:,0],a['sd'][:,0],pool.arcs[2][ids]],2)
        out,shift,_=self.warp(p,ref)
        return ((out[:,:,:2]-p[:,:,:2])*a['supported'][:,:,None]).cpu().numpy()


def guided(model,styles,pool):
    from .decode26 import infer
    s,p=infer(model,styles,pool)
    a=model.read_arcs(pool,styles)
    delta=.64*a['body']+.25*a['movement']+.11*a['appearance']
    revised=(p.clamp_min(1.e-24).log()*.72+.32*delta).softmax(1)
    support=a['supported']
    prob=torch.where(support,revised,p)
    if styles[0].online:
        prior=pool.anchors[2][:,1]
        seen=pool.anchors[1][:,:,1]
        gain=(prob@seen-prior)@(seen-prior).T/max(1.,(len(prior)/4)**.5)
        preference=.047*delta+.38*gain
    else:
        # This motion estimate comes from other static images only.
        preference=.055*a['movement']-.17*a['pen']
    return s+preference*support,prob,a


def states(model,styles,pool,values=None):
    score,prob,arc=guided(model,styles,pool) if values is None else values
    ids=score.argmax(1)
    shifts=model.displacement(pool,arc,ids)
    for params,move in zip(candidates(pool,styles,ids,dict(posterior=prob)),shifts,strict=True):
        seq,shift,ratio,slant=params
        yield seq,shift,regularize(seq,move),ratio,slant


def correct(state,amount,tilt=False):
    seq,shift,learned,ratio,slant=state
    delta=[(.9*(1-amount)*a+amount*b).astype('f') for a,b in zip(shift,learned,strict=True)]
    # Body proportions are already present in the learned displacement.
    return adapt(seq,delta,ratio,slant,1.,.52*(1-amount),tilt)
