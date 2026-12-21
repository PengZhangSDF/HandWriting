# SPDX-License-Identifier: AGPL-3.0-only
"""Inference on actual pen travel, shared across all reference sets."""
from __future__ import annotations
import numpy as np
import torch
from .ribbon_reader26 import PathReader
from .features26 import DEST, SPLIT, digest
from .universal import tensor
from .arc26 import P,K,W,PATCHES,path,paper
from .gesture_events import padded
from .sequence26 import Sequence


class ArcReader(PathReader):
    def __init__(self,name='atlas'):
        super().__init__(name)
        f=DEST/'sequence.pt'
        a=DEST/'arc-stats.pt'
        ck=torch.load(f,map_location='cpu',weights_only=True)
        if (ck['schema']!='sequence26/1' or ck['split']!=digest(SPLIT.read_bytes())
                or ck['stats']!=digest(a.read_bytes())):
            raise ValueError('Incompatible shared arc model')
        self.arc=Sequence()
        self.arc.load_state_dict(ck['state'])
        self.arc.eval().requires_grad_(False).cuda()
        self.arc_stats=torch.load(a,map_location='cpu',weights_only=True)['stats']
        self.sha=digest((self.sha+digest(f.read_bytes())).encode())

    @torch.inference_mode()
    def encode_arcs(self,st):
        if hasattr(st,'arcs'):
            return st.arcs
        # Characters outside the precomputed split need no imputation. The
        # other heads can still use them. Preserve their positions for slicing.
        xs=st.examples
        ix=tensor([c in self.arc_stats for c in st.labels]).bool()
        desc=torch.stack([self.arc_stats.get(c,torch.zeros(PATCHES,W*2)) for c in st.labels]).cuda()
        img=paper(tensor(np.stack([e.image for e in xs]))[:,None])
        if st.online:
            move=path(padded([e.lines for e in xs]))
        else:
            move=img.new_zeros(len(img),K,W)
        vals=torch.cat([img,move],1)
        mu,sd=desc.chunk(2,2)
        z=((vals-mu)/sd.clamp_min(.018)).clamp(-3.95,3.95)
        valid=ix[:,None].expand(-1,PATCHES)&((torch.arange(PATCHES,device=ix.device)<P)|st.online)
        x,h=self.arc.reference(z,desc)
        st.arcs=(x,h,valid)
        return st.arcs

    @torch.inference_mode()
    def read_arcs(self,pool,styles):
        if any(pool.char in s.labels for s in styles):
            raise ValueError('The query is present in the examples')
        if not hasattr(pool,'arcs'):
            img=paper(tensor(pool.bank['images'])[:,None])
            move=path(tensor(pool.bank['points']))
            data=torch.cat([img,move],1)
            mu=data.mean(0)
            sd=data.std(0,unbiased=False).clamp_min(.018)
            meta=torch.cat([mu,sd],1)
            z=((data-mu)/sd).clamp(-3.95,3.95)
            geom,values=self.arc.reference(z,meta)
            pool.arcs=(geom[:1],values,self.arc.measurements(z,meta),data)
        q,values,z,raw=pool.arcs
        stack=torch.nn.utils.rnn.pad_sequence
        base,obs,mask=(stack(t,batch_first=True) for t in zip(*(self.encode_arcs(st) for st in styles),strict=True))
        h,delta,sd=self.arc.decode(q,base,obs,mask)
        logits,loc=self.arc.match(h.transpose(0,1),values[None])
        # Non-separable distance to ink in the nine cells and to the
        # physical lifts, first and final movements in the ordered cells.
        err=(z[None]-delta)*(-sd).exp()
        err=torch.nn.functional.smooth_l1_loss(err,torch.zeros_like(err),beta=1.2,reduction='none')
        local=loc[0].transpose(0,1)
        paper_=(local[:,:P]-6*err[:,:,:P].mean(-1).transpose(1,2)).mean(1)
        travel=(local[:,P:]-6*err[:,:,P:].mean(-1).transpose(1,2)).mean(1)
        ends=local[:,[P,-1]].mean(1)-6*err[:,:,[P,-1]].mean((2,3))
        marks=err[:,:,P:,38:].mean((2,3))
        return dict(body=logits[0],appearance=paper_,time=travel,ends=ends,
                    movement=travel+.6*ends-5*marks,pen=marks,local=local,delta=delta,h=h,sd=sd,
                    supported=mask.flatten(1).any(1,keepdim=True))
