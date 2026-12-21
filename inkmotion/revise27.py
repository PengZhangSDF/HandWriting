# SPDX-License-Identifier: AGPL-3.0-only
"""Predict the positions of all vertices of a complete candidate."""
from __future__ import annotations
import torch
from .bend27 import Bend,observations
from .reader27 import Reader, parameters, digest, DEST
from .universal import tensor


class PenReader(Reader):
    def __init__(self,name='atlas'):
        super().__init__(name)
        file=DEST/'bend.pt'
        ck=parameters(file,'bend27/1')
        if ck['field']!=self.field_signature:raise ValueError('Wrong map predictor')
        self.bend=Bend()
        self.bend.load_state_dict(ck['state'])
        self.bend.eval().requires_grad_(False).cuda()
        self.sha=digest((self.sha+digest(file.read_bytes())).encode())

    @torch.inference_mode()
    def revise(self,pool,field,ids):
        ctx=observations(field['h'],field['mu'],field['log'],field['z'][ids])
        p=tensor(pool.bank['points'])[ids]
        path,delta,_=self.bend(p,ctx)
        return delta.cpu().numpy()
