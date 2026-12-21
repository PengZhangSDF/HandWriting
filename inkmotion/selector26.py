# SPDX-License-Identifier: AGPL-3.0-only
"""Frozen population-level utility estimates and joint path choice."""
from __future__ import annotations
import torch
from .features26 import DEST,digest,SPLIT
from .anchor_reader26 import WriterIndependent,test_scores
from .utility26 import criteria,Utility,DEFAULT


class Selector(WriterIndependent):
    def __init__(self,name='atlas'):
        super().__init__(name)
        path=DEST/'utility.pt'
        cfg=torch.load(path,weights_only=True,map_location='cpu')
        if cfg['schema']!='utility26/1' or cfg['base']!=self.sha or cfg['split']!=digest(SPLIT.read_bytes()):
            raise ValueError('Incompatible shared path utility')
        self.rank=Utility(cfg['dim'])
        self.rank.load_state_dict(cfg['state'])
        self.rank.eval().requires_grad_(False).cuda()
        self.sha=digest((self.sha+digest(path.read_bytes())).encode())

    @torch.inference_mode()
    def judge(self,styles,pool):
        result=self.infer(styles,pool)
        expected=self.rank(criteria(pool,result))
        result['losses']=expected
        return result


def rankings(a):
    e=a['losses']
    scores=test_scores(a)
    cost=e.new_tensor(DEFAULT)
    # Preserve visible gestures alongside the two optical scales.
    contact=e.new_tensor([.11,.07,.05,.065,.12,.255,.055,.03,.04,.02,.10,.04,.045])
    contour=e.new_tensor([.21,.16,.055,.08,.07,.10,.05,.035,.045,.05,.035,.075,.08])
    pure=-(e@cost)
    return dict(rank=pure,pen=-(e@contact),body=-(e@contour),
                hybrid=pure+.50*scores['anchor'],conservative=pure+1.15*scores['firm'])
