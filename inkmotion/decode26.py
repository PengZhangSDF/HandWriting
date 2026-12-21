# SPDX-License-Identifier: AGPL-3.0-only
"""The same decoder for every anonymous reference set, online and optical."""
from __future__ import annotations
import torch
from .motifs26 import tracks
from .analogy26 import signatures, rankings, evidence


def infer(model,styles,pool):
    if not styles or len(set(s.online for s in styles))!=1:
        raise ValueError('Choose one kind of reference')
    a=model.judge(styles,pool)
    s=rankings(a)
    if not styles[0].online:
        return .7*s['rank']+.3*s['body'],a['posterior']
    similarity=tracks(styles,pool)
    kin=signatures(styles,pool,a)
    local=evidence(pool,a)
    base=.53*s['rank']+.47*s['pen']
    global_=a['posterior'].clamp_min(1.e-24).log()
    logits=.59*global_+.41*local['unit']
    score=(base+.009*local['custom']+.079*kin['match']+.094*similarity['score']+
           .023*similarity['local']+.012*logits)
    return score,(logits+.4*kin['match']+.7*similarity['score']).softmax(1)


@torch.inference_mode()
def generate(model,styles,pool):
    """One fixed decision rule for all anonymous input sets.

    Optical input cannot establish whether two intersecting lines were
    actually written without lifting. Use the passage model only when the
    references contain physical contact sequences.
    """
    from .deform26 import guided,states,correct
    from .sections26 import adjust
    from .upright26 import shape
    from .returns26 import penalty
    score,p,arc=guided(model,styles,pool)
    if styles[0].online:
        f=model.gestures(styles,pool)
        contact=(.035*f['transfer']+.035*f['like']+.26*f['hit']+
                 .21*f['print']+.48*f['focus'])
        score=score+contact-.85*penalty(styles,pool)
    fields=states(model,styles,pool,(score,p,arc))
    return [shape(pool.char,st,adjust(pool.char,st,correct(item,.68)))
            for st,item in zip(styles,fields,strict=True)]
