# SPDX-License-Identifier: AGPL-3.0-only
"""Optional per-writer transfer of stroke transitions and recorded ink width."""
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from handwriting.pen import pencil_dynamics as pd
from handwriting.pen import pen_structure as ps
from inkmotion import geometry as geo


@lru_cache(10000)
def nested_pairs(char):
    """Index a pair by its local stroke order in each matching IDS subtree."""
    n = len(ps.pm.shape(char))
    pairs = [[] for _ in range(n-1)]

    def visit(node, ids, trail):
        if node in trail or len(ids)<2 or len(trail)>6:
            return
        if isinstance(node, str):
            if node in ("？","?") or node not in ps.dictionary():
                return
            tree, matches = ps.dictionary()[node]
            if len(matches) != len(ids):
                return
            for j, (a,b) in enumerate(zip(ids,ids[1:])):
                if b == a+1:
                    pairs[a].append(f"{node}/{len(ids)}/{j}")
            root = ps.parse(tree)
            if not isinstance(root,tuple):
                return
            visit_children(root,ids,matches,trail+(node,))

    def visit_children(tree,ids,matches,trail):
        for k,child in enumerate(tree[1:]):
            subset = [(i,m[1:]) for i,m in zip(ids,matches) if m and m[0]==k]
            if not subset:
                continue
            loc, rest = zip(*subset)
            if isinstance(child,tuple):
                visit_children(child, loc, rest, trail)
            else:
                visit(child,loc,trail)
    visit(char,tuple(range(n)),())
    return tuple(tuple(x) for x in pairs)


@lru_cache(10000)
def parallel(char):
    q = ps.pm.shape(char)
    chord = q[:,-1]-q[:,0]
    u = geo.unit(chord)
    h = (u[:,0]>.92)&(geo.length(chord)>4)
    spacing = abs(q[:-1,:,1].mean(1)-q[1:,:,1].mean(1))
    return np.where(h[1:]&h[:-1], np.where(spacing<=12,1,2),0)


def width_net():
    return nn.Sequential(nn.Linear(28,80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,1))


def width_inputs(lines):
    feats=geo.directed_features(lines,step=.9)
    total=sum(len(x) for x,_ in feats)
    for s,f in feats:
        extra = np.broadcast_to(np.float32([len(lines)/8,total/300]),(len(f),2))
        yield s, np.column_stack([f,extra])


class TransferPencil(pd.Pencil):
    def __init__(self,state):
        super().__init__(state)
        self.transfer = t = state["sentence_transfer_v1"]
        self.estimator = width_net().eval()
        self.estimator.load_state_dict(t["width"])
        self.mode = t.get("mode","full")

    def connection_plan(self,c):
        if self.mode not in ("full","joined"):
            return super().connection_plan(c)
        z=(torch.from_numpy(pd.features(c))-self.mean)/self.std
        scores=self.link(z).flatten().sigmoid().numpy()
        groups=ps.components(c)[2]
        memory=self.transfer["pairs"]
        for k,keys in enumerate(nested_pairs(c)):
            # Use the most specific supported context. No character overrides.
            for key in keys:
                if key not in memory:
                    continue
                positives,n=memory[key]
                if n<2:
                    continue
                scores[k]=(3*scores[k]+positives)/(3+n)
                break
        return (groups[:-1]==groups[1:]) & (scores>=self.threshold)

    @torch.inference_mode()
    def paths(self,c,q,rng=None):
        lines,widths = super().paths(c,q,rng)
        ink=np.vstack(lines)
        if self.mode in ("full","shape") and c not in self.records and c not in self.variants:
            # Fit the sentence aspect from paired observations without using test ink.
            center=(ink.max(0)+ink.min(0))*.5
            affine=np.float32(self.transfer["affine"])
            data=(ink-center)@affine
            inv=74/max(np.ptp(data,axis=0).max(),1.)
            lines=[(s-center)@affine*inv for s in lines]
        if self.mode=="legacy":
            return lines,widths
        paths,features=zip(*width_inputs(lines))
        output=self.estimator(torch.from_numpy(np.vstack(features))).view(-1).numpy()
        predicted=np.split(np.clip(output,.45,5.8),np.cumsum(list(map(len,paths)))[:-1])
        # Keep the observed changes along a stroke, with equal arc sampling.
        pens=[]
        for s,w,pred in zip(lines,widths,predicted,strict=True):
            d=pd.arc(s)
            sample=np.interp(np.linspace(0,d[-1],len(pred)),d,w)
            contrast=np.clip(sample/max(.1,np.median(sample)),.28,1.95)
            pens.append(np.float32(pred*(.55+.45*contrast)))
        return paths,pens
