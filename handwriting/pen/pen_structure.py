# SPDX-License-Identifier: AGPL-3.0-only
"""Stroke and component geometry for the fourth-generation pen model.

Geometry and component membership come exclusively from public outlines.
No character index, writer name or target raster is an input to the network.
"""
from functools import lru_cache
import gzip
import json
from handwriting import PROJECT_ROOT

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from handwriting.pen import pen_model as pm

K = pm.K
DATA = PROJECT_ROOT/'assets'/'decomposition.json.gz'
LAYOUTS = '⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻'


@lru_cache(1)
def dictionary():
    with gzip.open(DATA,'rt',encoding='utf8') as f:
        return json.load(f)['parts']


def parse(ids):
    it = iter(ids)
    def read():
        v = next(it,'？')
        if v not in LAYOUTS:
            return v
        return (v, *(read() for _ in range(3 if v in '⿲⿳' else 2)))
    return read()


@lru_cache(10000)
def components(c):
    ids, matches = dictionary()[c]
    tree = parse(ids)
    if not isinstance(tree,tuple) or not all(matches):
        return '', ('？',), np.zeros(len(matches),np.int32)
    groups = np.array([x[0] for x in matches],np.int32)
    if groups.min() < 0 or groups.max() >= len(tree)-1:
        return '', ('？',), np.zeros(len(matches),np.int32)
    return tree[0], tuple(x if isinstance(x,str) else '？' for x in tree[1:]), groups


def axes(p):
    """Identify and constrain straight runs, including the two sides of folds."""
    matrix = np.eye(K,dtype=np.float32)
    flags = np.zeros((K,2),np.float32)
    total = np.linalg.norm(np.diff(p,axis=0),axis=1).sum()
    d = p[-1]-p[0]
    length = np.linalg.norm(d)
    def line(i,j):
        dx,dy = np.abs(p[j]-p[i])
        if max(dx,dy) < 6 or min(dx,dy) > .43*max(dx,dy):
            return False
        pos = np.arange(i+1,j)
        t = (pos-i)/(j-i)
        matrix[pos] = 0
        matrix[pos,i] = 1-t
        matrix[pos,j] = t
        flags[i:j+1,int(dy>dx)] = 1
        return True
    if length >= .935*total and line(0,K-1):
        return matrix, flags
    simp = cv2.approxPolyDP(p,max(1.4,.042*total),False).reshape(-1,2)
    ids = np.linalg.norm(simp[:,None]-p[None],axis=-1).argmin(1)
    for i,j in zip(ids,ids[1:]):
        if j >= i+2:
            line(int(i),int(j))
    return matrix,flags


@lru_cache(10000)
def describe(c):
    p = pm.shape(c)
    op, names, group = components(c)
    s = len(p)
    if s != len(group):
        raise ValueError('部件笔画数不匹配 '+c)
    projection, axes_mask = map(np.stack,zip(*(axes(stroke) for stroke in p)))
    p = projection@p
    pos = p.mean(1)
    same = group[:,None] == group
    span = p[:,-1]-p[:,0]
    size = np.ptp(p,axis=1)
    length = np.linalg.norm(np.diff(p,axis=1),axis=2).sum(1,keepdims=True)
    rel = (p-pos[:,None])/15
    direction = span / np.maximum(2,length)
    order = ((np.arange(s)+.5)/s)[:,None]
    within = (np.tril(same).sum(1)-.5)/same.sum(1)
    group_center = np.empty_like(pos)
    group_size = np.empty_like(pos)
    for k in np.unique(group):
        strokes = p[group==k]
        lo,hi = strokes.min((0,1)),strokes.max((0,1))
        group_center[group==k] = (hi+lo)/2
        group_size[group==k] = hi-lo
    local = np.column_stack([rel.reshape(s,-1),pos/26,span/33,size/36,
                             direction,length/40,axes_mask.mean(1),order,
                             np.full(s,s/12),within,same.sum(1)/7,
                             group_center/30, group_size/60,
                             (pos-group_center)/np.maximum(group_size,9),
                             group, np.full(s,op in ('⿰','⿲')),
                             np.full(s,op in ('⿱','⿳'))])
    return p,local.astype('float32'),projection,same.astype('float32')/same.sum(1,keepdims=True),axes_mask


def batch(chars, dev):
    items = [describe(c) for c in chars]
    count = max(len(t[0]) for t in items)
    arrays = []
    for i,a in enumerate(items[0]):
        shape = (count,) if i==3 else a.shape[1:]
        col = np.zeros((len(items),count,*shape),np.float32)
        for j,entry in enumerate(items):
            n = len(entry[0])
            if i == 3:
                col[j,:n,:n] = entry[i]
            else:
                col[j,:n] = entry[i]
        arrays.append(torch.from_numpy(col).to(dev))
    return tuple(arrays)


class Block(nn.Module):
    """Exchange motion features within a component and across the glyph."""
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attention = nn.Linear(dim,dim*3)
        self.mix = nn.Sequential(nn.Linear(dim*3,dim), nn.SiLU(), nn.Dropout(.15),
                                 nn.Linear(dim,dim))

    def forward(self, z, same, valid):
        b,s,d = z.shape
        h = self.norm(z)
        q,k,v = self.attention(h).view(b,s,3,4,d//4).permute(2,0,3,1,4).unbind(0)
        bias = (valid[:,None,None,:]-1)*1e4
        context = F.scaled_dot_product_attention(q,k,v,attn_mask=bias)
        return z+self.mix(torch.cat([h,same@h,context.transpose(1,2).reshape(b,s,d)],dim=-1))


class PartsNet(nn.Module):
    def __init__(self, dim=112):
        super().__init__()
        features = describe('木')[1].shape[1]
        self.local = nn.Sequential(nn.Linear(features,dim),nn.SiLU(),nn.Linear(dim,dim))
        self.near = nn.Linear(dim,dim//2)
        self.blocks = nn.ModuleList([Block(dim) for _ in range(2)])
        self.head = nn.Sequential(nn.Linear(dim*3,160),nn.SiLU(),nn.Dropout(.15),
                                  nn.Linear(160,96),nn.SiLU(),nn.Linear(96,13))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        t = torch.linspace(0,1,K)
        self.register_buffer('basis',torch.stack([torch.ones_like(t),2*t-1,4*t*(1-t),
                                                8*t*(1-t)*(2*t-1)],-1))
        self.register_buffer('amplitude',torch.tensor([8.,6.,3.8,2.8])[:,None])
        self.register_buffer('pressure',torch.tensor([.81,.98,1.04,1.02,.72]))
        self.register_buffer('progress',t)

    def forward(self, inputs):
        x, features, projection, same, _ = inputs
        lengths, valid = pm.geometry(x)
        enc = self.local(features)*valid.unsqueeze(-1)
        z = enc
        for block in self.blocks:
            z = block(z,same,valid)
        near = F.pad(self.near(enc)*valid.unsqueeze(-1),(0,0,1,1))
        decoded = self.head(torch.cat([z,enc,near[:,:-2],near[:,2:]],-1))
        # A bounded cubic basis moves the whole stroke. Bends are only
        # permitted on curved runs. No independent jitter at interior knots.
        coeff = decoded[:,:,:8].reshape(*x.shape[:2],4,2).tanh()*self.amplitude
        shift = projection@(self.basis@coeff)
        # Project onto the original chord to guarantee a minimum span even
        # for isolated dabs, short horizontals and crowded enclosures.
        chord = x[:,:,-1]-x[:,:,0]
        along = chord/torch.linalg.vector_norm(chord,dim=2,keepdim=True).clamp_min(.5)
        change = ((shift[:,:,-1]-shift[:,:,0])*along).sum(-1)
        fix = F.relu(-change-.27*lengths)
        shift = shift+(self.progress[None,None,:,None]-.5)*(fix[:,:,None]*along)[:,:,None,:]
        path = x+shift
        width = (self.pressure+.43*decoded[:,:,8:].tanh()).clamp_min(.34)
        return path, width, valid
