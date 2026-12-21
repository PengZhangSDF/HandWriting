# SPDX-License-Identifier: AGPL-3.0-only
"""Shared reference selection and pen decoder for the installed renderer."""
from __future__ import annotations
from functools import lru_cache
import numpy as np
import torch
from . import geometry as geo
from .studio_ink import StudioInk, RELEASE
from .features26 import DEST,SPLIT,BASE,digest
from .parts import Neighbours
from .universal import GeneralModel
from .universal_dynamics import network
from .ink26 import Style
from .accent26 import accents,memory


@lru_cache(1)
def reference_decoder(path,stamp):
    # Only the universal_ink section is used. Memory mapping keeps unrelated
    # legacy weight storages in the existing archive, off the GPU.
    if path.stat().st_mtime_ns!=stamp:
        raise RuntimeError('档案已变更，请重新打开试写')
    archive=torch.load(path,weights_only=True,mmap=True,map_location='cpu')
    raw=archive['universal_ink']
    streams={}
    for mode,s in raw['streams'].items():
        contexts=[]
        for j,(labels,data) in enumerate(s['contexts']):
            if set(labels)!={c for c,i in s['held'].items() if i!=j}:
                raise ValueError('参考字分组不匹配')
            keep={k:data[k] for k in ['online','width','nib']}
            keep['pen']=None
            contexts.append((labels,keep))
        streams[mode]=dict(held=s['held'],examples=s['examples'],contexts=contexts)
    return StudioInk(dict(raw,streams=streams))


def weights():
    return [DEST/f for f in ('atlas.pt','local.pt','utility.pt','ribbon.pt','population.pt',
                             'anchor-stats.pt','fragments.pt','arc-stats.pt','sequence.pt',
                             'warp.pt','passages.pt','junction.pt')]+[
                             RELEASE/'universal.pt',SPLIT,RELEASE/'casia'/'record-index.npz',
                             BASE/'assets'/'medians.json.gz',BASE/'assets'/'decomposition.json.gz']


def fingerprint():
    return {p.name:digest(p.read_bytes()) for p in weights()}


class SharedPen:
    # Use the original shared sensor prior with the same sampling function as
    # the regular renderer. No personal tip network or trained lookup table.
    analogy=True
    extension=None
    render=GeneralModel.render

    def __init__(self):
        data=torch.load(RELEASE/'universal.pt',map_location='cpu',mmap=True,weights_only=True)
        self.pen=network()
        self.pen.load_state_dict(data['pace'])
        self.pen.eval().requires_grad_(False)


def choose_examples(episode,allowed):
    examples=episode['analogy']
    chars=sorted(set(examples)&set(allowed))
    line=[c for c in chars if examples[c].source_group=='line']
    if len(line)>=48:
        chars=line
    if not chars:
        raise ValueError('没有符合条件的异字参考')
    if len(chars)>152:
        chars=[chars[i] for i in np.linspace(0,len(chars)-1,152,dtype=int)]
    return [examples[c] for c in chars]


class Samples:
    def __init__(self,reader,episode,book):
        self.items=choose_examples(episode,reader.spec)
        self.full=reader.context(self.items,book)
        reader.encode_arcs(self.full)
        self.take=Neighbours(''.join(self.full.labels))
        self.begin=np.cumsum([0]+[len(reader.spec[c]) for c in self.full.labels])
        if self.full.online:
            reader.encode_links(self.full)
            # In addition to each inter-stroke passage, keep the two ends.
            self.starts=self.begin+np.arange(len(self.begin))
            if self.starts[-1]!=len(self.full.joints[0]):
                raise ValueError('参考字的提落笔边界不匹配')

    def evidence(self,c):
        st=self.full
        if c in st.labels:
            raise ValueError('不能使用待生成字的同字参考')
        if len(st.labels)<=64:
            return st
        # Select a mixture of distributed references and parts in similar slots.
        near=[i for i,strength,*rest in self.take.find(c,24) if strength>0]
        other=sorted(set(range(len(st.labels)))-set(near))
        idx=np.linspace(0,len(other)-1,64-len(near),dtype=int)
        use=sorted(near+[other[i] for i in idx])
        pos=np.concatenate([np.arange(self.begin[i],self.begin[i+1]) for i in use])
        source=Style(tuple(st.labels[i] for i in use),st.values[use],st.bases[use],
                     st.valid[use],st.slant,st.online)
        source.strokes=tuple(x[pos] for x in st.strokes)
        source.arcs=tuple(x[use] for x in st.arcs)
        source.examples=tuple(st.examples[i] for i in use)
        if st.online:
            source.paths=tuple(x[pos] for x in st.paths)
            source.centres=st.centres[pos]
            take=np.concatenate([np.arange(self.starts[i],self.starts[i+1]) for i in use])
            source.joints=tuple(x[take] for x in st.joints)
        return source


def base_width(pen,episode,seq):
    if episode.get('pen') is not None:
        raise ValueError('此入口只允许共享笔压网络')
    rows=pen.render(episode,seq)
    if not episode['online']:
        return rows
    # Pressure and speed are left untouched. Increase contrast only while
    # drawing, with taper proportional to exit speed and loss of contact.
    out=[]
    for row in rows:
        xy,width,force,speed=row[:,:2],row[:,2],row[:,3],row[:,4]
        arc=np.r_[0.,np.cumsum(geo.length(np.diff(xy,axis=0)))]
        taper=np.exp((arc-arc[-1])/3.3)*np.clip(.27+.038*speed-.73*force,.04,.57)
        slope=np.clip(.58*(force-np.mean(force))-.025*(speed-np.mean(speed)),-.29,.23)
        w=width*(1+slope)*(1-taper)
        out.append(np.column_stack([xy,w.clip(.27,4.5),force,speed]).astype('f'))
    return out


def ink_rows(pen,episode,seq):
    rows=base_width(pen,episode,seq)
    if not episode['online']:
        return rows
    if 'accents' not in episode:
        episode['accents']=memory(episode['analogy'].values())
    return accents(rows,episode['accents'])
