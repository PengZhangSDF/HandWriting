# SPDX-License-Identifier: AGPL-3.0-only
"""Shared handwriting preview, limited to an anonymous in-memory context."""
from __future__ import annotations
from collections import OrderedDict
from functools import lru_cache
import torch
import numpy as np
from handwriting.pen import pen_model as pm
from . import geometry as geo
from .studio_ink import LOCK,RELEASE
from .print_ink import StrokeTile
from .online import Copybook
from .preview_ink26 import Samples as OriginalSamples, SharedPen, ink_rows
from .local27 import describe_batch
from .token27 import partition
from .maps27 import DEST
from .decode27 import generate
from .condition_reader27 import EventReader as PathReader


@lru_cache(1)
def engine(sha,split_sha,version):
    from .release27 import sign
    signature,meta=sign()
    if sha!=meta['brush'] or split_sha!=meta['split']:
        raise ValueError('当前通用档案与试写所需的共享笔压或参考分组不一致')
    reader=PathReader()
    if reader.sha!=meta['reader']:
        raise ValueError('第 27 轮的共享轨迹模型版本不匹配')
    return reader,SharedPen()


class Samples(OriginalSamples):
    def __init__(self,reader,episode,book):
        super().__init__(reader,episode,book)
        if self.full.online:
            # Each item is aligned once on its own. The set has already
            # excluded every glyph in the requested reference fold.
            describe_batch([self.full],reader.table27)
            self.slices={}
            index=0
            for c in self.full.labels:
                if c not in reader.table27:continue
                end=index+len(partition(c))
                self.slices[c]=slice(index,end)
                index=end
            if self.slices and any(len(a)!=index for a in self.full.piece27):
                raise ValueError('异字的笔段边界不一致')

    def evidence(self,c):
        source=super().evidence(c)
        if source is not self.full and source.online:
            labels=[r for r in source.labels if r in self.slices]
            if labels:
                source.ranges27={r:self.full.ranges27[r] for r in labels}
                source.piece27=tuple(torch.cat([x[self.slices[r]] for r in labels])
                                     for x in self.full.piece27)
        return source


def tile(decoder,mode,c,model,pen,book,observe):
    data=decoder.bundle
    ep=decoder.style(mode,c)
    if c in ep['analogy'] or ep.get('pen') is not None:
        raise ValueError('试写只使用异字参考和共享模型')
    key=(mode,data['streams'][mode]['held'].get(c,0))
    if key not in decoder.samples27:
        decoder.samples27[key]=Samples(model,ep,book)
    style=decoder.samples27[key].evidence(c)
    if not set(style.labels)<=ep['analogy'].keys():
        raise ValueError('参考分组错误')
    pool=model.candidates(c,book)
    seq=generate(model,[style],pool,book)[0]
    rows=ink_rows(pen,ep,seq)
    im=geo.render([s[:,:2] for s in rows],[s[:,2] for s in rows],scale=8,softness=.16)
    if (len(rows)!=len(seq) or not np.isfinite(np.vstack(rows)).all() or
            im.shape!=(96,96) or not im.any()):
        raise ValueError('未生成有效笔迹 '+c)
    nib=float(ep['width'])*(84.7/76. if ep['online'] else 1.)
    if observe is not None:observe(c,style,seq,rows,im,model.sha)
    return StrokeTile(im,rows,nib)


@torch.inference_mode()
def generate_tiles(decoder,chars,mode,observe=None):
    if mode not in ('ipad','photo'):raise ValueError('不支持的参考类型')
    with LOCK:
        threads=torch.get_num_threads()
        try:
            torch.set_num_threads(3)
            data=decoder.bundle
            version=(DEST/'release.json').stat().st_mtime_ns
            model,pen=engine(data['sha'],data['split_sha'],version)
            if getattr(decoder,'version27',None)!=version:
                decoder.samples27={}
                decoder.cache27=OrderedDict()
                decoder.version27=version
            cache=decoder.cache27
            output={}
            with Copybook(folder=RELEASE/'casia') as book:
                for c in dict.fromkeys(chars):
                    if c not in book.spans or c not in pm.medians():continue
                    if (mode,c) not in cache or observe is not None:
                        cache[mode,c]=tile(decoder,mode,c,model,pen,book,observe)
                    saved=cache[mode,c]
                    output[c]=StrokeTile(np.array(saved),saved.path.rows,saved.path.nib)
                    cache.move_to_end((mode,c))
                    if len(cache)>1024:cache.popitem(last=False)
            return output
        finally:
            torch.set_num_threads(threads)
