# SPDX-License-Identifier: AGPL-3.0-only
"""Lazy Mini adapter. Never write a generated glyph into an R4 archive or profile."""
from __future__ import annotations
from collections import OrderedDict
from functools import lru_cache
import logging
import os
from pickle import UnpicklingError
from threading import RLock

import cv2
import numpy as np

from handwriting.render import ink_preload
from handwriting.render import ink_r4_refs
from handwriting.render import ink_release
from handwriting import profiles
from .content import MODEL, glyph, is_han, source

LOG = logging.getLogger(__name__)
_LOCK = RLock()
_cache = OrderedDict()
_hand = None


class Unavailable(RuntimeError):
    """The optional handwriting model cannot serve this request."""


def revision():
    files = [MODEL/'model.json',MODEL/'weights.pt']
    if not all(ink_release.local_file(p) for p in files):
        raise FileNotFoundError('未安装完整的字扩展模型')
    return tuple((s.st_mtime_ns,s.st_size,s.st_ino) for s in (p.stat() for p in files))


@lru_cache(1)
def _engine(stamp,device):
    from .engine import Engine
    model = Engine.open(MODEL,device)
    if revision()!=stamp:
        raise ValueError('读取期间字扩展模型已变化，请重试')
    return model


def clear(profile=None):
    global _hand
    with _LOCK:
        _cache.clear()
        _hand = None


def _predictions(model,hand,valid):
    """Isolate a malformed glyph without discarding its neighbours or hiding GPU errors."""
    # Keep the same per-glyph forward pass for single and mixed requests.
    try:
        masks = model.predict(np.stack(list(valid.values())),hand,batch=1)
    except (ValueError,cv2.error) as exc:
        if len(valid)==1:
            LOG.warning('无法生成“%s”，沿用原有缺字处理。%s',next(iter(valid)),exc)
        else:
            for c,src in valid.items():
                yield from _predictions(model,hand,{c:src})
        return
    for c,mask in zip(valid,masks,strict=True):
        if (not isinstance(mask,np.ndarray) or mask.shape!=(384,384)
                or mask.dtype!=np.uint8 or mask.max()<=64):
            LOG.warning('“%s”的扩展字图无效，沿用原有缺字处理。',c)
            continue
        yield c,mask


def _generate(identity,data,mode,chars,stamp,device):
    from .reference import build
    global _hand
    key = identity,stamp,device
    if _hand is not None and _hand[0]!=key:
        clear()
    model = _engine(stamp,device)
    if _hand is None:
        _hand = key,model.describe(build(data,mode,excluded=chars))
    out = {}
    todo = []
    for c in chars:
        if c in _cache:
            out[c] = _cache[c]
            _cache.move_to_end(c)
        else:
            todo.append(c)
    for i in range(0,len(todo),32):
        part = todo[i:i+32]
        valid = {}
        for c in part:
            try:
                valid[c] = glyph(c)
            except (ValueError,OSError,cv2.error):
                LOG.warning('无法读取“%s”的结构字形，沿用原有缺字处理。',c)
        if not valid:
            continue
        for c,raw in _predictions(model,_hand[1],valid):
            # Each cached tile must be independently evictable, even if its
            # batch siblings have already fallen out of the LRU.
            mask = raw.copy()
            mask.setflags(write=False)
            out[c] = _cache[c] = mask
            if len(_cache)>192:
                _cache.popitem(last=False)
    return {c:out[c] for c in chars if c in out}


def images(path,mode,missing,stamp):
    """Run only on verified dictionary misses. R4 validation errors remain fatal."""
    if (ink_release.VARIANT!='mini' or mode not in ink_release.OFFICIAL
            or os.environ.get('INK_R4_EXTENSION')=='0'):
        return {}
    alphabet = ink_r4_refs.alphabet()
    chars = tuple(c for c in dict.fromkeys(missing)
                  if c not in alphabet and is_han(c) and source(c) is not None)
    if not chars:
        return {}
    digest,data = ink_r4_refs.load(path,mode,stamp)
    if set(chars).intersection(data):
        raise ValueError('字扩展禁止使用目标同字参考')
    status = ink_preload.backend_status()
    preferred = 'cuda' if status['requested']=='cuda' and not status['reason'] else 'cpu'
    key = path,mode,digest,ink_release.VARIANT
    with _LOCK:
        try:
            model_stamp = revision()
            try:
                out = _generate(key,data,mode,chars,model_stamp,preferred)
            except RuntimeError:
                if preferred!='cuda':
                    raise
                LOG.warning('字扩展 GPU 推理不可用，单独改用 CPU 重试',exc_info=True)
                out = _generate(key,data,mode,chars,model_stamp,'cpu')
            if revision()!=model_stamp:
                raise ValueError('字扩展权重发生变化，请重新预览')
        except (ImportError,OSError,ValueError,KeyError,RuntimeError,TypeError,EOFError,UnpicklingError,cv2.error) as exc:
            clear()
            raise Unavailable(str(exc)) from exc
    return out


profiles.bind(clear)
