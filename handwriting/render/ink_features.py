# SPDX-License-Identifier: AGPL-3.0-only
"""Local R27 reference encodings. Raw examples always come from the verified decoder."""
from hashlib import file_digest, sha256
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np
import torch

from handwriting.render import ink_release
from inkmotion import corpus, preview_ink26 as base, preview_ink27 as r27, universal

ROOT = ink_release.BASE/'tmp'/'ink27'/'reference-v1'
LOG = logging.getLogger(__name__)
COMMON = dict(strokes=2, arcs=3)
ONLINE = dict(paths=3, joints=4, piece27=4)


def identity(path):
    with path.open('rb') as stream:
        content = file_digest(stream, 'sha256').hexdigest()
    runtime = (torch.__version__, torch.version.cuda, torch.cuda.get_device_capability())
    return sha256(f'1|{path.resolve()}|{content}|{ink_release.VERSION}|{runtime}'.encode()).hexdigest()


def snapshot(samples):
    """No examples, bitmaps, point arrays, generated masks or output trajectories."""
    st = samples.full
    arrays = dict(slant=st.slant, values=st.values, bases=st.bases, valid=st.valid)
    attrs = COMMON | ONLINE if st.online else COMMON
    for key, count in attrs.items():
        fields = getattr(st, key)
        if not fields or len(fields) != count:
            raise ValueError('参考特征结构不完整')
        arrays.update({key+str(i): v for i,v in enumerate(fields)})
    if st.online:
        arrays['centres'] = st.centres
        # Slot 0 is the original tablet input. Only retain the derived
        # measurements, start/stop indices and validity flags for each part.
        for i in range(1,5):
            arrays['range'+str(i)] = torch.cat([st.ranges27[c][i] for c in samples.slices])
    return {k:v.detach().cpu().numpy() if torch.is_tensor(v) else v for k,v in arrays.items()}


def restore(reader, items, online, arrays):
    labels = tuple(e.label for e in items)
    if any((e.lines is not None) != online for e in items):
        raise ValueError('参考来源不匹配')
    if any(len(arrays[k]) != len(items) for k in ('values','bases','valid')):
        raise ValueError('参考数量不匹配')
    if arrays['slant'].shape != (2,) or not all(np.isfinite(x).all() for x in arrays.values()):
        raise ValueError('缓存中的参考特征无效')
    def tensor(k):
        return torch.from_numpy(arrays[k]).cuda()
    st = base.Style(labels, tensor('values'), tensor('bases'), tensor('valid'), arrays['slant'], online)
    st.examples = tuple(items)
    attrs = COMMON | ONLINE if online else COMMON
    for key, count in attrs.items():
        setattr(st, key, tuple(tensor(key+str(i)) for i in range(count)))
    samples = r27.Samples.__new__(r27.Samples)
    samples.items, samples.full = items, st
    samples.take = base.Neighbours(''.join(labels))
    samples.begin = np.cumsum([0]+[len(reader.spec[c]) for c in labels])
    if any(len(x) != samples.begin[-1] for x in st.strokes) or any(len(x) != len(items) for x in st.arcs):
        raise ValueError('参考笔段数量不匹配')
    if not online:
        return samples
    st.centres = tensor('centres')
    samples.starts = samples.begin + np.arange(len(samples.begin))
    if any(len(x) != samples.begin[-1] for x in (*st.paths, st.centres)):
        raise ValueError('参考轨迹数量不匹配')
    if any(len(x) != samples.starts[-1] for x in st.joints):
        raise ValueError('提落笔特征不匹配')
    ranges = [tensor('range'+str(i)) for i in range(1,5)]
    st.ranges27, samples.slices = {}, {}
    index = 0
    for item in items:
        c = item.label
        if c not in reader.table27:
            continue
        end = index+len(r27.partition(c))
        rows = samples.slices[c] = slice(index, end)
        raw = r27.geo.pack(r27.geo.center(item.lines, 72.))
        padded = np.zeros((max(160, len(raw)), 3), 'f')
        padded[:len(raw)] = raw
        st.ranges27[c] = (torch.from_numpy(padded).cuda(), *(a[rows] for a in ranges))
        index = end
    if any(len(a) != index for a in (*st.piece27, *ranges)):
        raise ValueError('参考区域数量不匹配')
    return samples


def _write(path, key, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, suffix='.tmp') as file:
        tmp = Path(file.name)
    try:
        with tmp.open('wb') as dst:
            np.savez(dst, key=key, **arrays)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _public(c, book):
    # A photo reference may need the public copybook. Read any existing entry
    # but don't expand the per-character store during background encoding.
    return corpus.public_bank(c, book, cache=corpus.cache_path(c).is_file())


def load_or_build(reader, episode, book, directory, mode, fold):
    items = base.choose_examples(episode, reader.spec)
    labels = ''.join(e.label for e in items)
    key = sha256(f'{directory.name}|{mode}|{fold}|{reader.sha}|{labels}'.encode()).hexdigest()
    path = directory/f'{mode}-{fold}.npz'
    if path.is_file():
        try:
            with np.load(path, allow_pickle=False) as data:
                if data['key'].item() == key:
                    arrays = {k:data[k] for k in data.files if k != 'key'}
                    return restore(reader, items, episode['online'], arrays), 'hits'
        except (OSError, BadZipFile, ValueError, KeyError, IndexError, TypeError, EOFError, RuntimeError) as exc:
            LOG.warning('参考特征缓存需重建。%s', exc)
    # Only this installed namespace is involved, under the renderer's lock.
    original = universal.public_bank
    try:
        universal.public_bank = _public
        samples = r27.Samples(reader, episode, book)
    finally:
        universal.public_bank = original
    try:
        _write(path, key, snapshot(samples))
    except (OSError, ValueError, AttributeError) as exc:
        LOG.warning('参考特征仅在本次运行中使用。%s', exc)
        return samples, 'uncached'
    return samples, 'builds'
