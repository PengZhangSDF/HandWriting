# SPDX-License-Identifier: AGPL-3.0-only
"""Numeric, profile-local references for R4. No checkpoints or model contexts."""
from functools import lru_cache
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from handwriting.render import ink_release

MAX_BYTES = 96 * 1024 * 1024


@lru_cache(3)
def alphabet(variant=None):
    name = 'models/atlas/model.json'
    path = ink_release.store_for(variant) / name
    if not ink_release.local_file(path):
        raise ValueError('找不到 R4 字表')
    data = path.read_bytes()
    if sha256(data).hexdigest() != ink_release.manifest(variant)[name]:
        raise ValueError('R4 字表校验未通过')
    return frozenset(json.loads(data)['records'])


def trajectory(strokes, *, recorded_release=False):
    """Store contact coordinates, pen boundary, pressure. Never bridge strokes."""
    parts = []
    for stroke in strokes:
        a = np.asarray(stroke, dtype=np.float32)
        if a.ndim != 2 or a.shape[1] < 4 or not len(a):
            raise ValueError('无效的个人单笔记录')
        # Newly parsed paperink events explicitly carry a release. Migrated
        # streams only retain the pressure channel, so be conservative there.
        if len(a) > 1 and (recorded_release or
                (len(a) > 2 and a[-1,3] == 0 and (a[:-1,3] > 0).any())):
            a = a[:-1]
        q = a[:,:4].copy()
        q[:,2] = 1
        q[-1,2] = -1
        parts.append(q)
    if not parts:
        raise ValueError('字样没有有效接触点')
    return np.vstack(parts)


def validate(mode, refs, *, variant=None):
    if mode not in ink_release.OFFICIAL:
        raise ValueError('未知的墨忆输入类型')
    letters = alphabet(variant)
    if not 4 <= len(refs) <= len(letters):
        raise ValueError(f'墨忆 R4 至少需要 4 个不同的有效汉字，目前有 {len(refs)} 个')
    total = 0
    for c, a in refs.items():
        if c not in letters:
            raise ValueError('R4 未收录参考字 ' + c)
        total += a.nbytes
        if mode == 'inkr4-photo':
            valid = (a.dtype == np.uint8 and a.shape == (96,96)
                     and np.ptp(a) > 16 and 4*255 <= a.sum() < a.size * 255 * .84)
        else:
            valid = (a.dtype == np.float32 and a.ndim == 2 and a.shape[1] == 4
                     and 2 <= len(a) <= 100000 and np.isfinite(a).all()
                     and np.isin(a[:,2], [-1,1]).all() and a[-1,2] == -1
                     and (a[:,2] < 0).sum() <= 128 and 0 <= a[:,3].min() <= a[:,3].max() <= 1
                     and ((a[:-1,2] == 1) & (np.linalg.norm(np.diff(a[:,:2],axis=0),axis=1) > 1e-5)).any())
        if not valid:
            raise ValueError(f'请检查“{c}”的个人笔迹、分笔与压力')
        a.setflags(write=False)
    if total > MAX_BYTES:
        raise ValueError('参考数据过大，请分批录入')


def save(folder, mode, refs, origin):
    validate(mode, refs)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (mode + '.npz')
    with path.open('wb') as f:
        np.savez_compressed(f, **dict(sorted(refs.items())))
    meta = dict(schema=ink_release.PERSONAL, mode=mode, samples=len(refs), origin=origin,
                release=ink_release.VERSION, sha256=sha256(path.read_bytes()).hexdigest())
    path.with_suffix('.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), 'utf8')
    return meta


def stamp(path):
    return tuple((s.st_mtime_ns, s.st_size, s.st_ino) for s in
                 (path.stat(), path.with_suffix('.json').stat()))


@lru_cache(2)
def load(path, mode, revision, *, variant=None):
    meta_file = path.with_suffix('.json')
    if (not ink_release.local_file(path) or not ink_release.local_file(meta_file)
            or path.stem != mode or path.suffix != '.npz' or path.stat().st_size > MAX_BYTES):
        raise ValueError('个人参考路径不合法')
    meta = json.loads(meta_file.read_bytes())
    data = path.read_bytes()
    if (not isinstance(meta,dict) or meta.get('schema') != ink_release.PERSONAL or meta.get('release') != ink_release.VERSION
            or meta.get('mode') != mode or meta.get('sha256') != sha256(data).hexdigest()):
        raise ValueError('墨忆 R4 个人参考校验失败，请恢复配套的 NPZ 和 JSON')
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        entries = archive.infolist()
        if (not 4 <= len(entries) <= len(alphabet(variant)) or sum(e.file_size for e in entries) > MAX_BYTES
                or len(entries) != meta.get('samples')
                or any(len(e.filename) != 5 or not e.filename.endswith('.npy') for e in entries)):
            raise ValueError('个人参考包的内容或数量不符')
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        refs = {c:z[c] for c in z.files}
    if len(refs) != meta['samples'] or stamp(path) != revision:
        raise ValueError('读取期间个人参考已变化，请重试')
    validate(mode, refs, variant=variant)
    return meta['sha256'], refs


def groups(refs, chars):
    """Use the same four disjoint holdouts for every request, regardless of order."""
    labels = sorted(refs)
    held = {c:i%4 for i,c in enumerate(labels)}
    requested = {}
    for c in dict.fromkeys(chars):
        if c in alphabet():
            requested.setdefault(held.get(c, -1), []).append(c)
    if not chars:
        requested[-1] = []
    for fold, targets in requested.items():
        keys = [c for c in labels if held[c] != fold]
        if len(keys) > 512:
            keys = [keys[i] for i in np.linspace(0, len(keys)-1, 512, dtype=int)]
        if not set(targets).isdisjoint(keys):
            raise ValueError('请移除同字参考')
        yield ''.join(targets), {c:refs[c] for c in keys}
