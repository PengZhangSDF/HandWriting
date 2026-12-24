# SPDX-License-Identifier: AGPL-3.0-only
"""Build a personal R4 reference pack from user-approved local recordings only."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from handwriting import profiles
from handwriting.capture import ink_recorder
from handwriting.render import ink_release
from handwriting.render import ink_r4_refs as refs


def photo(path):
    with Image.open(path) as original:
        image = np.asarray(ImageOps.exif_transpose(original).convert('L'))
    border = np.r_[image[0], image[-1], image[:,0], image[:,-1]]
    ink = image.astype('f') - np.median(border)
    if np.median(border) > 128:
        ink = -ink
    dark = ink[ink > 35]
    if not len(dark):
        raise ValueError('单字图片无有效墨迹 ' + path.name)
    mask = np.uint8((ink*255/max(65.,np.percentile(dark,96))).clip(0,255))
    y,x = np.nonzero(mask >= 65)
    mid = np.array([x.max()+x.min(), y.max()+y.min()]) * .5
    gain = 72. / max(1., np.ptp(x), np.ptp(y))
    return cv2.warpAffine(mask, np.column_stack([np.eye(2)*gain, 47.5-mid*gain]), (96,96))


def raster(trace):
    from inkmotion.geometry import center, render
    lines = np.split(trace[:,:2], np.flatnonzero(trace[:,2] < 0)[:-1]+1)
    lines = center(lines, 72.)
    return render(lines, [np.full(len(s), 2.35) for s in lines])


def named_files(path, kind):
    if kind == 'photo' and path.is_dir():
        for f in sorted(path.rglob('*')):
            if not f.is_file() or f.suffix.lower() not in ('.png','.jpg','.jpeg'):
                continue
            if not f.resolve().is_relative_to(path.resolve()):
                raise ValueError('单字图片位于所选文件夹外')
            c = f.stem.split('-')[0]
            if len(c) in (4,5) and all(v in '0123456789abcdefABCDEF' for v in c):
                c = chr(int(c,16))
            if c in refs.alphabet():
                yield c, f
    else:
        rows = json.loads(path.read_text('utf-8-sig'))
        if not isinstance(rows, list):
            raise ValueError('请选择单字记录 JSON 清单')
        for row in rows:
            f = (path.parent / row['path']).resolve()
            if not f.is_relative_to(path.parent.resolve()):
                raise ValueError('单字记录位于清单目录外')
            if row.get('sha256') and sha256(f.read_bytes()).hexdigest() != row['sha256']:
                raise ValueError('单字文件与清单不一致 ' + f.name)
            if row['text'] in refs.alphabet():
                yield row['text'], f


def load_set(path, kind):
    result = {}
    for c, f in named_files(path, kind):
        if c in result:
            continue
        if kind == 'photo':
            result[c] = photo(f)
        else:
            from inkmotion import paperink, line_data
            page = paperink.read(f)
            if page.data.get('label') != c:
                raise ValueError('平板单字标签不匹配 ' + c)
            result[c] = refs.trajectory(line_data.clean(page), recorded_release=True)
    return result


def tablet(p):
    from pencil.collection import LINES
    from pencil.sentence_alignment import annotation_directory
    from inkmotion.point_alignment import adapt_reviewed_sidecar
    choices = {}
    for i, (_, text) in enumerate(LINES, 1):
        name = f'line-{i:04d}'
        f = annotation_directory(p.root) / (name+'.align.json')
        if not f.is_file():
            continue
        try:
            alignment = json.loads(f.read_bytes())
            if alignment.get('status') != 'reviewed':
                continue
            if alignment['text'] != text:
                raise ValueError('题目与整句字表不一致')
            glyphs, joins = adapt_reviewed_sidecar(alignment, name+'.json', root=p.root, profile_id=p.id)
            for j,(c,lines) in enumerate(zip(text, glyphs, strict=True)):
                if c not in refs.alphabet():
                    continue
                # A cut inside an unbroken contact is a real point, not a release event.
                pieces = [a[:-1] if len(a)>1 and (k+1<len(lines) or j>=len(joins) or not joins[j])
                          else a for k,a in enumerate(lines)]
                a = refs.trajectory(pieces)
                if ((a[:-1,2] == 1) & (np.linalg.norm(np.diff(a[:,:2], axis=0), axis=1)>1.e-5)).any():
                    choices.setdefault(c, []).append(a)
        except (OSError,ValueError,TypeError,KeyError) as exc:
            print(f'跳过第 {i} 句，请重新复核字界。{exc}',flush=True)
    result = {}
    for c, samples in choices.items():
        if len(samples) == 1:
            result[c] = samples[0]
        else:
            images = np.asarray([raster(a) for a in samples],dtype='f')
            result[c] = samples[int(np.argmin(((images-images.mean(0))**2).mean(axis=(1,2))))]
    if ink_recorder.records(p, 'han'):
        result.update(load_set(ink_recorder.manifest(p,'han'), 'ipad'))
    elif (old := p.root/'pencil/single-glyphs.json').is_file():
        result.update(load_set(old, 'ipad'))
    return result


def personal(p, mode):
    path = ink_release.personal_file(p, mode)
    return dict(refs.load(path, mode, refs.stamp(path))[1]) if path else {}


def collect(p, mode, source=None):
    kind = mode.split('-')[-1]
    if source is not None:
        return load_set(source, kind), '自选单字'
    data = personal(p, mode)
    if kind == 'ipad':
        data.update(tablet(p))
        if not data:
            raise ValueError('请先在平板录入汉字单字，或在「复核整句」确认字界后再训练')
        return data, '平板单字和已复核整句'
    folder = p.practice / 'approved'
    if folder.is_dir():
        data.update(load_set(folder, 'photo'))
    index = p.notes/'index.json'
    if index.is_file():
        for c, names in json.loads(index.read_bytes()).items():
            if c in refs.alphabet() and c not in data and names:
                f = p.notes/names[-1]
                if f.resolve().parent == p.notes and f.is_file() and f.suffix.lower() == '.png':
                    data[c] = photo(f)
    if data:
        return data, '个人照片和静态参考'
    traces = personal(p, 'inkr4-ipad')
    traces.update(tablet(p))
    return {c:raster(a) for c,a in traces.items()}, '平板笔迹栅格图'


def train(profile, mode, dest, source=None):
    ink_release.checked_renderer()
    print(f'{ink_release.DISPLAY}  ·  读取本档案的个人笔迹',flush=True)
    samples, origin = collect(profile, mode, source)
    print(f'整理 {len(samples)} 个不同汉字，校验分笔和图像',flush=True)
    refs.save(dest, mode, samples, origin)
    from handwriting.render import ink_preload
    try:
        images = ink_preload.images(dest/(mode+'.npz'), mode, '山')
        if not images['山'].any():
            raise ValueError('R4 试写为空')
    finally:
        ink_preload._shutdown()
    print(f'{ink_release.DISPLAY}  ·  个人参考已验证，试写完成',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode',required=True,choices=ink_release.OFFICIAL)
    parser.add_argument('--variant',choices=ink_release.PACKAGES,default=ink_release.VARIANT)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--dest',required=True,type=Path)
    args = parser.parse_args()
    if args.variant!=ink_release.VARIANT:
        parser.error('试写模型与训练任务不一致，已停止训练')
    train(profiles.current, args.mode, args.dest, args.source)
