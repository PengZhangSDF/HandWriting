# SPDX-License-Identifier: AGPL-3.0-only
"""Install a verified handwriting checkpoint and keep the last working pair."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile
from uuid import uuid4

import numpy as np
import torch

from handwriting.render import neural as n
from handwriting.pen import pen_model as pm
from handwriting.pen import pen_style


def digest(path):
    return sha256(path.read_bytes()).hexdigest() if path.exists() else None


def verify(tmp, incumbent, pairs, new, info):
    if not n.generate('山河 ABC abc 123，。', 42, tmp).getbbox():
        raise ValueError('模型输出为空')
    net = n.load_model(tmp, tmp.stat().st_mtime_ns)[0]
    if info.get('version',0)>=3:
        from handwriting.pen.pen_flow import safe
        policy=net.paths[0].adaptive
        labels=policy['protected']
        for i in range(0,len(labels),128):
            if not safe(pm.predict(*net.paths,labels[i:i+128])):
                raise ValueError('笔迹为空或越界，保留原模型')
        if info['version']==4:
            candidates = sorted(pm.medians().keys()-set(labels))
            sample = candidates[::max(1,len(candidates)//180)]
            for seed in (None,23):
                if sample and not safe(pm.predict(*net.paths,sample,seed)):
                    raise ValueError('部件生成字为空或越界，保留原模型')
    labels = sorted(set(new) & pm.medians().keys())
    if not labels:
        return
    images = pm.predict(*net.paths, labels)
    if any((a>90).sum()<12 or max(a[0].max(),a[-1].max(),a[:,0].max(),a[:,-1].max())>=90 for a in images):
        raise ValueError('模板字出现空白或越界，保留原模型')
    if incumbent is not None:
        refs = [pairs[c][0] for c in labels]
        baseline = pm.predict(*incumbent, labels)
        before = pen_style.scores(baseline, refs)
        after = pen_style.scores(images, refs)
        diff = after-before
        if not np.isfinite(diff).all() or (diff < 0).any():
            raise ValueError('保存后复核未通过，保留原模型')
        info['verified'] = dict(count=len(labels), improved=int((diff[:,1]>0).sum()),
                                regressed=int((diff[:,1]<0).sum()))
        if info.get('version',0)>=3:
            from handwriting.capture import sheets
            ordered=''.join(c for c in ''.join(sheets.PAGES) if c in new and c in pm.medians())
            if not ordered:
                return
            refs=[pairs[c][0] for c in ordered]
            for seed in (23,123,2026):
                old,fresh = [pm.predict(*engine,ordered,seed) for engine in (incumbent,net.paths)]
                if not np.all(pen_style.scores(fresh,refs)>=pen_style.scores(old,refs)):
                    raise ValueError('保存后连续书写复核未通过，保留原模型')
            info['verified']['sequences']=3


def install(target, state, meta, original, incumbent, pairs, new):
    # Stage in the same filesystem. A failed probe never touches the live files.
    sidecar = target.with_suffix('.json')
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        tmp = Path(folder)/target.name
        torch.save(state, tmp)
        try:
            verify(tmp, incumbent, pairs, new, meta['adaptive'])
        finally:
            n.load_model.cache_clear()
        if digest(target) != original:
            raise RuntimeError('训练期间模型已变化，已取消覆盖')
        if original:
            folder = target.parent/'legacy'/(target.stem+'-'+uuid4().hex[:12])
            folder.mkdir(parents=True)
            for path in (target, sidecar):
                if path.exists():
                    shutil.copy2(path, folder/path.name)
            meta['previous'] = str(folder.relative_to(target.parent))
        meta['sha256'] = digest(tmp)
        stage = tmp.with_suffix('.json')
        stage.write_text(json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False),'utf8')
        tmp.replace(target)
        try:
            stage.replace(sidecar)
        except BaseException:
            if original:
                (folder/target.name).replace(target)
            else:
                target.unlink()
            raise
